//! The GPU side of the VA-API encoder: how a frame gets into a surface the
//! encoder reads. Either a frame converted on the CPU is uploaded
//! ([`Upload`]), or capture delivers the picture in a surface already and
//! the GPU converts it to the encoder's 4:2:0 layout ([`GpuConvert`]).

use anyhow::{Result, bail};
use ff::ffi;
use ff::format::Pixel;
use ffmpeg_next as ff;

use crate::gpu::{BufRef, Device, Frames, GpuFrame};

fn check(code: i32, what: &str) -> Result<()> {
    if code < 0 {
        bail!("{what}: {}", ff::Error::from(code));
    }
    Ok(())
}

/// A pool of NV12 surfaces that converted frames are copied into.
pub(super) struct Upload {
    frames: Frames,
}

impl Upload {
    /// On the default device. The encoder holds a few surfaces as
    /// references, hence the pool of 8.
    pub(super) fn open(width: u32, height: u32) -> Result<Self> {
        let device = Device::open(None)?;
        Ok(Self {
            frames: Frames::new(&device, Pixel::NV12, width, height, 8)?,
        })
    }

    /// The frames context the encoder is opened with (borrowed).
    pub(super) fn frames(&self) -> *mut ffi::AVBufferRef {
        self.frames.as_ptr()
    }

    /// Copy a converted frame to the GPU; the returned frame carries its
    /// pts, picture type and colour description.
    pub(super) fn upload(&self, yuv: &ff::frame::Video) -> Result<ff::frame::Video> {
        let mut gpu = self.frames.alloc()?;
        // SAFETY: both frames are valid, and `gpu` has its surface.
        unsafe {
            check(
                ffi::av_hwframe_transfer_data(gpu.as_mut_ptr(), yuv.as_ptr(), 0),
                "upload to the GPU",
            )?;
            check(
                ffi::av_frame_copy_props(gpu.as_mut_ptr(), yuv.as_ptr()),
                "av_frame_copy_props",
            )?;
        }
        Ok(gpu)
    }
}

/// What the conversion makes of a captured picture: NV12 in BT.709 limited
/// range, as the stream's VUI announces and the CPU conversion produces.
const CONVERSION: &std::ffi::CStr = c"format=nv12:mode=fast:out_color_matrix=bt709:out_range=limited:out_color_primaries=bt709:out_color_transfer=bt709";

/// RGB surfaces in, NV12 surfaces out: VA-API's video processor, through
/// libavfilter's `scale_vaapi` (it does no scaling here).
pub(super) struct GpuConvert {
    graph: *mut ffi::AVFilterGraph,
    /// Owned by `graph`.
    source: *mut ffi::AVFilterContext,
    /// Owned by `graph`.
    sink: *mut ffi::AVFilterContext,
    /// The pool of the frame the graph was built for.
    input: BufRef,
}

// SAFETY: the graph and its filters are owned by this value alone and used
// from one thread at a time.
unsafe impl Send for GpuConvert {}

impl GpuConvert {
    /// A converter for frames like `first`.
    pub(super) fn new(first: &GpuFrame) -> Result<Self> {
        let input = first.frames()?;
        let (width, height) = first.dimensions();
        // SAFETY: plain libavfilter FFI. `this` owns the graph from its
        // allocation on, so an early return frees it and its filters; every
        // pointer is checked before use.
        unsafe {
            let graph = ffi::avfilter_graph_alloc();
            if graph.is_null() {
                bail!("avfilter_graph_alloc failed");
            }
            let mut this = Self {
                graph,
                source: std::ptr::null_mut(),
                sink: std::ptr::null_mut(),
                input,
            };
            let filter = |name: &std::ffi::CStr, label: &std::ffi::CStr| {
                let f = ffi::avfilter_get_by_name(name.as_ptr());
                if f.is_null() {
                    bail!("this FFmpeg build has no {} filter", name.to_string_lossy());
                }
                let ctx = ffi::avfilter_graph_alloc_filter(graph, f, label.as_ptr());
                if ctx.is_null() {
                    bail!("avfilter_graph_alloc_filter failed");
                }
                Ok(ctx)
            };

            this.source = filter(c"buffer", c"in")?;
            let par = ffi::av_buffersrc_parameters_alloc();
            if par.is_null() {
                bail!("av_buffersrc_parameters_alloc failed");
            }
            (*par).format = ffi::AVPixelFormat::AV_PIX_FMT_VAAPI as i32;
            (*par).width = width as i32;
            (*par).height = height as i32;
            (*par).time_base = ffi::AVRational {
                num: 1,
                den: 1_000_000,
            };
            (*par).color_space = ffi::AVColorSpace::AVCOL_SPC_RGB;
            (*par).color_range = ffi::AVColorRange::AVCOL_RANGE_JPEG;
            // The source takes its own reference to the frames context.
            (*par).hw_frames_ctx = this.input.as_ptr();
            let r = ffi::av_buffersrc_parameters_set(this.source, par);
            ffi::av_free(par.cast());
            check(r, "av_buffersrc_parameters_set")?;
            check(
                ffi::avfilter_init_str(this.source, std::ptr::null()),
                "the filter graph's source",
            )?;

            let convert = filter(c"scale_vaapi", c"convert")?;
            check(
                ffi::avfilter_init_str(convert, CONVERSION.as_ptr()),
                "scale_vaapi",
            )?;
            this.sink = filter(c"buffersink", c"out")?;
            check(
                ffi::avfilter_init_str(this.sink, std::ptr::null()),
                "the filter graph's sink",
            )?;
            check(
                ffi::avfilter_link(this.source, 0, convert, 0),
                "avfilter_link",
            )?;
            check(
                ffi::avfilter_link(convert, 0, this.sink, 0),
                "avfilter_link",
            )?;
            check(
                ffi::avfilter_graph_config(graph, std::ptr::null_mut()),
                &format!("VA-API colour conversion at {width}x{height}"),
            )?;
            if ffi::av_buffersink_get_hw_frames_ctx(this.sink).is_null() {
                bail!("the conversion makes no GPU frames");
            }
            Ok(this)
        }
    }

    /// The frames context of the converted frames, which the encoder is
    /// opened with (borrowed from the graph).
    pub(super) fn frames(&self) -> *mut ffi::AVBufferRef {
        // SAFETY: the sink is configured and lives as long as `self`.
        unsafe { ffi::av_buffersink_get_hw_frames_ctx(self.sink) }
    }

    /// Whether `frame` can go through this graph: the same size and pixel
    /// layout, on the same device (its pool may be another one: a capture
    /// restarted for the same output).
    pub(super) fn takes(&self, frame: &GpuFrame) -> bool {
        let layout = |f: &BufRef| {
            // SAFETY: a frames reference points to an AVHWFramesContext.
            let ctx = unsafe { &*((*f.as_ptr()).data as *const ffi::AVHWFramesContext) };
            (ctx.sw_format, ctx.width, ctx.height)
        };
        frame.shares_device_with(&self.input)
            && frame
                .frames()
                .is_ok_and(|f| layout(&f) == layout(&self.input))
    }

    /// Convert one picture. The returned frame has `pts` and the output's
    /// colour description.
    pub(super) fn convert(&mut self, frame: &GpuFrame, pts: i64) -> Result<ff::frame::Video> {
        let mut input = ff::frame::Video::empty();
        let mut output = ff::frame::Video::empty();
        // SAFETY: valid frames and a configured graph. The source takes over
        // our reference to the surface; the sink fills `output`.
        unsafe {
            check(
                ffi::av_frame_ref(input.as_mut_ptr(), frame.video().as_ptr()),
                "av_frame_ref",
            )?;
            let raw = input.as_mut_ptr();
            (*raw).pts = pts;
            // What a compositor's picture is: full-range RGB. Primaries and
            // transfer are named as the output's, so neither is converted.
            (*raw).colorspace = ffi::AVColorSpace::AVCOL_SPC_RGB;
            (*raw).color_range = ffi::AVColorRange::AVCOL_RANGE_JPEG;
            (*raw).color_primaries = ffi::AVColorPrimaries::AVCOL_PRI_BT709;
            (*raw).color_trc = ffi::AVColorTransferCharacteristic::AVCOL_TRC_BT709;
            check(
                ffi::av_buffersrc_add_frame_flags(self.source, raw, 0),
                "handing the frame to the GPU conversion",
            )?;
            check(
                ffi::av_buffersink_get_frame(self.sink, output.as_mut_ptr()),
                "the GPU conversion",
            )?;
        }
        Ok(output)
    }
}

impl Drop for GpuConvert {
    fn drop(&mut self) {
        // SAFETY: the graph is ours; freeing it frees its filters.
        unsafe { ffi::avfilter_graph_free(&mut self.graph) };
    }
}
