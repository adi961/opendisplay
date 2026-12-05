//! H.264 through the system FFmpeg: libx264 in software, a V4L2 mem2mem
//! hardware encoder, or VA-API on an Intel or AMD GPU ([`Vaapi`]: the
//! converted frame is uploaded to the GPU and encoded there). Capture hands
//! us 4-byte RGB pixels in the compositor's
//! byte order ([`PixelFormat`]); swscale converts them to the encoder's
//! 4:2:0 format with BT.709 limited-range coefficients, which the
//! stream's VUI announces so the receiver converts back the same way
//! ([`Converter`], in parallel bands).

use std::collections::VecDeque;
use std::sync::Once;
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow, bail};
use ff::format::Pixel;
use ff::util::color;
use ffmpeg_next as ff;
use opendisplay_proto::video::{AccessUnit, NalType, access_units, nal_units};

use super::convert::{Converter, band_count};
use super::stage::{YuvFrame, new_video};
use super::{Encoded, EncoderSettings};
use crate::backend::PixelFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    X264,
    V4l2m2m,
    Vaapi,
}

/// The GPU side of a VA-API encoder: the device and the pool of GPU frames
/// that converted frames are uploaded into.
struct Vaapi {
    device: *mut ff::ffi::AVBufferRef,
    frames: *mut ff::ffi::AVBufferRef,
}

// SAFETY: the two references are owned by this value alone and FFmpeg's buffer
// reference counts are thread-safe; the encoder uses them from one thread at a
// time.
unsafe impl Send for Vaapi {}

impl Vaapi {
    /// Open the default render node and a pool of NV12 frames of this size.
    fn open(width: u32, height: u32) -> Result<Self> {
        let mut device = std::ptr::null_mut();
        // SAFETY: plain FFI; on success `device` is a new reference we own.
        let r = unsafe {
            ff::ffi::av_hwdevice_ctx_create(
                &mut device,
                ff::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
            )
        };
        if r < 0 {
            bail!("no VA-API device: {}", ff::Error::from(r));
        }
        // From here `this` owns what was created, so an early return frees it.
        let mut this = Self {
            device,
            frames: std::ptr::null_mut(),
        };
        // SAFETY: `device` is valid; the new frames context is ours, and its
        // fields are written before it is initialised, as FFmpeg asks.
        unsafe {
            this.frames = ff::ffi::av_hwframe_ctx_alloc(this.device);
            if this.frames.is_null() {
                bail!("av_hwframe_ctx_alloc failed");
            }
            let ctx = (*this.frames).data as *mut ff::ffi::AVHWFramesContext;
            (*ctx).format = Pixel::VAAPI.into();
            (*ctx).sw_format = Pixel::NV12.into();
            (*ctx).width = width as i32;
            (*ctx).height = height as i32;
            // The encoder holds a few frames as references.
            (*ctx).initial_pool_size = 8;
            let r = ff::ffi::av_hwframe_ctx_init(this.frames);
            if r < 0 {
                bail!("VA-API frames at {width}x{height}: {}", ff::Error::from(r));
            }
        }
        Ok(this)
    }

    /// Copy a converted frame to the GPU; the returned frame carries its
    /// colour description.
    fn upload(&self, yuv: &ff::frame::Video) -> Result<ff::frame::Video> {
        let mut gpu = ff::frame::Video::empty();
        // SAFETY: `frames` is an initialised frames context; both frames are
        // valid, and `gpu` gets its buffer from the pool before the copy.
        unsafe {
            let r = ff::ffi::av_hwframe_get_buffer(self.frames, gpu.as_mut_ptr(), 0);
            if r < 0 {
                bail!("no free VA-API frame: {}", ff::Error::from(r));
            }
            let r = ff::ffi::av_hwframe_transfer_data(gpu.as_mut_ptr(), yuv.as_ptr(), 0);
            if r < 0 {
                bail!("upload to the GPU: {}", ff::Error::from(r));
            }
            ff::ffi::av_frame_copy_props(gpu.as_mut_ptr(), yuv.as_ptr());
        }
        Ok(gpu)
    }
}

impl Drop for Vaapi {
    fn drop(&mut self) {
        // SAFETY: each is null or a reference we own; unref takes either.
        unsafe {
            ff::ffi::av_buffer_unref(&mut self.frames);
            ff::ffi::av_buffer_unref(&mut self.device);
        }
    }
}

pub struct FfmpegEncoder {
    enc: ff::encoder::Video,
    /// Declared after `enc`: the encoder is closed before its GPU frames go.
    vaapi: Option<Vaapi>,
    convert: Converter,
    yuv: ff::frame::Video,
    pts: i64,
    /// Capture instants of frames handed to the encoder, by pts. A hardware
    /// encoder may return a packet one call late.
    in_flight: VecDeque<(i64, Instant, Instant)>,
    /// Parameter sets from the last IDR, prepended to any IDR that arrives
    /// without them (§5.1). x264 repeats them itself; V4L2 drivers vary.
    param_sets: Vec<u8>,
}

static INIT: Once = Once::new();

fn init() {
    INIT.call_once(|| {
        let _ = ff::init();
        // FFmpeg's own log is noise next to ours (v4l2m2m probing in
        // particular logs every device it rejects).
        ff::util::log::set_level(ff::util::log::Level::Fatal);
    });
}

impl FfmpegEncoder {
    /// `width`/`height` are already even.
    pub fn new(kind: Kind, width: u32, height: u32, s: EncoderSettings) -> Result<Self> {
        if kind != Kind::Vaapi {
            return Self::open(kind, width, height, s, false);
        }
        // Intel's low-power encoder first: it runs in the GPU's fixed
        // hardware, with less delay and less load. Older GPUs and AMD have
        // only the full encoder.
        Self::open(kind, width, height, s, true)
            .or_else(|low| Self::open(kind, width, height, s, false).context(low))
    }

    fn open(
        kind: Kind,
        width: u32,
        height: u32,
        s: EncoderSettings,
        low_power: bool,
    ) -> Result<Self> {
        init();
        let name = match kind {
            Kind::X264 => "libx264",
            Kind::V4l2m2m => "h264_v4l2m2m",
            Kind::Vaapi => "h264_vaapi",
        };
        let codec = ff::encoder::find_by_name(name)
            .ok_or_else(|| anyhow!("this FFmpeg build has no {name}"))?;
        let format = pick_format(&codec, kind);
        let vaapi = (kind == Kind::Vaapi)
            .then(|| Vaapi::open(width, height))
            .transpose()?;

        let mut v = ff::codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()?;
        v.set_width(width);
        v.set_height(height);
        v.set_format(if vaapi.is_some() {
            Pixel::VAAPI
        } else {
            format
        });
        if let Some(gpu) = &vaapi {
            // SAFETY: a field write on a context we own and have not opened;
            // the context takes its own reference to the frames.
            unsafe { (*v.as_mut_ptr()).hw_frames_ctx = ff::ffi::av_buffer_ref(gpu.frames) };
        }
        v.set_time_base((1, 1_000_000));
        let fps = s.max_fps.round().max(1.0) as i32;
        v.set_frame_rate(Some((fps, 1)));
        v.set_max_b_frames(0);
        v.set_colorspace(color::Space::BT709);
        v.set_color_primaries(color::Primaries::BT709);
        v.set_color_transfer_characteristic(color::TransferCharacteristic::BT709);
        v.set_color_range(color::Range::MPEG);

        let mut opts = ff::Dictionary::new();
        match kind {
            Kind::X264 => {
                // Quality-targeted with a VBV cap: a static desktop costs
                // almost nothing, motion is held to the bitrate, and a
                // quarter-second buffer keeps one frame from stalling the link.
                let kbps = (s.bitrate_bps / 1000).max(500);
                v.set_max_bit_rate(s.bitrate_bps as usize);
                // SAFETY: plain field write on a context we own and have not opened.
                unsafe { (*v.as_mut_ptr()).rc_buffer_size = (s.bitrate_bps / 4) as i32 };
                opts.set("preset", "superfast");
                opts.set("tune", "zerolatency");
                opts.set("crf", "21");
                // A pict_type of I becomes an IDR, not a recovery-point I frame.
                opts.set("forced-idr", "1");
                // §5.3: keyframes only on demand.
                opts.set(
                    "x264-params",
                    &format!(
                        "keyint=infinite:scenecut=0:vbv-maxrate={kbps}:vbv-bufsize={}",
                        kbps / 4
                    ),
                );
                if s.threads > 0 {
                    opts.set("threads", &s.threads.to_string());
                }
            }
            Kind::V4l2m2m => {
                v.set_bit_rate(s.bitrate_bps as usize);
                // The longest GOP drivers accept without complaint; IDRs are
                // forced on demand anyway.
                v.set_gop(32_767);
            }
            Kind::Vaapi => {
                // A constant rate with half a second of buffer: the GPU holds
                // motion to the bitrate. One frame in, one packet out.
                v.set_bit_rate(s.bitrate_bps as usize);
                v.set_max_bit_rate(s.bitrate_bps as usize);
                // SAFETY: plain field write on a context we own and have not opened.
                unsafe { (*v.as_mut_ptr()).rc_buffer_size = (s.bitrate_bps / 2) as i32 };
                v.set_gop(32_767);
                opts.set("rc_mode", "CBR");
                opts.set("async_depth", "1");
                if low_power {
                    opts.set("low_power", "1");
                }
            }
        }
        let enc = v
            .open_with(opts)
            .with_context(|| format!("opening {name} at {width}x{height}"))?;

        let convert = Converter::new(width, height, format, band_count(height, s.threads))?;

        let yuv = new_video(format, width, height);

        Ok(Self {
            enc,
            vaapi,
            convert,
            yuv,
            pts: 0,
            in_flight: VecDeque::new(),
            param_sets: Vec::new(),
        })
    }

    /// The 4:2:0 format the encoder was opened with.
    pub fn format(&self) -> Pixel {
        self.yuv.format()
    }

    pub fn encode(
        &mut self,
        pixels: &[u8],
        stride: u32,
        format: PixelFormat,
        force_idr: bool,
        captured_at: Instant,
    ) -> Result<Vec<Encoded>> {
        let t0 = Instant::now();
        self.convert
            .convert(pixels, stride, format, &mut self.yuv)?;
        let mut yuv = std::mem::replace(&mut self.yuv, ff::frame::Video::empty());
        let out = self.submit(&mut yuv, force_idr, captured_at, t0);
        self.yuv = yuv;
        out
    }

    /// Encode a frame the convert stage already converted. The encoder takes
    /// a reference to its buffers, no copy; `encode_ms` then excludes the
    /// conversion.
    pub fn encode_yuv(
        &mut self,
        frame: &YuvFrame,
        force_idr: bool,
        captured_at: Instant,
    ) -> Result<Vec<Encoded>> {
        let t0 = Instant::now();
        let v = frame.video();
        if (v.format(), v.width(), v.height())
            != (self.yuv.format(), self.yuv.width(), self.yuv.height())
        {
            bail!(
                "converted frame is {:?} {}x{}, the encoder takes {:?} {}x{}",
                v.format(),
                v.width(),
                v.height(),
                self.yuv.format(),
                self.yuv.width(),
                self.yuv.height()
            );
        }
        let mut f = ff::frame::Video::empty();
        // SAFETY: both frames are valid; av_frame_ref shares the buffers by
        // reference count (pts and picture type are then set on our copy).
        if unsafe { ff::ffi::av_frame_ref(f.as_mut_ptr(), v.as_ptr()) } < 0 {
            bail!("av_frame_ref failed");
        }
        self.submit(&mut f, force_idr, captured_at, t0)
    }

    fn submit(
        &mut self,
        frame: &mut ff::frame::Video,
        force_idr: bool,
        captured_at: Instant,
        t0: Instant,
    ) -> Result<Vec<Encoded>> {
        frame.set_pts(Some(self.pts));
        frame.set_kind(if force_idr {
            ff::picture::Type::I
        } else {
            ff::picture::Type::None
        });
        match &self.vaapi {
            Some(gpu) => {
                let on_gpu = gpu.upload(frame)?;
                self.enc.send_frame(&on_gpu)
            }
            None => self.enc.send_frame(frame),
        }
        .context("send_frame")?;
        self.in_flight.push_back((self.pts, captured_at, t0));
        // 1/60 s apart in the time base; the encoder only needs monotonic pts.
        self.pts += 16_667;

        // Usually one packet per call; a hardware encoder can lag by one and
        // then return two. Every picture goes out: dropping a P frame would
        // corrupt the ones that reference it.
        let mut out = Vec::new();
        let mut pkt = ff::Packet::empty();
        loop {
            match self.enc.receive_packet(&mut pkt) {
                Ok(()) => {}
                Err(ff::Error::Other { errno }) if errno == ff::util::error::EAGAIN => break,
                Err(e) => return Err(e).context("receive_packet"),
            }
            let Some(data) = pkt.data() else { continue };
            let (captured_at, started) = self.take_in_flight(pkt.pts());
            if let Some(unit) = self.access_unit(data) {
                out.push(Encoded {
                    unit,
                    captured_at,
                    encode_ms: started.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }
        Ok(out)
    }

    fn take_in_flight(&mut self, pts: Option<i64>) -> (Instant, Instant) {
        while let Some(&(p, cap, started)) = self.in_flight.front() {
            self.in_flight.pop_front();
            if pts.is_none_or(|t| t <= p) {
                return (cap, started);
            }
        }
        let now = Instant::now();
        (now, now)
    }

    /// One packet is one picture; normalize it to an access unit and make
    /// sure an IDR carries SPS and PPS.
    fn access_unit(&mut self, data: &[u8]) -> Option<AccessUnit> {
        let mut unit = access_units(data).pop()?;
        if unit.is_idr {
            let mut sets = Vec::new();
            for nal in nal_units(&unit.annexb) {
                if matches!(NalType::of(nal), Some(NalType::Sps | NalType::Pps)) {
                    sets.extend_from_slice(&[0, 0, 0, 1]);
                    sets.extend_from_slice(nal);
                }
            }
            if sets.is_empty() {
                if self.param_sets.is_empty() {
                    return None;
                }
                let mut with = self.param_sets.clone();
                with.extend_from_slice(&unit.annexb);
                unit.annexb = with;
            } else {
                self.param_sets = sets;
            }
        }
        Some(unit)
    }
}

/// x264 wants planar I420; V4L2 encoders usually take NV12 and sometimes
/// only that. VA-API takes GPU frames, which we fill from NV12.
fn pick_format(codec: &ff::Codec, kind: Kind) -> Pixel {
    if kind == Kind::Vaapi {
        return Pixel::NV12;
    }
    let listed: Vec<Pixel> = codec
        .video()
        .ok()
        .and_then(|v| v.formats())
        .map(|f| f.collect())
        .unwrap_or_default();
    let prefs: &[Pixel] = match kind {
        Kind::X264 => &[Pixel::YUV420P, Pixel::NV12],
        Kind::V4l2m2m => &[Pixel::NV12, Pixel::YUV420P],
        Kind::Vaapi => unreachable!("returned above"),
    };
    prefs
        .iter()
        .copied()
        .find(|p| listed.is_empty() || listed.contains(p))
        .unwrap_or(prefs[0])
}
