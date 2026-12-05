//! H.264 through the system FFmpeg: libx264 in software, a V4L2 mem2mem
//! hardware encoder, or VA-API on an Intel or AMD GPU. Capture hands us
//! 4-byte RGB pixels in the compositor's byte order ([`PixelFormat`]);
//! swscale converts them to the encoder's 4:2:0 format with BT.709
//! limited-range coefficients, which the stream's VUI announces so the
//! receiver converts back the same way ([`Converter`], in parallel bands).
//!
//! VA-API has a second way in ([`Feed`]): capture delivers the picture in a
//! GPU surface, and the GPU converts and encodes it (`vaapi.rs`).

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
use super::vaapi::{GpuConvert, Upload};
use super::{Encoded, EncoderSettings};
use crate::backend::PixelFormat;
use crate::gpu::GpuFrame;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    X264,
    V4l2m2m,
    Vaapi,
}

/// How a frame gets to the encoder.
enum Feed {
    /// The encoder reads the converted frame from memory.
    Memory,
    /// VA-API: the converted frame is copied into a surface.
    Upload(Upload),
    /// VA-API: capture delivers surfaces, and the GPU converts them.
    Gpu(GpuConvert),
}

impl Feed {
    /// The frames context a VA-API encoder is opened with (borrowed).
    fn frames(&self) -> Option<*mut ff::ffi::AVBufferRef> {
        match self {
            Feed::Memory => None,
            Feed::Upload(u) => Some(u.frames()),
            Feed::Gpu(g) => Some(g.frames()),
        }
    }
}

/// The colour conversion on the CPU and the frame it writes.
struct Software {
    convert: Converter,
    yuv: ff::frame::Video,
}

pub struct FfmpegEncoder {
    enc: ff::encoder::Video,
    /// Declared after `enc`: the encoder is closed before its GPU frames go.
    feed: Feed,
    /// None when capture delivers GPU frames.
    software: Option<Software>,
    pts: i64,
    /// Capture instants of frames handed to the encoder, by pts. A hardware
    /// encoder may return a packet one call late.
    in_flight: VecDeque<(i64, Instant, Instant)>,
    /// Parameter sets from the last IDR, prepended to any IDR that arrives
    /// without them (§5.1). x264 repeats them itself; V4L2 drivers vary.
    param_sets: Vec<u8>,
}

const GPU_ONLY: &str = "this encoder takes GPU frames only";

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
        init();
        let feed = match kind {
            Kind::Vaapi => Feed::Upload(Upload::open(width, height)?),
            Kind::X264 | Kind::V4l2m2m => Feed::Memory,
        };
        Self::with_feed(kind, width, height, s, feed)
    }

    /// A VA-API encoder for the GPU frames of one capture (`first` is one of
    /// them); it takes no other kind of frame.
    pub fn for_gpu(first: &GpuFrame, s: EncoderSettings) -> Result<Self> {
        init();
        let (width, height) = first.dimensions();
        let feed = Feed::Gpu(GpuConvert::new(first)?);
        Self::with_feed(Kind::Vaapi, width, height, s, feed)
    }

    fn with_feed(
        kind: Kind,
        width: u32,
        height: u32,
        s: EncoderSettings,
        feed: Feed,
    ) -> Result<Self> {
        let open = |low_power| Self::open_codec(kind, width, height, s, &feed, low_power);
        let (enc, software) = match kind {
            // Intel's low-power encoder first: it runs in the GPU's fixed
            // hardware, with less delay and less load. Older GPUs and AMD
            // have only the full encoder.
            Kind::Vaapi => open(true).or_else(|low| {
                tracing::debug!("VA-API low-power encoder: {low:#}");
                open(false)
            })?,
            Kind::X264 | Kind::V4l2m2m => open(false)?,
        };
        Ok(Self {
            enc,
            feed,
            software,
            pts: 0,
            in_flight: VecDeque::new(),
            param_sets: Vec::new(),
        })
    }

    fn open_codec(
        kind: Kind,
        width: u32,
        height: u32,
        s: EncoderSettings,
        feed: &Feed,
        low_power: bool,
    ) -> Result<(ff::encoder::Video, Option<Software>)> {
        let name = match kind {
            Kind::X264 => "libx264",
            Kind::V4l2m2m => "h264_v4l2m2m",
            Kind::Vaapi => "h264_vaapi",
        };
        let codec = ff::encoder::find_by_name(name)
            .ok_or_else(|| anyhow!("this FFmpeg build has no {name}"))?;
        let format = pick_format(&codec, kind);
        let gpu_frames = feed.frames();

        let mut v = ff::codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()?;
        v.set_width(width);
        v.set_height(height);
        v.set_format(if gpu_frames.is_some() {
            Pixel::VAAPI
        } else {
            format
        });
        if let Some(frames) = gpu_frames {
            // SAFETY: a field write on a context we own and have not opened;
            // `frames` is valid while `feed` is, and the context gets its own
            // reference to it.
            unsafe { (*v.as_mut_ptr()).hw_frames_ctx = ff::ffi::av_buffer_ref(frames) };
        }
        v.set_time_base((1, 1_000_000));
        let fps = s.max_fps.round().max(1.0) as i32;
        v.set_frame_rate(Some((fps, 1)));
        v.set_max_b_frames(0);
        // The VUI names the matrix and the range, which the receiver needs to
        // get the RGB values back, and leaves primaries and transfer
        // unspecified. A Linux desktop is not colour-managed: its values go
        // to each panel as they are. With primaries and a transfer named,
        // an iPad converts them into its wide-gamut panel, and the picture
        // looks pale next to the laptop's.
        v.set_colorspace(color::Space::BT709);
        v.set_color_primaries(color::Primaries::Unspecified);
        v.set_color_transfer_characteristic(color::TransferCharacteristic::Unspecified);
        v.set_color_range(color::Range::MPEG);

        let mut opts = ff::Dictionary::new();
        // Faster than High@L5.2 allows (only with --panel-rate): FFmpeg would
        // signal a level 6, which VA-API drivers refuse; Apple's decoders
        // take such a stream as 5.2.
        if past_level_5_2(width, height, fps) {
            opts.set("level", "5.2");
        }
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

        let software = match feed {
            Feed::Gpu(_) => None,
            Feed::Memory | Feed::Upload(_) => Some(Software {
                convert: Converter::new(width, height, format, band_count(height, s.threads))?,
                yuv: new_video(format, width, height),
            }),
        };
        Ok((enc, software))
    }

    /// The 4:2:0 format converted frames are taken in; `None` for an
    /// encoder of GPU frames.
    pub fn format(&self) -> Option<Pixel> {
        self.software.as_ref().map(|s| s.yuv.format())
    }

    /// Whether this encoder was opened for GPU frames like `frame`.
    pub fn takes_gpu(&self, frame: &GpuFrame) -> bool {
        matches!(&self.feed, Feed::Gpu(convert) if convert.takes(frame))
    }

    /// Encode a picture that capture left in a GPU surface.
    pub fn encode_gpu(
        &mut self,
        frame: &GpuFrame,
        force_idr: bool,
        captured_at: Instant,
    ) -> Result<Vec<Encoded>> {
        let t0 = Instant::now();
        let Feed::Gpu(convert) = &mut self.feed else {
            bail!("this encoder takes frames in memory");
        };
        let mut nv12 = convert.convert(frame, self.pts)?;
        self.submit(&mut nv12, force_idr, captured_at, t0)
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
        let sw = self.software.as_mut().context(GPU_ONLY)?;
        sw.convert.convert(pixels, stride, format, &mut sw.yuv)?;
        let mut yuv = std::mem::replace(&mut sw.yuv, ff::frame::Video::empty());
        let out = self.submit(&mut yuv, force_idr, captured_at, t0);
        if let Some(sw) = self.software.as_mut() {
            sw.yuv = yuv;
        }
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
        let own = &self.software.as_ref().context(GPU_ONLY)?.yuv;
        if (v.format(), v.width(), v.height()) != (own.format(), own.width(), own.height()) {
            bail!(
                "converted frame is {:?} {}x{}, the encoder takes {:?} {}x{}",
                v.format(),
                v.width(),
                v.height(),
                own.format(),
                own.width(),
                own.height()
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
        match &self.feed {
            Feed::Upload(gpu) => {
                let on_gpu = gpu.upload(frame)?;
                self.enc.send_frame(&on_gpu)
            }
            Feed::Memory | Feed::Gpu(_) => self.enc.send_frame(frame),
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

/// Whether `fps` pictures a second of this size are more macroblocks than
/// H.264 level 5.2 allows (MaxMBPS 2,073,600).
fn past_level_5_2(width: u32, height: u32, fps: i32) -> bool {
    let macroblocks = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    macroblocks * fps.max(0) as u64 > 2_073_600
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

#[cfg(test)]
mod tests {
    use super::past_level_5_2;

    #[test]
    fn an_ipad_pro_at_120_is_past_level_5_2() {
        assert!(past_level_5_2(2732, 2048, 120));
        assert!(!past_level_5_2(2732, 2048, 93));
        assert!(!past_level_5_2(2388, 1668, 120));
    }
}
