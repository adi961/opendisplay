//! H.264 encoding behind one [`Encoder`] shape, with the backend picked at
//! run time (#360):
//!
//! 1. `v4l2m2m` — any V4L2 stateful mem2mem encoder through FFmpeg
//!    (`h264_v4l2m2m`): Raspberry Pi, Rockchip, and Asahi's AVE once a
//!    driver ships. Never auto-selected unless a device accepts the session;
//!    skipped without asking FFmpeg when no `/dev/video*` node is one.
//! 2. `vaapi` — an Intel or AMD GPU through FFmpeg (`h264_vaapi`), Intel's
//!    low-power encoder first. Where capture delivers GPU frames
//!    ([`FrameBuf::Gpu`]) the GPU also converts them and the CPU never
//!    reads a picture; else frames are converted on the CPU and uploaded.
//! 3. `x264` — libx264 through FFmpeg, `tune=zerolatency`. The software
//!    default: several times faster than OpenH264 on the same cores.
//! 4. `openh264` — compiled in, so it works even where the system FFmpeg was
//!    built without libx264 (Fedora's `ffmpeg-free`).

mod convert;
mod ffmpeg;
mod openh264;
mod stage;
mod v4l2;
mod vaapi;

pub use stage::{ConvertStage, MIN_STAGE_WIDTH, YuvFrame};

use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use clap::ValueEnum;
use ffmpeg_next as ff;
use opendisplay_proto::video::AccessUnit;
use tracing::{debug, info};

use crate::backend::{Frame, FrameBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    /// First that opens: v4l2m2m, vaapi, x264, openh264.
    Auto,
    V4l2m2m,
    Vaapi,
    X264,
    Openh264,
}

/// `false` when no `/dev/video*` node is a V4L2 H.264 encoder, so
/// [`Backend::V4l2m2m`] cannot open; `true` when one is, or when a node
/// could not be asked.
pub fn v4l2m2m_present() -> bool {
    v4l2::h264_encoder() != v4l2::Presence::Absent
}

/// Whether capture should deliver GPU frames
/// ([`crate::backend::CaptureOptions::gpu`]) for an encoder asked for as
/// `backend`: it may be VA-API, and VA-API encodes H.264 on this machine
/// (tried once in a run). A GPU that only decodes, or a virtual one, would
/// else cost every run a display that is built twice.
pub fn wants_gpu_frames(backend: Backend) -> bool {
    static VAAPI_ENCODES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    backend.takes_gpu_frames()
        && *VAAPI_ENCODES.get_or_init(|| {
            let small = EncoderSettings {
                backend: Backend::Vaapi,
                bitrate_bps: 1_000_000,
                max_fps: 60.0,
                threads: 1,
            };
            ffmpeg::FfmpegEncoder::new(ffmpeg::Kind::Vaapi, 640, 480, small).is_ok()
        })
}

impl Backend {
    /// Whether an encoder asked for as `self` may be the one that reads GPU
    /// frames ([`Encoder::for_frame`]).
    fn takes_gpu_frames(self) -> bool {
        matches!(self, Backend::Auto | Backend::Vaapi)
    }

    fn label(self) -> &'static str {
        match self {
            Backend::Auto => "auto",
            Backend::V4l2m2m => "V4L2 M2M (hardware)",
            Backend::Vaapi => "VA-API (hardware)",
            Backend::X264 => "x264",
            Backend::Openh264 => "OpenH264",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EncoderSettings {
    pub backend: Backend,
    pub bitrate_bps: u32,
    pub max_fps: f32,
    /// 0 = let the backend decide.
    pub threads: u16,
}

/// One encoded picture ready for the wire.
pub struct Encoded {
    pub unit: AccessUnit,
    pub captured_at: Instant,
    pub encode_ms: f64,
}

enum Imp {
    Ffmpeg(ffmpeg::FfmpegEncoder),
    OpenH264(Box<openh264::OpenH264Encoder>),
}

pub struct Encoder {
    imp: Imp,
    backend: Backend,
    width: u32,
    height: u32,
}

impl Encoder {
    /// Open the requested backend, or the first working one for
    /// [`Backend::Auto`]. I420 needs even dimensions; an odd panel loses a
    /// row/column.
    pub fn new(width: u32, height: u32, s: EncoderSettings) -> Result<Self> {
        let (width, height) = (width & !1, height & !1);
        let order: &[Backend] = match s.backend {
            Backend::Auto => &[
                Backend::V4l2m2m,
                Backend::Vaapi,
                Backend::X264,
                Backend::Openh264,
            ],
            Backend::V4l2m2m => &[Backend::V4l2m2m],
            Backend::Vaapi => &[Backend::Vaapi],
            Backend::X264 => &[Backend::X264],
            Backend::Openh264 => &[Backend::Openh264],
        };
        let mut errors = Vec::new();
        for &b in order {
            let imp = match b {
                Backend::V4l2m2m if !v4l2m2m_present() => {
                    debug!("encoder {}: no V4L2 H.264 encoder device", b.label());
                    if s.backend == Backend::Auto {
                        continue;
                    }
                    Err(anyhow!("no V4L2 H.264 encoder device"))
                }
                Backend::V4l2m2m => {
                    ffmpeg::FfmpegEncoder::new(ffmpeg::Kind::V4l2m2m, width, height, s)
                        .map(Imp::Ffmpeg)
                }
                Backend::Vaapi => ffmpeg::FfmpegEncoder::new(ffmpeg::Kind::Vaapi, width, height, s)
                    .map(Imp::Ffmpeg),
                Backend::X264 => ffmpeg::FfmpegEncoder::new(ffmpeg::Kind::X264, width, height, s)
                    .map(Imp::Ffmpeg),
                Backend::Openh264 => openh264::OpenH264Encoder::new(width, height, s)
                    .map(|e| Imp::OpenH264(Box::new(e))),
                Backend::Auto => unreachable!(),
            };
            match imp {
                Ok(imp) => {
                    if !errors.is_empty() {
                        info!("encoder: using {} ({})", b.label(), errors.join("; "));
                    }
                    return Ok(Self {
                        imp,
                        backend: b,
                        width,
                        height,
                    });
                }
                Err(e) => {
                    debug!("encoder {} unavailable: {e:#}", b.label());
                    errors.push(format!("{} unavailable: {e:#}", b.label()));
                }
            }
        }
        bail!("no H.264 encoder could be opened: {}", errors.join("; "))
    }

    /// The encoder for frames like `frame`: [`Encoder::new`] at its size
    /// for a frame in memory; for a GPU frame VA-API on the frame's device,
    /// which is the one backend that reads them.
    pub fn for_frame(frame: &Frame, s: EncoderSettings) -> Result<Self> {
        let (width, height) = frame.dimensions();
        let FrameBuf::Gpu(gpu) = &frame.buf else {
            return Self::new(width, height, s);
        };
        if !s.backend.takes_gpu_frames() {
            bail!("{} cannot encode GPU frames", s.backend.label());
        }
        Ok(Self {
            imp: Imp::Ffmpeg(ffmpeg::FfmpegEncoder::for_gpu(gpu, s)?),
            backend: Backend::Vaapi,
            width,
            height,
        })
    }

    /// Whether this encoder can encode `frame`; if not, open another with
    /// [`Encoder::for_frame`].
    pub fn takes(&self, frame: &Frame) -> bool {
        let (w, h) = frame.dimensions();
        (w & !1, h & !1) == (self.width, self.height)
            && match (&frame.buf, &self.imp) {
                (FrameBuf::Gpu(g), Imp::Ffmpeg(e)) => e.takes_gpu(g),
                (FrameBuf::Gpu(_), Imp::OpenH264(_)) => false,
                (_, Imp::Ffmpeg(e)) => e.format().is_some(),
                (_, Imp::OpenH264(_)) => true,
            }
    }

    /// The backend that actually opened; pass it back in [`EncoderSettings`]
    /// so a resize does not probe again.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    pub fn label(&self) -> &'static str {
        self.backend.label()
    }

    /// The 4:2:0 format this encoder takes pre-converted frames in
    /// ([`FrameBuf::Yuv`] from a [`ConvertStage`]), if any.
    pub fn yuv_format(&self) -> Option<ff::format::Pixel> {
        match &self.imp {
            Imp::Ffmpeg(e) => e.format(),
            // OpenH264 converts with its own coefficients and announces no
            // BT.709 colour; its frames stay unconverted.
            Imp::OpenH264(_) => None,
        }
    }

    /// Encode one frame: 4-byte RGB pixels in the capture's byte order
    /// ([`crate::backend::PixelFormat`]), already converted by a
    /// [`ConvertStage`], or in a GPU surface (for an encoder from
    /// [`Encoder::for_frame`]). Returns the pictures the encoder produced, in order: usually
    /// one, none when it skipped the frame or holds it, two when a lagging
    /// encoder catches up.
    pub fn encode(&mut self, frame: &Frame, force_idr: bool) -> Result<Vec<Encoded>> {
        match (&frame.buf, &mut self.imp) {
            (
                FrameBuf::Cpu {
                    pixels,
                    stride,
                    format,
                    ..
                },
                Imp::Ffmpeg(e),
            ) => e.encode(pixels, *stride, *format, force_idr, frame.captured_at),
            (
                FrameBuf::Cpu {
                    pixels,
                    stride,
                    format,
                    ..
                },
                Imp::OpenH264(e),
            ) => e.encode(pixels, *stride, *format, force_idr, frame.captured_at),
            (FrameBuf::Yuv(y), Imp::Ffmpeg(e)) => e.encode_yuv(y, force_idr, frame.captured_at),
            (FrameBuf::Yuv(_), _) => bail!("{} takes RGB frames only", self.label()),
            (FrameBuf::Gpu(g), Imp::Ffmpeg(e)) => e.encode_gpu(g, force_idr, frame.captured_at),
            (FrameBuf::Gpu(_), _) => bail!("{} cannot encode GPU frames", self.label()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PixelFormat, Pixels};
    use crate::gpu::tests::picture;

    fn settings(backend: Backend) -> EncoderSettings {
        EncoderSettings {
            backend,
            bitrate_bps: 8_000_000,
            max_fps: 60.0,
            threads: 1,
        }
    }

    fn frame(buf: FrameBuf) -> Frame {
        Frame {
            captured_at: Instant::now(),
            presentation_ns: None,
            buf,
        }
    }

    /// The first picture of an H.264 stream as (Y, U, V) at its centre.
    fn decoded_centre(annexb: &[u8]) -> (u8, u8, u8) {
        let codec = ff::decoder::find(ff::codec::Id::H264).expect("an H.264 decoder");
        let mut dec = ff::codec::context::Context::new_with_codec(codec)
            .decoder()
            .video()
            .unwrap();
        dec.send_packet(&ff::Packet::copy(annexb)).unwrap();
        dec.send_eof().unwrap();
        let mut v = ff::frame::Video::empty();
        dec.receive_frame(&mut v).unwrap();
        assert_eq!(v.format(), ff::format::Pixel::YUV420P);
        // The VUI names the matrix only: the receiver shows the values on
        // its panel as they are, as a Linux desktop does.
        assert_eq!(v.color_space(), ff::util::color::Space::BT709);
        assert_eq!(v.color_primaries(), ff::util::color::Primaries::Unspecified);
        assert_eq!(
            v.color_transfer_characteristic(),
            ff::util::color::TransferCharacteristic::Unspecified
        );
        let at =
            |plane: usize, x: u32, y: u32| v.data(plane)[y as usize * v.stride(plane) + x as usize];
        let (x, y) = (v.width() / 2, v.height() / 2);
        (at(0, x, y), at(1, x / 2, y / 2), at(2, x / 2, y / 2))
    }

    #[test]
    fn gpu_frames_are_converted_and_encoded_on_the_gpu() {
        // #3366cc; in BT.709 limited range that is Y 101, U 178, V 101.
        let colour = [0xcc, 0x66, 0x33];
        let Some(gpu) = picture(1280, 720, colour) else {
            eprintln!("no VA-API; skipped");
            return;
        };
        let gpu = frame(FrameBuf::Gpu(gpu));
        let mut enc = match Encoder::for_frame(&gpu, settings(Backend::Auto)) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("no VA-API H.264 encoder ({e:#}); skipped");
                return;
            }
        };
        assert_eq!(enc.backend(), Backend::Vaapi);
        assert!(enc.takes(&gpu));
        assert_eq!(
            enc.yuv_format(),
            None,
            "nothing for the convert stage to do"
        );

        let first = enc.encode(&gpu, true).unwrap();
        assert_eq!(first.len(), 1);
        assert!(first[0].unit.is_idr);
        let (y, u, v) = decoded_centre(&first[0].unit.annexb);
        for (got, want) in [(y, 101), (u, 178), (v, 101)] {
            assert!(got.abs_diff(want) <= 3, "decoded ({y}, {u}, {v})");
        }
        let second = enc.encode(&gpu, false).unwrap();
        assert_eq!(second.len(), 1);
        assert!(!second[0].unit.is_idr);

        // A capture restarted for the same output: another pool, same device.
        let restarted = frame(FrameBuf::Gpu(picture(1280, 720, colour).unwrap()));
        assert!(enc.takes(&restarted));
        assert_eq!(enc.encode(&restarted, false).unwrap().len(), 1);

        // Another size, or a frame in memory, needs another encoder.
        let resized = frame(FrameBuf::Gpu(picture(640, 480, colour).unwrap()));
        assert!(!enc.takes(&resized));
        let memory = frame(FrameBuf::Cpu {
            pixels: Pixels::Owned(vec![0; 1280 * 720 * 4]),
            width: 1280,
            height: 720,
            stride: 1280 * 4,
            format: PixelFormat::Xrgb8888,
        });
        assert!(!enc.takes(&memory));
        assert!(enc.encode(&memory, false).is_err());

        // Only VA-API reads GPU frames.
        assert!(Encoder::for_frame(&gpu, settings(Backend::X264)).is_err());
        assert!(!wants_gpu_frames(Backend::X264));
        assert!(wants_gpu_frames(Backend::Auto), "VA-API encodes here");
    }

    #[test]
    fn an_encoder_of_frames_in_memory_takes_no_gpu_frame() {
        let Some(gpu) = picture(1280, 720, [0, 0, 0]) else {
            eprintln!("no VA-API; skipped");
            return;
        };
        let Ok(enc) = Encoder::new(1280, 720, settings(Backend::Vaapi)) else {
            eprintln!("no VA-API H.264 encoder; skipped");
            return;
        };
        assert!(!enc.takes(&frame(FrameBuf::Gpu(gpu))));
        assert!(enc.yuv_format().is_some());
    }
}
