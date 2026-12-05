//! The capture's GPU buffers: VA-API surfaces on the compositor's GPU, each
//! handed to the compositor as a `wl_buffer` through `zwp_linux_dmabuf_v1`.
//! The compositor draws a frame into one, and the encoder reads the surface
//! (`crate::gpu`, `encoder/vaapi.rs`); no picture passes through memory.
//!
//! [`GpuAlloc`] has its own event queue, so asking the compositor for a
//! buffer is a plain call for the capture loop.

use std::os::fd::AsFd;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ffmpeg_next::format::Pixel;
use tracing::info;
use wayland_client::protocol::{wl_buffer, wl_registry};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_buffer_params_v1, zwp_linux_dmabuf_v1,
};

use super::dispatch_until;
use crate::gpu;

/// What a capture session says of the dmabufs it takes.
#[derive(Default)]
pub(super) struct Offer {
    /// The `dev_t` of the GPU they must be on.
    pub(super) device: Option<u64>,
    /// The fourccs, each with its modifiers.
    pub(super) formats: Vec<(u32, Vec<u64>)>,
}

impl Offer {
    /// The first layout of [`LAYOUTS`] among the offered fourccs.
    fn layout(&self) -> Option<(u32, Pixel)> {
        LAYOUTS
            .into_iter()
            .find(|(fourcc, _)| self.formats.iter().any(|(f, _)| f == fourcc))
    }

    fn takes(&self, fourcc: u32, modifier: u64) -> bool {
        self.formats
            .iter()
            .any(|(f, modifiers)| *f == fourcc && modifiers.contains(&modifier))
    }
}

/// DRM fourccs a compositor captures in, with FFmpeg's name for each, in
/// order of preference (`XR24`, `AR24`, `XB24`, `AB24`).
const LAYOUTS: [(u32, Pixel); 4] = [
    (0x3432_5258, Pixel::BGRZ),
    (0x3432_5241, Pixel::BGRA),
    (0x3432_4258, Pixel::RGBZ),
    (0x3432_4241, Pixel::RGBA),
];

/// One VA-API surface the compositor writes into, as its `wl_buffer`.
pub(super) struct GpuBuffer {
    pub(super) surface: ffmpeg_next::frame::Video,
    pub(super) buffer: wl_buffer::WlBuffer,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl Drop for GpuBuffer {
    /// A frame lent out keeps its own reference to the surface.
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

/// The Wayland side: the dmabuf global, and the compositor's answer to the
/// buffer request in flight.
#[derive(Default)]
struct Wire {
    dmabuf: Option<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1>,
    /// `Some(None)`: the compositor refused the buffer.
    answer: Option<Option<wl_buffer::WlBuffer>>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for Wire {
    fn event(
        wire: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            // Version 3 has modifiers; 4 adds nothing we use.
            if interface == "zwp_linux_dmabuf_v1" && version >= 3 {
                wire.dmabuf = Some(registry.bind(name, 3, qh, ()));
            }
        }
    }
}

impl Dispatch<zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1, ()> for Wire {
    fn event(
        wire: &mut Self,
        _: &zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1,
        event: zwp_linux_buffer_params_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use zwp_linux_buffer_params_v1::Event;
        match event {
            Event::Created { buffer } => wire.answer = Some(Some(buffer)),
            Event::Failed => wire.answer = Some(None),
            _ => {}
        }
    }

    wayland_client::event_created_child!(Wire, zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1, [
        zwp_linux_buffer_params_v1::EVT_CREATED_OPCODE => (wl_buffer::WlBuffer, ()),
    ]);
}

impl Dispatch<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1, ()> for Wire {
    /// The formats of the whole compositor; the session's own list counts.
    fn event(
        _: &mut Self,
        _: &zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
        _: zwp_linux_dmabuf_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_buffer::WlBuffer, ()> for Wire {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        _: wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

/// Makes the capture's GPU buffers.
pub(super) struct GpuAlloc {
    conn: Connection,
    queue: EventQueue<Wire>,
    wire: Wire,
    dmabuf: zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
    device: gpu::Device,
    node: PathBuf,
    fourcc: u32,
    layout: Pixel,
    /// The pool for the current buffer size.
    frames: Option<(gpu::Frames, (u32, u32))>,
}

impl GpuAlloc {
    /// For a session with this offer; errs with the reason GPU buffers
    /// cannot be used for it.
    pub(super) fn new(conn: &Connection, offer: &Offer) -> Result<Self> {
        if gpu::gave_up() {
            bail!("GPU frames failed earlier in this run");
        }
        let dev = offer
            .device
            .context("the capture session takes no dmabufs")?;
        let (fourcc, layout) = offer
            .layout()
            .context("the capture session takes no 4-byte RGB dmabufs")?;
        let mut queue = conn.new_event_queue::<Wire>();
        let mut wire = Wire::default();
        conn.display().get_registry(&queue.handle(), ());
        queue.roundtrip(&mut wire)?;
        let dmabuf = wire
            .dmabuf
            .take()
            .context("the compositor has no zwp_linux_dmabuf_v1 version 3")?;
        let node = gpu::render_node(dev).context("the compositor's GPU has no render node")?;
        let device = gpu::Device::open(Some(&node))?;
        Ok(Self {
            conn: conn.clone(),
            queue,
            wire,
            dmabuf,
            device,
            node,
            fourcc,
            layout,
            frames: None,
        })
    }

    /// A buffer of this size that the session takes. Waits for the
    /// compositor's answer, so a buffer it cannot use is an error here and
    /// not a failed frame later.
    pub(super) fn buffer(&mut self, offer: &Offer, width: u32, height: u32) -> Result<GpuBuffer> {
        if width % 2 != 0 || height % 2 != 0 {
            // 4:2:0 needs even sizes; the memory path crops, the GPU would
            // have to rescale.
            bail!("{width}x{height} is not an even size");
        }
        let fresh = self
            .frames
            .as_ref()
            .is_none_or(|(_, size)| *size != (width, height));
        if fresh {
            let frames = gpu::Frames::new(&self.device, self.layout, width, height, 0)?;
            self.frames = Some((frames, (width, height)));
        }
        let (frames, _) = self.frames.as_ref().expect("set above");
        let surface = frames.alloc()?;
        let exported = gpu::export(&surface)?;
        if exported.format != self.fourcc {
            bail!(
                "the GPU made a {:#x} surface for {:?}",
                exported.format,
                self.layout
            );
        }
        if !offer.takes(exported.format, exported.modifier) {
            bail!(
                "the compositor does not draw into {:?} buffers with modifier {:#x}",
                self.layout,
                exported.modifier
            );
        }
        let params = self.dmabuf.create_params(&self.queue.handle(), ());
        for (i, p) in exported.planes.iter().enumerate() {
            params.add(
                p.fd.as_fd(),
                i as u32,
                p.offset,
                p.stride,
                (exported.modifier >> 32) as u32,
                exported.modifier as u32,
            );
        }
        self.wire.answer = None;
        params.create(
            width as i32,
            height as i32,
            exported.format,
            zwp_linux_buffer_params_v1::Flags::empty(),
        );
        let answered = dispatch_until(
            &self.conn,
            &mut self.queue,
            &mut self.wire,
            Instant::now() + Duration::from_secs(2),
            "its answer to a GPU buffer",
            |wire| wire.answer.is_some(),
        );
        params.destroy();
        answered?;
        let buffer = self
            .wire
            .answer
            .take()
            .flatten()
            .context("the compositor refused the GPU buffer")?;
        if fresh {
            info!(
                "capturing into GPU buffers on {}: {:?}, modifier {:#x}",
                self.node.display(),
                self.layout,
                exported.modifier
            );
        }
        Ok(GpuBuffer {
            surface,
            buffer,
            width,
            height,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_follows_what_the_session_takes() {
        const XR24: u32 = 0x3432_5258;
        const AB24: u32 = 0x3432_4241;
        const NV12: u32 = 0x3231_564e;
        let offer = |formats: &[(u32, Vec<u64>)]| Offer {
            device: None,
            formats: formats.to_vec(),
        };
        let all = [(NV12, vec![0]), (AB24, vec![0, 7]), (XR24, vec![7])];
        assert_eq!(offer(&all).layout(), Some((XR24, Pixel::BGRZ)));
        assert_eq!(offer(&all[..2]).layout(), Some((AB24, Pixel::RGBA)));
        assert_eq!(offer(&all[..1]).layout(), None);
        assert!(offer(&all).takes(XR24, 7));
        assert!(!offer(&all).takes(XR24, 0), "a modifier of another format");
        assert!(!offer(&all).takes(0x1234, 7));
    }
}
