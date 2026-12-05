//! Frames that stay on the GPU, through FFmpeg's VA-API device.
//!
//! Capture allocates its buffers as VA-API surfaces ([`Frames::alloc`]),
//! hands them to the compositor as dmabufs ([`export`]) and passes each
//! filled one to the encoder as a [`GpuFrame`]: the picture is converted and
//! encoded on the GPU and never read by the CPU.
//!
//! Nothing here knows Wayland or H.264; `wayland/capture.rs` and
//! `encoder/vaapi.rs` are the two users.

use std::ffi::CString;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context as _, Result, bail};
use ff::ffi;
use ff::format::Pixel;
use ffmpeg_next as ff;
use tracing::warn;

/// A counted reference to an FFmpeg buffer: a device or a frames context.
pub(crate) struct BufRef(*mut ffi::AVBufferRef);

// SAFETY: FFmpeg's buffer reference counts are atomic, and what the two kinds
// of buffer here point to (a VA-API device, a frames pool) is made for use
// from several threads.
unsafe impl Send for BufRef {}
unsafe impl Sync for BufRef {}

impl BufRef {
    /// Take over a reference FFmpeg just gave us; `None` for null.
    ///
    /// # Safety
    /// `raw` is null or a reference the caller owns and gives up.
    unsafe fn owned(raw: *mut ffi::AVBufferRef) -> Option<Self> {
        (!raw.is_null()).then_some(Self(raw))
    }

    /// A new reference to a buffer somebody else holds; `None` for null.
    ///
    /// # Safety
    /// `raw` is null or valid for the duration of the call.
    pub(crate) unsafe fn borrowed(raw: *mut ffi::AVBufferRef) -> Option<Self> {
        if raw.is_null() {
            return None;
        }
        // SAFETY: valid per the contract; the new reference is ours.
        unsafe { Self::owned(ffi::av_buffer_ref(raw)) }
    }

    pub(crate) fn as_ptr(&self) -> *mut ffi::AVBufferRef {
        self.0
    }
}

impl Clone for BufRef {
    fn clone(&self) -> Self {
        // SAFETY: `self.0` is valid; av_buffer_ref only fails out of memory.
        unsafe { Self::borrowed(self.0) }.expect("av_buffer_ref: out of memory")
    }
}

impl Drop for BufRef {
    fn drop(&mut self) {
        // SAFETY: a reference we own, released once.
        unsafe { ffi::av_buffer_unref(&mut self.0) };
    }
}

/// An FFmpeg return code as a `Result`; `what` names the failed step.
pub(crate) fn check(code: i32, what: &str) -> Result<()> {
    if code < 0 {
        bail!("{what}: {}", ff::Error::from(code));
    }
    Ok(())
}

/// An open VA-API device (one driver connection to one GPU).
#[derive(Clone)]
pub struct Device(BufRef);

/// The devices opened so far, by render node (`None`: the default one). A
/// device stays open for the life of the process: surfaces of one capture
/// and the encoder that reads them must share it, across capture restarts.
static OPEN: Mutex<Vec<(Option<PathBuf>, Device)>> = Mutex::new(Vec::new());

impl Device {
    /// The device of a render node (`/dev/dri/renderD128`), or the default.
    pub fn open(node: Option<&Path>) -> Result<Self> {
        let _ = ff::init();
        let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, d)) = open.iter().find(|(p, _)| p.as_deref() == node) {
            return Ok(d.clone());
        }
        let path = node
            .map(|p| CString::new(p.as_os_str().as_bytes()))
            .transpose()
            .context("render node path")?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: plain FFI; `path` outlives the call, and on success `raw`
        // is a new reference we own.
        let r = unsafe {
            ffi::av_hwdevice_ctx_create(
                &mut raw,
                ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                std::ptr::null_mut(),
                0,
            )
        };
        let where_ = node.map_or("the default device".into(), |p| p.display().to_string());
        check(r, &format!("no VA-API on {where_}"))?;
        // SAFETY: success, so `raw` is ours.
        let device = Device(unsafe { BufRef::owned(raw) }.context("no VA-API device")?);
        open.push((node.map(Path::to_path_buf), device.clone()));
        Ok(device)
    }
}

/// A pool of VA-API surfaces of one size and pixel layout.
#[derive(Clone)]
pub struct Frames(BufRef);

impl Frames {
    /// `layout` is what a surface holds ([`Pixel::NV12`], [`Pixel::BGRZ`]…).
    /// `pool` surfaces are made up front; 0 makes each one when asked for.
    pub fn new(
        device: &Device,
        layout: Pixel,
        width: u32,
        height: u32,
        pool: usize,
    ) -> Result<Self> {
        // SAFETY: the device is valid; the new context is ours (wrapped at
        // once, so an early return frees it), and its fields are written
        // before it is initialised, as FFmpeg asks.
        unsafe {
            let frames = BufRef::owned(ffi::av_hwframe_ctx_alloc(device.0.as_ptr()))
                .context("av_hwframe_ctx_alloc failed")?;
            let ctx = (*frames.as_ptr()).data as *mut ffi::AVHWFramesContext;
            (*ctx).format = Pixel::VAAPI.into();
            (*ctx).sw_format = layout.into();
            (*ctx).width = width as i32;
            (*ctx).height = height as i32;
            (*ctx).initial_pool_size = pool as i32;
            check(
                ffi::av_hwframe_ctx_init(frames.as_ptr()),
                &format!("VA-API {layout:?} surfaces at {width}x{height}"),
            )?;
            Ok(Self(frames))
        }
    }

    /// A surface from the pool; it goes back when the frame is dropped.
    pub fn alloc(&self) -> Result<ff::frame::Video> {
        let mut frame = ff::frame::Video::empty();
        // SAFETY: an initialised frames context and a valid empty frame.
        let r = unsafe { ffi::av_hwframe_get_buffer(self.0.as_ptr(), frame.as_mut_ptr(), 0) };
        check(r, "no free VA-API surface")?;
        Ok(frame)
    }

    pub(crate) fn as_ptr(&self) -> *mut ffi::AVBufferRef {
        self.0.as_ptr()
    }
}

/// One memory plane of a [`Dmabuf`].
pub struct Plane {
    pub fd: OwnedFd,
    pub offset: u32,
    pub stride: u32,
}

/// A surface as other processes see it: what `zwp_linux_buffer_params_v1`
/// needs to make a `wl_buffer` of it.
pub struct Dmabuf {
    /// DRM fourcc.
    pub format: u32,
    pub modifier: u64,
    pub planes: Vec<Plane>,
}

/// Export a surface from [`Frames::alloc`]. The descriptors are ours (the
/// surface does not depend on them).
pub fn export(surface: &ff::frame::Video) -> Result<Dmabuf> {
    let mut mapped = ff::frame::Video::empty();
    // SAFETY: both frames are valid; a DRM_PRIME mapping of a VA-API frame
    // puts an AVDRMFrameDescriptor in data[0], which lives as long as
    // `mapped` and whose arrays hold `nb_*` valid entries.
    unsafe {
        (*mapped.as_mut_ptr()).format = ffi::AVPixelFormat::AV_PIX_FMT_DRM_PRIME as i32;
        let flags = ffi::AV_HWFRAME_MAP_READ as i32 | ffi::AV_HWFRAME_MAP_WRITE as i32;
        check(
            ffi::av_hwframe_map(mapped.as_mut_ptr(), surface.as_ptr(), flags),
            "exporting a VA-API surface as a dmabuf",
        )?;
        let desc = (*mapped.as_ptr()).data[0] as *const ffi::AVDRMFrameDescriptor;
        let desc = desc.as_ref().context("the export has no description")?;
        if desc.nb_layers != 1 {
            bail!("the surface has {} layers, expected one", desc.nb_layers);
        }
        let objects = &desc.objects[..desc.nb_objects.clamp(0, 4) as usize];
        let layer = &desc.layers[0];
        let modifier = objects.first().context("no memory object")?.format_modifier;
        let mut planes = Vec::new();
        for p in &layer.planes[..layer.nb_planes.clamp(0, 4) as usize] {
            let object = objects
                .get(p.object_index as usize)
                .context("a plane names no memory object")?;
            if object.format_modifier != modifier {
                bail!("the planes differ in their modifier");
            }
            planes.push(Plane {
                fd: BorrowedFd::borrow_raw(object.fd)
                    .try_clone_to_owned()
                    .context("duplicating a dmabuf descriptor")?,
                offset: u32::try_from(p.offset).context("plane offset")?,
                stride: u32::try_from(p.pitch).context("plane stride")?,
            });
        }
        Ok(Dmabuf {
            format: layer.format,
            modifier,
            planes,
        })
    }
}

/// One captured picture in a VA-API surface, lent by capture: dropping it
/// lets capture write the surface again.
pub struct GpuFrame {
    video: ff::frame::Video,
    _release: Box<dyn Send>,
}

impl GpuFrame {
    /// `surface` holds the picture; `release` is dropped with the frame.
    pub fn new(surface: &ff::frame::Video, release: impl Send + 'static) -> Result<Self> {
        let mut video = ff::frame::Video::empty();
        // SAFETY: both frames are valid; av_frame_ref shares the surface by
        // reference count.
        check(
            unsafe { ffi::av_frame_ref(video.as_mut_ptr(), surface.as_ptr()) },
            "av_frame_ref",
        )?;
        Ok(Self {
            video,
            _release: Box::new(release),
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.video.width(), self.video.height())
    }

    pub(crate) fn video(&self) -> &ff::frame::Video {
        &self.video
    }

    /// The pool the surface is from.
    pub(crate) fn frames(&self) -> Result<BufRef> {
        // SAFETY: a frame from `Frames::alloc` carries its frames context.
        unsafe { BufRef::borrowed((*self.video.as_ptr()).hw_frames_ctx) }
            .context("the frame has no frames context")
    }

    /// What a converter of this frame is built for. Frames of two pools
    /// with one kind (a capture restarted for the same output) go through
    /// the same converter.
    pub(crate) fn kind(&self) -> Result<SurfaceKind> {
        let frames = self.frames()?;
        // SAFETY: a frames reference points to an AVHWFramesContext.
        let ctx = unsafe { &*((*frames.as_ptr()).data as *const ffi::AVHWFramesContext) };
        Ok(SurfaceKind {
            device: ctx.device_ctx as usize,
            layout: ctx.sw_format,
            size: (ctx.width, ctx.height),
        })
    }
}

/// The device (by the address of its context), pixel layout and size of a
/// pool's surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SurfaceKind {
    device: usize,
    layout: ffi::AVPixelFormat,
    size: (i32, i32),
}

/// The render node of the DRM device `dev` (the `dev_t` of a render node or
/// of its card node, as a compositor announces it).
pub fn render_node(dev: u64) -> Option<PathBuf> {
    let nodes: Vec<PathBuf> = std::fs::read_dir("/dev/dri")
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .collect();
    let is_render = |p: &Path| {
        p.file_name()
            .is_some_and(|n| n.as_bytes().starts_with(b"renderD"))
    };
    let named = nodes
        .iter()
        .find(|p| std::fs::metadata(p).is_ok_and(|m| m.rdev() == dev))?;
    if is_render(named) {
        return Some(named.clone());
    }
    // A card node: its render node hangs off the same device in sysfs.
    let hardware = |p: &Path| {
        std::fs::canonicalize(
            Path::new("/sys/class/drm")
                .join(p.file_name()?)
                .join("device"),
        )
        .ok()
    };
    let card = hardware(named)?;
    nodes
        .into_iter()
        .find(|p| is_render(p) && hardware(p).as_ref() == Some(&card))
}

/// Set when GPU frames could not be encoded: capture goes back to memory
/// buffers for the rest of the process.
static GAVE_UP: AtomicBool = AtomicBool::new(false);

pub fn gave_up() -> bool {
    GAVE_UP.load(Ordering::Relaxed)
}

pub fn give_up(why: &str) {
    if !GAVE_UP.swap(true, Ordering::Relaxed) {
        warn!("no more capture into GPU buffers in this run: {why}");
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A frame of one colour (`bgr`) in a GPU surface, as capture delivers
    /// them; `None` on a machine without VA-API.
    pub(crate) fn picture(width: u32, height: u32, bgr: [u8; 3]) -> Option<GpuFrame> {
        let device = Device::open(None).ok()?;
        let frames = Frames::new(&device, Pixel::BGRZ, width, height, 0).ok()?;
        let mut surface = frames.alloc().ok()?;
        let mut memory = ff::frame::Video::new(Pixel::BGRZ, width, height);
        for px in memory.data_mut(0).chunks_exact_mut(4) {
            px.copy_from_slice(&[bgr[0], bgr[1], bgr[2], 255]);
        }
        // SAFETY: both frames are valid, and `surface` has its buffer.
        let r = unsafe { ffi::av_hwframe_transfer_data(surface.as_mut_ptr(), memory.as_ptr(), 0) };
        check(r, "filling a surface").ok()?;
        GpuFrame::new(&surface, ()).ok()
    }

    #[test]
    fn a_surface_exports_as_one_dmabuf_plane() {
        let Some(device) = Device::open(None).ok() else {
            eprintln!("no VA-API; skipped");
            return;
        };
        let frames = Frames::new(&device, Pixel::BGRZ, 640, 480, 0).unwrap();
        let exported = export(&frames.alloc().unwrap()).unwrap();
        assert_eq!(exported.format, 0x3432_5258, "XR24");
        assert_eq!(exported.planes.len(), 1);
        assert!(exported.planes[0].stride >= 640 * 4);
    }

    #[test]
    fn every_render_node_is_found_by_its_own_and_its_cards_number() {
        let Ok(dir) = std::fs::read_dir("/dev/dri") else {
            eprintln!("no /dev/dri; skipped");
            return;
        };
        for path in dir.filter_map(|e| Some(e.ok()?.path())) {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            let found = render_node(meta.rdev());
            if name.starts_with("renderD") {
                assert_eq!(found.as_deref(), Some(path.as_path()));
            } else if let Some(found) = found {
                // A card with a render node: both are one device.
                let device = |n: &Path| {
                    std::fs::canonicalize(Path::new("/sys/class/drm").join(n).join("device"))
                };
                assert_eq!(
                    device(Path::new(found.file_name().unwrap())).unwrap(),
                    device(Path::new(&name)).unwrap()
                );
            }
        }
        assert_eq!(render_node(u64::MAX), None);
    }
}
