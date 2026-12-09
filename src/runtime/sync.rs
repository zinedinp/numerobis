//! Cross-API synchronisation: kernel `sync_file`s and DRM timeline syncobjs,
//! the two objects Vulkan semaphores import and export on Linux.
//!
//! | numerobis | Vulkan |
//! |---|---|
//! | [`SyncFile`] | `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT` (binary semaphore / fence payload) |
//! | [`Timeline`] | timeline `VkSemaphore` imported/exported as `OPAQUE_FD` on drivers whose semaphores are DRM syncobjs (Mesa: RADV, ANV, NVK, Turnip, V3DV; NVIDIA ≥ 555 for explicit sync) |
//!
//! Direction device → Vulkan: [`Pending::signal_timeline`](crate::Pending::signal_timeline)
//! signals a point once the work is done. Backends whose kernel driver has
//! dma-fences return a real `sync_file` from [`Pending::sync_file`](crate::Pending::sync_file);
//! for the others (tt-kmd, NVIDIA RM, mock) a helper thread waits for the
//! device fence and signals the syncobj point from the host. Vulkan timeline
//! semaphores allow waiting before the signal is submitted, so this works
//! without a kernel fence.
//!
//! Direction Vulkan → device: [`Stream::wait_sync_file`](crate::Stream::wait_sync_file) and
//! [`Stream::wait_timeline`](crate::Stream::wait_timeline) make the next
//! submission of the stream wait for the point.

use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::runtime::backend::{Backend, Fence};
use crate::runtime::error::{Error, Result, invalid};
use crate::runtime::os::{Fd, drm, errno};

/// A kernel `sync_file` (one dma-fence). Signalled once the fence is.
#[derive(Debug)]
pub struct SyncFile(OwnedFd);

impl SyncFile {
    /// Takes ownership of a `sync_file` descriptor (e.g. from `vkGetSemaphoreFdKHR` with `SYNC_FD`).
    #[must_use]
    pub fn from_fd(fd: OwnedFd) -> SyncFile {
        SyncFile(fd)
    }
    #[must_use]
    pub fn into_fd(self) -> OwnedFd {
        self.0
    }

    /// Non-blocking check.
    ///
    /// # Errors
    ///
    /// [`Error::Os`] when the descriptor cannot be polled.
    pub fn is_signaled(&self) -> Result<bool> {
        poll_in(self.0.as_raw_fd(), Duration::ZERO)
    }

    /// Blocks until signalled.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`] when it has not signalled in time,
    /// [`Error::Os`] when the descriptor cannot be polled.
    pub fn wait(&self, timeout: Duration) -> Result<()> {
        if poll_in(self.0.as_raw_fd(), timeout)? {
            Ok(())
        } else {
            Err(Error::Timeout(timeout))
        }
    }
}

impl AsFd for SyncFile {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

fn poll_in(fd: RawFd, timeout: Duration) -> Result<bool> {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        // Rounded up, so a short wait never becomes a busy poll(0).
        let ceil = left.as_millis() + u128::from(!left.subsec_nanos().is_multiple_of(1_000_000));
        let ms = i32::try_from(ceil).unwrap_or(i32::MAX);
        let mut p = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd.
        let r = unsafe { libc::poll(&raw mut p, 1, ms) };
        if r > 0 {
            return Ok(
                p.revents & libc::POLLIN != 0 || p.revents & (libc::POLLERR | libc::POLLHUP) == 0
            );
        }
        if r == 0 {
            return Ok(false);
        }
        if errno() != libc::EINTR {
            return Err(Error::Os(errno()));
        }
    }
}

/// The DRM node that holds syncobjs: `NUMEROBIS_SYNCOBJ_NODE`, else the first
/// render node with timeline support. Syncobjs are DRM-core objects; the
/// GPU behind the node does no work for them.
fn drm_node() -> Result<Arc<Fd>> {
    static NODE: OnceLock<std::result::Result<Arc<Fd>, Error>> = OnceLock::new();
    NODE.get_or_init(|| {
        let mut paths: Vec<String> = std::env::var("NUMEROBIS_SYNCOBJ_NODE")
            .into_iter()
            .collect();
        paths.extend((128..192).map(|i| format!("/dev/dri/renderD{i}")));
        for p in paths {
            let Ok(fd) = Fd::open(&p) else { continue };
            if drm::get_cap(&fd, drm::CAP_SYNCOBJ_TIMELINE).unwrap_or(0) != 0 {
                return Ok(Arc::new(fd));
            }
        }
        Err(Error::Unsupported(
            "no DRM render node with timeline syncobjs (set NUMEROBIS_SYNCOBJ_NODE)".into(),
        ))
    })
    .clone()
}

/// A DRM timeline syncobj: a 64-bit counter that only grows, the kernel
/// object behind Vulkan timeline semaphores. Cheap to clone.
#[derive(Clone)]
pub struct Timeline {
    inner: Arc<TimelineInner>,
}

pub(crate) struct TimelineInner {
    node: Arc<Fd>,
    handle: u32,
}

impl Drop for TimelineInner {
    fn drop(&mut self) {
        let _ = drm::syncobj_destroy(&*self.node, self.handle);
    }
}

impl core::fmt::Debug for Timeline {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Timeline(handle {}, value {:?})",
            self.inner.handle,
            self.value().ok()
        )
    }
}

impl Timeline {
    /// A new timeline at 0.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without a DRM render node that has
    /// timeline syncobjs, [`Error::Os`] when the kernel refuses the syncobj.
    pub fn new() -> Result<Timeline> {
        Timeline::new_on(drm_node()?)
    }

    /// A new timeline at 0 on the DRM device `node`: syncobj handles belong
    /// to one file descriptor, so a driver that signals or waits on them in
    /// its own submit ioctl (xe, amdgpu) needs them on its fd.
    pub(crate) fn new_on(node: Arc<Fd>) -> Result<Timeline> {
        let handle = drm::syncobj_create(&*node)?;
        Ok(Timeline {
            inner: Arc::new(TimelineInner { node, handle }),
        })
    }

    /// The syncobj handle on the timeline's DRM fd, for a driver's submit
    /// ioctl that waits on or signals points itself (`drm_xe_sync`).
    #[cfg_attr(
        not(all(feature = "intel", target_os = "linux")),
        allow(dead_code, reason = "only the xe transport passes handles so far")
    )]
    pub(crate) fn handle(&self) -> u32 {
        self.inner.handle
    }

    /// Imports a syncobj fd (from `vkGetSemaphoreFdKHR` with `OPAQUE_FD` on a
    /// syncobj-based driver, or [`export_fd`](Self::export_fd) of another process).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without a DRM render node that has
    /// timeline syncobjs, [`Error::Os`] when `fd` is not a syncobj.
    pub fn import_fd(fd: BorrowedFd<'_>) -> Result<Timeline> {
        let node = drm_node()?;
        let handle = drm::syncobj_from_fd(&*node, &fd, 0, 0)?;
        Ok(Timeline {
            inner: Arc::new(TimelineInner { node, handle }),
        })
    }

    /// A syncobj fd for `vkImportSemaphoreFdKHR` (`OPAQUE_FD`, timeline semaphore).
    ///
    /// # Errors
    ///
    /// [`Error::Os`] when the kernel refuses the export.
    pub fn export_fd(&self) -> Result<OwnedFd> {
        drm::syncobj_to_fd(&*self.inner.node, self.inner.handle, 0)
    }

    /// Signals `value` from the host (must be above the current value).
    ///
    /// # Errors
    ///
    /// [`Error::Os`] when the kernel refuses the signal.
    pub fn signal(&self, value: u64) -> Result<()> {
        drm::syncobj_signal(&*self.inner.node, self.inner.handle, value)
    }

    /// Highest signalled value.
    ///
    /// # Errors
    ///
    /// [`Error::Os`] when the query fails.
    pub fn value(&self) -> Result<u64> {
        drm::syncobj_query(&*self.inner.node, self.inner.handle)
    }

    /// Blocks until `value` is signalled (also when its signal is submitted later).
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`] when `value` is not signalled in time,
    /// [`Error::Os`] for other kernel errors.
    pub fn wait(&self, value: u64, timeout: Duration) -> Result<()> {
        drm::syncobj_wait(&*self.inner.node, &[self.inner.handle], &[value], timeout)
    }

    /// The fence of point `value` as a `sync_file` (for `SYNC_FD` consumers).
    /// The point must already have a fence: signalled, or submitted by a
    /// driver; otherwise the kernel reports `ENOENT`/`EINVAL`.
    ///
    /// # Errors
    ///
    /// [`Error::Os`] when point `value` has no fence yet (`ENOENT`/`EINVAL`) or
    /// the export fails.
    pub fn sync_file(&self, value: u64) -> Result<SyncFile> {
        let node = &*self.inner.node;
        let tmp = Binary::new(node)?;
        drm::syncobj_transfer(node, (self.inner.handle, value), (tmp.0, 0))?;
        Ok(SyncFile(drm::syncobj_to_fd(
            node,
            tmp.0,
            drm::EXPORT_SYNC_FILE,
        )?))
    }

    /// Makes point `value` signal when `sf` does (Vulkan `SYNC_FD` → timeline).
    ///
    /// # Errors
    ///
    /// [`Error::Os`] when the kernel refuses the import.
    pub fn import_sync_file(&self, value: u64, sf: &SyncFile) -> Result<()> {
        let node = &*self.inner.node;
        let tmp = Binary::new(node)?;
        drm::syncobj_from_fd(node, &sf.0, tmp.0, drm::IMPORT_SYNC_FILE)?;
        drm::syncobj_transfer(node, (tmp.0, 0), (self.inner.handle, value))
    }
}

/// A temporary binary syncobj.
struct Binary<'a>(u32, &'a Fd);

impl<'a> Binary<'a> {
    fn new(node: &'a Fd) -> Result<Binary<'a>> {
        Ok(Binary(drm::syncobj_create(node)?, node))
    }
}

impl Drop for Binary<'_> {
    fn drop(&mut self) {
        let _ = drm::syncobj_destroy(self.1, self.0);
    }
}

// ---- fence bridge: device fence -> timeline point, on one helper thread ----

struct Job {
    backend: Arc<dyn Backend>,
    fence: Fence,
    timeline: Timeline,
    value: u64,
}

fn bridge() -> &'static Mutex<Sender<Job>> {
    static TX: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("numerobis-fence-bridge".into())
            .spawn(move || {
                for j in rx {
                    // Keep waiting through timeouts; give up (and signal, so no
                    // consumer deadlocks) only if the device is lost.
                    while let Err(Error::Timeout(_)) =
                        j.backend.wait(j.fence, Duration::from_secs(1))
                    {}
                    let _ = j.timeline.signal(j.value);
                }
            })
            .expect("spawn fence bridge");
        Mutex::new(tx)
    })
}

/// Signals `tl` at `value` once `fence` of `backend` has completed.
pub(crate) fn signal_after(
    backend: Arc<dyn Backend>,
    fence: Option<Fence>,
    tl: &Timeline,
    value: u64,
) -> Result<()> {
    if tl.value()? >= value {
        return Err(invalid(format!(
            "timeline is already at {} >= {value}",
            tl.value()?
        )));
    }
    match fence {
        None => tl.signal(value),
        Some(fence) if backend.wait(fence, Duration::ZERO).is_ok() => tl.signal(value),
        Some(fence) => bridge()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .send(Job {
                backend,
                fence,
                timeline: tl.clone(),
                value,
            })
            .map_err(|_| Error::Unsupported("fence bridge thread is gone".into())),
    }
}

/// Host-side dependency of a stream (resolved before its next submission).
pub(crate) enum Dep {
    SyncFile(SyncFile),
    Timeline(Timeline, u64),
}

impl Dep {
    pub(crate) fn wait(&self, timeout: Duration) -> Result<()> {
        match self {
            Dep::SyncFile(s) => s.wait(timeout),
            Dep::Timeline(t, v) => t.wait(*v, timeout),
        }
    }
}
