//! DRM core UAPI shared by every DRM driver (`include/uapi/drm/drm.h`):
//! render-node discovery, capabilities, `GEM_CLOSE`, PRIME and syncobjs.
//! The drivers' own ioctls (xe, amdgpu, v3d, accel) sit on top of these.
//!
//! Syncobj handles belong to the file descriptor that created or imported
//! them: a driver that waits on or signals syncobjs in its submit ioctl
//! needs them on its own fd ([`Timeline::new_on`](crate::sync::Timeline)).

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::time::Duration;

use super::linux::{Fd, ioctl, iowr};
use crate::runtime::error::{Error, Result};

const DRM: u8 = b'd';

#[repr(C)]
#[derive(Default)]
struct GetCap {
    capability: u64,
    value: u64,
}

/// `struct drm_version`: the strings are filled up to the given lengths.
#[repr(C)]
#[allow(clippy::struct_field_names, reason = "the UAPI's field names")]
struct Version {
    version_major: i32,
    version_minor: i32,
    version_patchlevel: i32,
    name_len: usize,
    name: *mut u8,
    date_len: usize,
    date: *mut u8,
    desc_len: usize,
    desc: *mut u8,
}

#[repr(C)]
#[derive(Default)]
struct GemClose {
    handle: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default)]
struct PrimeHandle {
    handle: u32,
    flags: u32,
    fd: i32,
}

#[repr(C)]
#[derive(Default)]
struct SyncobjCreate {
    handle: u32,
    flags: u32,
}
#[repr(C)]
#[derive(Default)]
struct SyncobjDestroy {
    handle: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Default)]
struct SyncobjHandle {
    handle: u32,
    flags: u32,
    fd: i32,
    pad: u32,
    point: u64,
}
#[repr(C)]
#[derive(Default)]
struct SyncobjTransfer {
    src_handle: u32,
    dst_handle: u32,
    src_point: u64,
    dst_point: u64,
    flags: u32,
    pad: u32,
}
#[repr(C)]
#[derive(Default)]
struct SyncobjTimelineWait {
    handles: u64,
    points: u64,
    timeout_nsec: i64,
    count_handles: u32,
    flags: u32,
    first_signaled: u32,
    pad: u32,
    deadline_nsec: u64,
}
#[repr(C)]
#[derive(Default)]
struct SyncobjTimelineArray {
    handles: u64,
    points: u64,
    count_handles: u32,
    flags: u32,
}

const _: () = {
    assert!(size_of::<GetCap>() == 16);
    assert!(size_of::<GemClose>() == 8);
    assert!(size_of::<PrimeHandle>() == 12);
    assert!(size_of::<SyncobjCreate>() == 8);
    assert!(size_of::<SyncobjDestroy>() == 8);
    assert!(size_of::<SyncobjHandle>() == 24);
    assert!(size_of::<SyncobjTransfer>() == 32);
    assert!(size_of::<SyncobjTimelineWait>() == 48);
    assert!(size_of::<SyncobjTimelineArray>() == 24);
};

const IOCTL_VERSION: u64 = iowr::<Version>(DRM, 0x00);
const IOCTL_GET_CAP: u64 = iowr::<GetCap>(DRM, 0x0C);
const IOCTL_GEM_CLOSE: u64 = super::linux::iow::<GemClose>(DRM, 0x09);
const IOCTL_PRIME_HANDLE_TO_FD: u64 = iowr::<PrimeHandle>(DRM, 0x2D);
const IOCTL_PRIME_FD_TO_HANDLE: u64 = iowr::<PrimeHandle>(DRM, 0x2E);
const IOCTL_SYNCOBJ_CREATE: u64 = iowr::<SyncobjCreate>(DRM, 0xBF);
const IOCTL_SYNCOBJ_DESTROY: u64 = iowr::<SyncobjDestroy>(DRM, 0xC0);
const IOCTL_SYNCOBJ_HANDLE_TO_FD: u64 = iowr::<SyncobjHandle>(DRM, 0xC1);
const IOCTL_SYNCOBJ_FD_TO_HANDLE: u64 = iowr::<SyncobjHandle>(DRM, 0xC2);
const IOCTL_SYNCOBJ_TIMELINE_WAIT: u64 = iowr::<SyncobjTimelineWait>(DRM, 0xCA);
const IOCTL_SYNCOBJ_QUERY: u64 = iowr::<SyncobjTimelineArray>(DRM, 0xCB);
const IOCTL_SYNCOBJ_TRANSFER: u64 = iowr::<SyncobjTransfer>(DRM, 0xCC);
const IOCTL_SYNCOBJ_TIMELINE_SIGNAL: u64 = iowr::<SyncobjTimelineArray>(DRM, 0xCD);

/// `DRM_CAP_SYNCOBJ_TIMELINE`.
pub(crate) const CAP_SYNCOBJ_TIMELINE: u64 = 0x14;
/// `DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE`.
pub(crate) const EXPORT_SYNC_FILE: u32 = 1;
/// `DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE`.
pub(crate) const IMPORT_SYNC_FILE: u32 = 1;
/// `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL`.
pub(crate) const WAIT_ALL: u32 = 1;
/// `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT`.
pub(crate) const WAIT_FOR_SUBMIT: u32 = 2;

/// One `/dev/dri/renderD*` node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RenderNode {
    pub(crate) path: String,
    /// The node's minor (128 and up).
    pub(crate) minor: u32,
    /// Kernel driver name from `DRM_IOCTL_VERSION` (`xe`, `i915`, `amdgpu`,
    /// `nvidia-drm`, `v3d`, ...).
    pub(crate) driver: String,
    /// PCI vendor/device ids from sysfs; `None` for platform devices (`SoCs`).
    pub(crate) pci: Option<(u16, u16)>,
}

/// Every render node this process can open, in minor order.
pub(crate) fn render_nodes() -> Vec<RenderNode> {
    (128..192)
        .filter_map(|minor| {
            let path = format!("/dev/dri/renderD{minor}");
            let fd = Fd::open(&path).ok()?;
            let driver = driver_name(&fd).ok()?;
            let id = |f: &str| {
                let s =
                    std::fs::read_to_string(format!("/sys/class/drm/renderD{minor}/device/{f}"))
                        .ok()?;
                u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
            };
            let pci = id("vendor").zip(id("device"));
            Some(RenderNode {
                path,
                minor,
                driver,
                pci,
            })
        })
        .collect()
}

/// The kernel driver's name (`DRM_IOCTL_VERSION`).
pub(crate) fn driver_name(fd: &impl AsRawFd) -> Result<String> {
    let mut name = [0u8; 64];
    let mut v = Version {
        version_major: 0,
        version_minor: 0,
        version_patchlevel: 0,
        name_len: name.len(),
        name: name.as_mut_ptr(),
        date_len: 0,
        date: core::ptr::null_mut(),
        desc_len: 0,
        desc: core::ptr::null_mut(),
    };
    // SAFETY: Version matches DRM_IOCTL_VERSION; the kernel writes at most
    // `name_len` bytes into `name` and none into the null buffers.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_VERSION, &raw mut v) }?;
    let n = v.name_len.min(name.len());
    Ok(String::from_utf8_lossy(&name[..n]).into_owned())
}

/// `DRM_IOCTL_GET_CAP`.
pub(crate) fn get_cap(fd: &impl AsRawFd, capability: u64) -> Result<u64> {
    let mut c = GetCap {
        capability,
        value: 0,
    };
    // SAFETY: GetCap matches DRM_IOCTL_GET_CAP.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_GET_CAP, &raw mut c) }?;
    Ok(c.value)
}

/// Closes a GEM handle (`DRM_IOCTL_GEM_CLOSE`).
pub(crate) fn gem_close(fd: &impl AsRawFd, handle: u32) -> Result<()> {
    let mut c = GemClose { handle, pad: 0 };
    // SAFETY: GemClose matches DRM_IOCTL_GEM_CLOSE.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_GEM_CLOSE, &raw mut c) }.map(drop)
}

/// GEM handle -> dma-buf (read-write, close-on-exec).
pub(crate) fn prime_handle_to_fd(fd: &impl AsRawFd, handle: u32) -> Result<OwnedFd> {
    let mut p = PrimeHandle {
        handle,
        flags: (libc::O_CLOEXEC | libc::O_RDWR).cast_unsigned(),
        fd: -1,
    };
    // SAFETY: PrimeHandle matches DRM_IOCTL_PRIME_HANDLE_TO_FD.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_PRIME_HANDLE_TO_FD, &raw mut p) }?;
    // SAFETY: the kernel returned a new descriptor we own.
    Ok(unsafe { OwnedFd::from_raw_fd(p.fd) })
}

/// dma-buf -> GEM handle.
pub(crate) fn prime_fd_to_handle(fd: &impl AsRawFd, dmabuf: &impl AsRawFd) -> Result<u32> {
    let mut p = PrimeHandle {
        fd: dmabuf.as_raw_fd(),
        ..Default::default()
    };
    // SAFETY: PrimeHandle matches DRM_IOCTL_PRIME_FD_TO_HANDLE.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_PRIME_FD_TO_HANDLE, &raw mut p) }?;
    Ok(p.handle)
}

/// A new syncobj (`flags` 0: unsignalled; timelines start at 0).
pub(crate) fn syncobj_create(fd: &impl AsRawFd) -> Result<u32> {
    let mut c = SyncobjCreate::default();
    // SAFETY: matches DRM_IOCTL_SYNCOBJ_CREATE.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_CREATE, &raw mut c) }?;
    Ok(c.handle)
}

pub(crate) fn syncobj_destroy(fd: &impl AsRawFd, handle: u32) -> Result<()> {
    let mut d = SyncobjDestroy { handle, pad: 0 };
    // SAFETY: matches DRM_IOCTL_SYNCOBJ_DESTROY.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_DESTROY, &raw mut d) }.map(drop)
}

/// Syncobj -> fd: an opaque syncobj fd, or with [`EXPORT_SYNC_FILE`] the
/// fence of a binary syncobj as a `sync_file`.
pub(crate) fn syncobj_to_fd(fd: &impl AsRawFd, handle: u32, flags: u32) -> Result<OwnedFd> {
    let mut h = SyncobjHandle {
        handle,
        flags,
        fd: -1,
        ..Default::default()
    };
    // SAFETY: matches DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_HANDLE_TO_FD, &raw mut h) }?;
    // SAFETY: the kernel returned a new descriptor we own.
    Ok(unsafe { OwnedFd::from_raw_fd(h.fd) })
}

/// fd -> syncobj: an opaque syncobj fd as a new handle (`flags` 0, `handle`
/// ignored), or with [`IMPORT_SYNC_FILE`] a `sync_file` installed into the
/// existing binary syncobj `handle`.
pub(crate) fn syncobj_from_fd(
    fd: &impl AsRawFd,
    src: &impl AsRawFd,
    handle: u32,
    flags: u32,
) -> Result<u32> {
    let mut h = SyncobjHandle {
        handle,
        flags,
        fd: src.as_raw_fd(),
        ..Default::default()
    };
    // SAFETY: matches DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_FD_TO_HANDLE, &raw mut h) }?;
    Ok(h.handle)
}

/// Moves the fence of `src` point `src_point` to `dst` point `dst_point`
/// (point 0: a binary syncobj).
pub(crate) fn syncobj_transfer(
    fd: &impl AsRawFd,
    (src, src_point): (u32, u64),
    (dst, dst_point): (u32, u64),
) -> Result<()> {
    let mut t = SyncobjTransfer {
        src_handle: src,
        dst_handle: dst,
        src_point,
        dst_point,
        ..Default::default()
    };
    // SAFETY: matches DRM_IOCTL_SYNCOBJ_TRANSFER.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_TRANSFER, &raw mut t) }.map(drop)
}

/// Signals timeline point `value` from the host.
pub(crate) fn syncobj_signal(fd: &impl AsRawFd, handle: u32, value: u64) -> Result<()> {
    let (h, mut p) = (handle, value);
    let mut a = SyncobjTimelineArray {
        handles: &raw const h as u64,
        points: &raw mut p as u64,
        count_handles: 1,
        flags: 0,
    };
    // SAFETY: arrays of one, alive for the call.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &raw mut a) }.map(drop)
}

/// Highest signalled point of a timeline.
pub(crate) fn syncobj_query(fd: &impl AsRawFd, handle: u32) -> Result<u64> {
    let (h, mut p) = (handle, 0u64);
    let mut a = SyncobjTimelineArray {
        handles: &raw const h as u64,
        points: &raw mut p as u64,
        count_handles: 1,
        flags: 0,
    };
    // SAFETY: arrays of one, alive for the call.
    unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_QUERY, &raw mut a) }?;
    Ok(p)
}

/// Blocks until every `(handle, point)` is signalled ([`WAIT_ALL`] |
/// [`WAIT_FOR_SUBMIT`]: also points whose signal is submitted later).
/// `ETIME` is [`Error::Timeout`].
pub(crate) fn syncobj_wait(
    fd: &impl AsRawFd,
    handles: &[u32],
    points: &[u64],
    timeout: Duration,
) -> Result<()> {
    assert_eq!(handles.len(), points.len());
    let mut w = SyncobjTimelineWait {
        handles: handles.as_ptr() as u64,
        points: points.as_ptr() as u64,
        timeout_nsec: monotonic_ns_after(timeout),
        count_handles: u32::try_from(handles.len()).unwrap_or(u32::MAX),
        flags: WAIT_ALL | WAIT_FOR_SUBMIT,
        ..Default::default()
    };
    // SAFETY: the arrays are alive for the call and `count_handles` long.
    match unsafe { ioctl(fd.as_raw_fd(), IOCTL_SYNCOBJ_TIMELINE_WAIT, &raw mut w) } {
        Err(Error::Os(libc::ETIME)) => Err(Error::Timeout(timeout)),
        r => r.map(drop),
    }
}

/// `CLOCK_MONOTONIC` now + `d` in ns, saturating (the syncobj wait takes an
/// absolute deadline).
fn monotonic_ns_after(d: Duration) -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts) };
    let now = i128::from(ts.tv_sec) * 1_000_000_000 + i128::from(ts.tv_nsec);
    let after = now.saturating_add(i128::try_from(d.as_nanos()).unwrap_or(i128::MAX));
    i64::try_from(after).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::os::abi::abi_check;

    #[test]
    fn structs_match_drm_h() {
        abi_check!(["drm/drm.h"];
            "struct drm_version" => Version {
                version_major, version_minor, version_patchlevel,
                name_len, name, date_len, date, desc_len, desc
            },
            "struct drm_get_cap" => GetCap { capability, value },
            "struct drm_gem_close" => GemClose { handle, pad },
            "struct drm_prime_handle" => PrimeHandle { handle, flags, fd },
            "struct drm_syncobj_create" => SyncobjCreate { handle, flags },
            "struct drm_syncobj_destroy" => SyncobjDestroy { handle, pad },
            "struct drm_syncobj_handle" => SyncobjHandle { handle, flags, fd, pad, point },
            "struct drm_syncobj_transfer" => SyncobjTransfer {
                src_handle, dst_handle, src_point, dst_point, flags, pad
            },
            "struct drm_syncobj_timeline_wait" => SyncobjTimelineWait {
                handles, points, timeout_nsec, count_handles, flags,
                first_signaled, pad, deadline_nsec
            },
            "struct drm_syncobj_timeline_array" => SyncobjTimelineArray {
                handles, points, count_handles, flags
            },
        );
        // The request numbers the kernel derives from the same layouts.
        let want = [
            ("DRM_IOCTL_VERSION", IOCTL_VERSION),
            ("DRM_IOCTL_GET_CAP", IOCTL_GET_CAP),
            ("DRM_IOCTL_GEM_CLOSE", IOCTL_GEM_CLOSE),
            ("DRM_IOCTL_PRIME_HANDLE_TO_FD", IOCTL_PRIME_HANDLE_TO_FD),
            ("DRM_IOCTL_PRIME_FD_TO_HANDLE", IOCTL_PRIME_FD_TO_HANDLE),
            ("DRM_IOCTL_SYNCOBJ_CREATE", IOCTL_SYNCOBJ_CREATE),
            ("DRM_IOCTL_SYNCOBJ_DESTROY", IOCTL_SYNCOBJ_DESTROY),
            ("DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD", IOCTL_SYNCOBJ_HANDLE_TO_FD),
            ("DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE", IOCTL_SYNCOBJ_FD_TO_HANDLE),
            (
                "DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT",
                IOCTL_SYNCOBJ_TIMELINE_WAIT,
            ),
            ("DRM_IOCTL_SYNCOBJ_QUERY", IOCTL_SYNCOBJ_QUERY),
            ("DRM_IOCTL_SYNCOBJ_TRANSFER", IOCTL_SYNCOBJ_TRANSFER),
            (
                "DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL",
                IOCTL_SYNCOBJ_TIMELINE_SIGNAL,
            ),
        ];
        crate::runtime::os::abi::check_constants(&["drm/drm.h"], &want);
    }

    /// Runs where a render node exists (skips otherwise): the driver names
    /// and ids come back, and a timeline syncobj signals and waits on it.
    #[test]
    fn render_nodes_and_syncobjs() {
        let nodes = render_nodes();
        let Some(node) = nodes.first() else {
            eprintln!("skipped: no render node");
            return;
        };
        assert!(nodes.iter().all(|n| !n.driver.is_empty() && n.minor >= 128));
        let fd = Fd::open(&node.path).unwrap();
        if get_cap(&fd, CAP_SYNCOBJ_TIMELINE).unwrap_or(0) == 0 {
            eprintln!("skipped: {} has no timeline syncobjs", node.driver);
            return;
        }
        let h = syncobj_create(&fd).unwrap();
        assert_eq!(syncobj_query(&fd, h).unwrap(), 0);
        assert!(matches!(
            syncobj_wait(&fd, &[h], &[1], Duration::from_millis(5)),
            Err(Error::Timeout(_))
        ));
        syncobj_signal(&fd, h, 3).unwrap();
        syncobj_wait(&fd, &[h], &[2], Duration::from_secs(1)).unwrap();
        assert_eq!(syncobj_query(&fd, h).unwrap(), 3);
        // Through an opaque fd and back: the same object.
        let opaque = syncobj_to_fd(&fd, h, 0).unwrap();
        let h2 = syncobj_from_fd(&fd, &opaque, 0, 0).unwrap();
        assert_eq!(syncobj_query(&fd, h2).unwrap(), 3);
        // Point 3 as a sync_file through a binary syncobj.
        let bin = syncobj_create(&fd).unwrap();
        syncobj_transfer(&fd, (h, 3), (bin, 0)).unwrap();
        drop(syncobj_to_fd(&fd, bin, EXPORT_SYNC_FILE).unwrap());
        for h in [h, h2, bin] {
            syncobj_destroy(&fd, h).unwrap();
        }
        assert!(gem_close(&fd, 0).is_err(), "handle 0 is never a GEM object");
    }
}
