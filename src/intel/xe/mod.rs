//! The Linux `xe` DRM driver as a [`Transport`](super::transport::Transport)
//! for the OS-neutral Intel driver.
//!
//! | Module | Contents |
//! |---|---|
//! | `sys` | the uAPI structs and ioctl numbers, checked against `drm/xe_drm.h` |
//! | `query` | `DEVICE_QUERY`'s two-call protocol and the reply parsers |
//! | `device` | finding and opening an xe render node, what the queries say |
//! | `session` | `XeTransport`: VM, buffer objects, exec queues, timelines |
//!
//! Written from the kernel's uAPI documentation,
//! <https://docs.kernel.org/gpu/driver-uapi.html#drm-xe-uapi>.

pub(crate) mod device;
pub(crate) mod query;
pub(crate) mod session;
pub(crate) mod sys;

use std::time::Duration;

use crate::runtime::error::Error;

/// What an ioctl was doing, for [`map_err`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    /// `DEVICE_QUERY`, `EXEC_QUEUE_GET_PROPERTY`: optional, may be unknown.
    Query,
    /// `GEM_CREATE` of this many bytes.
    Alloc(u64),
    /// `VM_BIND`, `EXEC` and the waits for them: work on the device.
    Device,
    /// A wait with this timeout.
    Wait(Duration),
    /// Anything else (VM and queue setup, mmap offsets).
    Setup,
}

/// The crate's error for an xe ioctl's: `ENOMEM` is
/// [`Error::OutOfMemory`], `ETIME` [`Error::Timeout`]; `ENODEV`, `EIO` and
/// `ECANCELED` (a banned or killed exec queue, a wedged device) on device
/// work [`Error::DeviceLost`]; `EINVAL` of a query this kernel does not
/// know [`Error::Unsupported`] (`ENOTTY` already is). Others stay
/// [`Error::Os`].
pub(crate) fn map_err(e: Error, op: Op) -> Error {
    let Error::Os(errno) = e else { return e };
    match (errno, op) {
        (libc::ENOMEM, Op::Alloc(bytes)) => Error::OutOfMemory {
            requested: usize::try_from(bytes).unwrap_or(usize::MAX),
        },
        (libc::ENOMEM, _) => Error::OutOfMemory { requested: 0 },
        (libc::ETIME, Op::Wait(d)) => Error::Timeout(d),
        (libc::ETIME, _) => Error::Timeout(Duration::ZERO),
        (libc::ENODEV | libc::EIO | libc::ECANCELED, Op::Device | Op::Wait(_)) => Error::DeviceLost,
        (libc::EINVAL, Op::Query) => {
            Error::Unsupported("an xe query or property this kernel does not know (EINVAL)".into())
        }
        _ => Error::Os(errno),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_map_by_what_the_ioctl_did() {
        let os = Error::Os;
        assert_eq!(
            map_err(os(libc::ENOMEM), Op::Alloc(1 << 20)),
            Error::OutOfMemory { requested: 1 << 20 }
        );
        let d = Duration::from_millis(7);
        assert_eq!(map_err(os(libc::ETIME), Op::Wait(d)), Error::Timeout(d));
        for e in [libc::ENODEV, libc::EIO, libc::ECANCELED] {
            assert_eq!(map_err(os(e), Op::Device), Error::DeviceLost);
            // Not lost when only setup failed.
            assert_eq!(map_err(os(e), Op::Setup), os(e));
        }
        assert!(matches!(
            map_err(os(libc::EINVAL), Op::Query),
            Error::Unsupported(_)
        ));
        assert_eq!(map_err(os(libc::EINVAL), Op::Device), os(libc::EINVAL));
        assert_eq!(map_err(os(libc::EBUSY), Op::Device), os(libc::EBUSY));
        let unknown = Error::Unsupported("ioctl".into());
        assert_eq!(map_err(unknown.clone(), Op::Setup), unknown);
    }
}
