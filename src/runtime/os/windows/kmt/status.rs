//! `NTSTATUS` → [`Error`]: what the thunks return, mapped once.

use std::time::Duration;

use crate::runtime::error::{Error, Result};

pub(crate) const SUCCESS: i32 = 0;
/// A wait ended at its timeout (a success code).
pub(crate) const TIMEOUT: i32 = 0x0000_0102;
/// Accepted, finishing later (`MakeResident`: wait for the paging fence).
pub(crate) const PENDING: i32 = 0x0000_0103;
pub(crate) const NO_MEMORY: i32 = 0xC000_0017_u32.cast_signed();
pub(crate) const BUFFER_TOO_SMALL: i32 = 0xC000_0023_u32.cast_signed();
pub(crate) const INVALID_PARAMETER: i32 = 0xC000_000D_u32.cast_signed();
pub(crate) const NOT_SUPPORTED: i32 = 0xC000_00BB_u32.cast_signed();
pub(crate) const DEVICE_REMOVED: i32 = 0xC000_02B6_u32.cast_signed();
pub(crate) const GRAPHICS_NO_VIDEO_MEMORY: i32 = 0xC01E_0100_u32.cast_signed();

/// The [`Error`] for a failed thunk. `OutOfMemory` carries no size and
/// `Timeout` no duration here; [`check_alloc`] and [`check_wait`] know them.
pub(crate) fn error(s: i32) -> Error {
    match s {
        NO_MEMORY | GRAPHICS_NO_VIDEO_MEMORY => Error::OutOfMemory { requested: 0 },
        DEVICE_REMOVED => Error::DeviceLost,
        TIMEOUT => Error::Timeout(Duration::ZERO),
        s => Error::NtStatus(s),
    }
}

/// `Ok` for `STATUS_SUCCESS` only; any other status (also the success
/// codes [`TIMEOUT`] and [`PENDING`]) is an [`error`].
pub(crate) fn check(s: i32) -> Result<()> {
    if s == SUCCESS { Ok(()) } else { Err(error(s)) }
}

/// [`check`], with [`PENDING`] as `Ok(true)`: accepted, finishing later.
pub(crate) fn check_pending(s: i32) -> Result<bool> {
    if s == PENDING {
        Ok(true)
    } else {
        check(s).map(|()| false)
    }
}

/// [`check`] for an allocation of `bytes`.
pub(crate) fn check_alloc(s: i32, bytes: usize) -> Result<()> {
    check(s).map_err(|e| match e {
        Error::OutOfMemory { .. } => Error::OutOfMemory { requested: bytes },
        e => e,
    })
}

/// [`check`] for a wait of `timeout`.
pub(crate) fn check_wait(s: i32, timeout: Duration) -> Result<()> {
    check(s).map_err(|e| match e {
        Error::Timeout(_) => Error::Timeout(timeout),
        e => e,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::os::abi::check_constants;

    #[test]
    fn statuses_become_errors() {
        assert_eq!(check(SUCCESS), Ok(()));
        assert_eq!(
            check_alloc(GRAPHICS_NO_VIDEO_MEMORY, 4096),
            Err(Error::OutOfMemory { requested: 4096 })
        );
        assert_eq!(
            check_alloc(NO_MEMORY, 64),
            Err(Error::OutOfMemory { requested: 64 })
        );
        assert_eq!(check(DEVICE_REMOVED), Err(Error::DeviceLost));
        let t = Duration::from_millis(5);
        assert_eq!(check_wait(TIMEOUT, t), Err(Error::Timeout(t)));
        assert_eq!(check(PENDING), Err(Error::NtStatus(PENDING)));
        assert_eq!(check_pending(PENDING), Ok(true));
        assert_eq!(check_pending(SUCCESS), Ok(false));
        assert_eq!(check_pending(DEVICE_REMOVED), Err(Error::DeviceLost));
        assert_eq!(
            check(INVALID_PARAMETER),
            Err(Error::NtStatus(0xC000_000D_u32.cast_signed()))
        );
    }

    #[test]
    fn statuses_match_the_sdk() {
        // `ntstatus.h` spells the values with a cast to `NTSTATUS` (a
        // `LONG`); compared as unsigned bit patterns.
        let s = |v: i32| u64::from(v.cast_unsigned());
        let pairs = [
            ("(ULONG)STATUS_SUCCESS", s(SUCCESS)),
            ("(ULONG)STATUS_TIMEOUT", s(TIMEOUT)),
            ("(ULONG)STATUS_PENDING", s(PENDING)),
            ("(ULONG)STATUS_NO_MEMORY", s(NO_MEMORY)),
            ("(ULONG)STATUS_BUFFER_TOO_SMALL", s(BUFFER_TOO_SMALL)),
            ("(ULONG)STATUS_INVALID_PARAMETER", s(INVALID_PARAMETER)),
            ("(ULONG)STATUS_NOT_SUPPORTED", s(NOT_SUPPORTED)),
            ("(ULONG)STATUS_DEVICE_REMOVED", s(DEVICE_REMOVED)),
            (
                "(ULONG)STATUS_GRAPHICS_NO_VIDEO_MEMORY",
                s(GRAPHICS_NO_VIDEO_MEMORY),
            ),
        ];
        check_constants(&["windows.h", "ntstatus.h"], &pairs);
    }
}
