//! One error type for every backend.

use core::fmt;
use std::time::Duration;

/// Result alias.
pub type Result<T, E = Error> = core::result::Result<T, E>;

/// Errors from devices, streams and ops.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The op, format or tier is not available on this device.
    Unsupported(String),
    /// Device memory exhausted.
    OutOfMemory { requested: usize },
    /// A wait did not finish in time. The work may still complete later.
    Timeout(Duration),
    /// GPU reset or NPU firmware crash; all buffers of the device are invalid.
    DeviceLost,
    /// Required firmware is missing; `package` names what to install.
    MissingFirmware { package: String },
    /// The kernel driver is older than the backend needs.
    DriverTooOld { have: String, need: String },
    /// The kernel driver is a release the backend wasn't checked against,
    /// on a path whose ABI changes between releases (NVIDIA's RM).
    DriverUntested { have: String, tested: String },
    /// No device matched the placement request.
    NoDevice,
    /// Argument check failed before anything was submitted.
    InvalidArgument(String),
    /// Malformed kernel binary.
    BadBinary(String),
    /// A raw syscall failed with this platform error code: the errno on
    /// Unix (a failed ioctl, mmap or open), the Win32 error code on Windows
    /// (`GetLastError`), as [`std::io::Error::raw_os_error`] gives them.
    Os(i32),
    /// A Windows kernel-mode thunk (`D3DKMT*`) returned this `NTSTATUS`
    /// (shown in hex, as `0xc0000017`), when no other variant says more.
    NtStatus(i32),
    /// A CUDA Driver API call (the `cuda` backend) returned this `CUresult`,
    /// when no other variant says more.
    Cuda(i32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
            Error::OutOfMemory { requested } => {
                write!(f, "out of device memory ({requested} bytes requested)")
            }
            Error::Timeout(d) => write!(f, "timed out after {d:?}"),
            Error::DeviceLost => f.write_str("device lost"),
            Error::MissingFirmware { package } => {
                write!(f, "missing firmware (install `{package}`)")
            }
            Error::DriverTooOld { have, need } => {
                write!(f, "driver too old: have {have}, need {need}")
            }
            Error::DriverUntested { have, tested } => {
                write!(f, "driver untested: have {have}, tested {tested}")
            }
            Error::NoDevice => f.write_str("no matching device"),
            Error::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
            Error::BadBinary(s) => write!(f, "bad kernel binary: {s}"),
            Error::Os(e) => write!(f, "os error {e}"),
            Error::NtStatus(s) => write!(f, "NTSTATUS {:#010x}", s.cast_unsigned()),
            Error::Cuda(r) => write!(f, "CUresult {r}"),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntstatus_shows_in_hex() {
        // STATUS_NO_MEMORY
        let e = Error::NtStatus(0xC000_0017_u32.cast_signed());
        assert_eq!(e.to_string(), "NTSTATUS 0xc0000017");
    }
}
