//! Whether CUDA is there: the driver library, its version, `cuInit`, and
//! every device.

use core::ffi::{CStr, c_char};
use std::fmt;

use super::api::result;
use super::device::{self, CudaDevice};
use super::library::{Driver, driver};

/// The CUDA version a driver supports, from `cuDriverGetVersion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CudaVersion {
    pub major: u32,
    pub minor: u32,
}

impl CudaVersion {
    /// From the packed `1000 * major + 10 * minor` (12080 is 12.8).
    #[must_use]
    pub const fn from_raw(v: u32) -> Self {
        Self {
            major: v / 1000,
            minor: v % 1000 / 10,
        }
    }
}

impl fmt::Display for CudaVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// What the CUDA driver says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cuda {
    /// No driver library (`nvcuda.dll`, `libcuda.so.1`), or one without
    /// the calls detection needs.
    Missing,
    /// A library, but `cuInit` failed: its `CUresult` and the driver's
    /// name for it (`CUDA_ERROR_INSUFFICIENT_DRIVER`, ...).
    NoInit {
        version: Option<CudaVersion>,
        result: i32,
        name: Option<String>,
    },
    /// The driver's CUDA version and its devices (none: no NVIDIA GPU).
    Found {
        version: CudaVersion,
        devices: Vec<CudaDevice>,
    },
}

impl Cuda {
    /// The devices; empty unless [`Found`](Self::Found).
    #[must_use]
    pub fn devices(&self) -> &[CudaDevice] {
        match self {
            Self::Found { devices, .. } => devices,
            _ => &[],
        }
    }
}

impl fmt::Display for Cuda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => f.write_str("no CUDA driver"),
            Self::NoInit {
                version,
                result,
                name,
            } => {
                f.write_str("CUDA driver")?;
                if let Some(v) = version {
                    write!(f, " {v}")?;
                }
                write!(f, ", cuInit failed: {result}")?;
                if let Some(n) = name {
                    write!(f, " ({n})")?;
                }
                Ok(())
            }
            Self::Found { version, devices } => {
                write!(f, "CUDA {version} driver, {} device(s)", devices.len())
            }
        }
    }
}

/// Opens the driver library (once) and asks it. `CUDA_ERROR_NO_DEVICE`
/// is an answer, not a failure: [`Cuda::Found`] with no devices.
#[must_use]
pub fn probe() -> Cuda {
    let Some(d) = driver() else {
        return Cuda::Missing;
    };
    let version = driver_version(d);
    // SAFETY: flags must be 0; repeated calls are allowed.
    let r = unsafe { (d.init)(0) };
    match (r, version) {
        (result::SUCCESS, Some(version)) => Cuda::Found {
            version,
            devices: devices(d),
        },
        (result::NO_DEVICE, Some(version)) => Cuda::Found {
            version,
            devices: Vec::new(),
        },
        (r, version) => Cuda::NoInit {
            version,
            result: r,
            name: error_name(d, r),
        },
    }
}

fn driver_version(d: &Driver) -> Option<CudaVersion> {
    let mut v = 0;
    // SAFETY: an out pointer to a local; allowed before `cuInit`.
    let r = unsafe { (d.get_version)(&raw mut v) };
    let v = u32::try_from(v)
        .ok()
        .filter(|&v| r == result::SUCCESS && v > 0)?;
    Some(CudaVersion::from_raw(v))
}

fn devices(d: &Driver) -> Vec<CudaDevice> {
    let mut n = 0;
    // SAFETY: an out pointer to a local, after `cuInit`.
    if unsafe { (d.device_get_count)(&raw mut n) } != result::SUCCESS {
        return Vec::new();
    }
    (0..n).filter_map(|i| device::read(d, i)).collect()
}

fn error_name(d: &Driver, r: i32) -> Option<String> {
    let f = d.get_error_name?;
    let mut p: *const c_char = core::ptr::null();
    // SAFETY: an out pointer; the string is the driver's, static.
    if unsafe { f(r, &raw mut p) } != result::SUCCESS || p.is_null() {
        return None;
    }
    // SAFETY: a NUL-terminated string the driver owns for good.
    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_unpack_and_answers_read_as_one_line() {
        assert_eq!(CudaVersion::from_raw(12080).to_string(), "12.8");
        assert_eq!(CudaVersion::from_raw(13000).to_string(), "13.0");
        assert_eq!(Cuda::Missing.to_string(), "no CUDA driver");
        let failed = Cuda::NoInit {
            version: Some(CudaVersion::from_raw(12080)),
            result: 35,
            name: Some("CUDA_ERROR_INSUFFICIENT_DRIVER".into()),
        };
        assert_eq!(
            failed.to_string(),
            "CUDA driver 12.8, cuInit failed: 35 (CUDA_ERROR_INSUFFICIENT_DRIVER)"
        );
        assert_eq!(failed.devices(), &[]);
    }
}
