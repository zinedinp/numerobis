//! Vendor-neutral runtime: the `Backend` trait every target implements, and
//! the API on top of it (devices, streams, buffers, errors).

pub mod abi;
pub mod backend;
pub(crate) mod buffer;
pub(crate) mod device;
#[cfg(target_os = "linux")]
pub mod dmabuf;
pub(crate) mod error;
#[allow(dead_code, reason = "every raw backend uses a part")]
pub(crate) mod mem;
#[cfg(any(target_os = "linux", windows))]
#[allow(dead_code, reason = "every raw backend uses a part")]
pub(crate) mod os;
#[cfg(any(
    feature = "nvidia",
    feature = "amd",
    feature = "tt",
    feature = "intel",
    feature = "cuda",
    feature = "mock",
    test
))]
#[allow(dead_code, reason = "every raw backend uses a part")]
pub(crate) mod raw;
pub(crate) mod record;
pub(crate) mod stream;
#[cfg(target_os = "linux")]
pub mod sync;
#[cfg(windows)]
pub mod wddm;

pub use backend::{ActKind, Arg, Backend, BufId, Fence, KernelId, KernelKey, OpSig, ResizeMode};
pub use buffer::{DeviceBuffer, HostCopy};
pub use device::{Device, Placement};
pub use error::{Error, Result};
#[cfg(feature = "mock")]
#[doc(hidden)]
pub use raw::sim::device as sim_device;
pub use record::{Bind, CommandList};
pub use stream::{DEFAULT_TIMEOUT, Exactness, Pending, Stream};
