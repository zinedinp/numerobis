//! CUDA, feature `cuda`: detection, and the `cuda` comfort backend on
//! 64-bit builds. The driver library (`nvcuda.dll`, `libcuda.so.1`) is
//! loaded at run time, so a build without NVIDIA's driver still starts
//! and [`probe`] says [`Cuda::Missing`].
//!
//! ```no_run
//! use numerobis::cuda;
//!
//! let c = cuda::probe();
//! println!("{c}");
//! for d in c.devices() {
//!     println!("  {} (sm_{}), {:?}", d.name, d.compute.sm(), d.engine());
//! }
//! ```
//!
//! The backend runs the shared Emulated kernels (`kernels/bin/nvidia`)
//! under the raw core, as the raw NVIDIA path does: the cubin of the
//! device's compute capability, else the PTX (7.5 and up), which the
//! driver compiles.
//!
//! - `api`: the detection calls, declared by hand from NVIDIA's
//!   reference;
//! - `calls`: the backend's calls, the same way;
//! - `library`: loading both (`table`: the backend's);
//! - `device`: one device and how it matches the PCI scan, WDDM (LUID)
//!   and Vulkan (LUID or PCI location);
//! - `probe`: the answer ([`probe()`](probe()));
//! - `context`: the primary context, `CUresult` as errors;
//! - `memory`: device memory, pinned host memory for staging;
//! - `module`: the kernels, cubin or PTX;
//! - `timeline`: the stream and its events;
//! - `driver`: the raw core's driver;
//! - `backend`: `CudaBackend`, probing (64-bit builds).

mod api;
#[cfg(target_pointer_width = "64")]
pub mod backend;
#[cfg(target_pointer_width = "64")]
mod calls;
#[cfg(target_pointer_width = "64")]
mod context;
mod device;
#[cfg(target_pointer_width = "64")]
mod driver;
mod library;
#[cfg(target_pointer_width = "64")]
mod memory;
#[cfg(target_pointer_width = "64")]
mod module;
mod probe;
#[cfg(target_pointer_width = "64")]
mod table;
#[cfg(test)]
mod tests;
#[cfg(target_pointer_width = "64")]
mod timeline;
#[cfg(all(test, any(target_os = "linux", windows)))]
mod toolkit;

#[cfg(target_pointer_width = "64")]
pub use backend::CudaBackend;
pub use device::{ComputeCapability, CudaDevice};
pub use probe::{Cuda, CudaVersion, probe};
