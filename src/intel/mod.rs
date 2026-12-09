//! Intel GPUs via the `xe` DRM driver.
//!
//! Raw path (feature `intel`): the shared Emulated kernels as a zebin
//! (`kernels/bin/intel/<device>-emulated.bin`, built by `ocloc`), uploaded
//! into an instruction heap and launched with `GPGPU_WALKER` batches the
//! crate encodes itself; buffers, binding and submission through the
//! kernel's xe uAPI, no Intel user space. Uploads and downloads go through
//! CPU mappings. Every hardware fact comes from a public Intel PRM or the
//! kernel's uAPI documentation; what they leave open is refused, so today
//! only Xe-LP (12.0) opens, and only with `NUMEROBIS_INTEL_PAYLOAD` set
//! (see `driver`).
//!
//! | Module | Contents |
//! |---|---|
//! | `cmd` | command and state layouts (`PIPE_CONTROL`, walkers, descriptors) |
//! | `platform` | per IP version: MOCS, PAT, threads, ISA alignment |
//! | `encode` | one submission's batch and state from launches |
//! | `program` | the zebin loader: kernels, payload layout |
//! | `transport` | what an OS gives the driver: memory at chosen VAs, batches |
//! | `xe` | the Linux xe transport |
//! | `driver` | the raw core's driver over a transport: arenas, ring, launches |
//! | `backend` | `IntelBackend`: the raw core over the xe transport, probing |
//!
//! [`xess`]: XeSS 2, the upscaler that runs its network on XMX, as data for
//! a host that calls the library (Windows).

#[cfg(all(feature = "intel", target_os = "linux", target_pointer_width = "64"))]
pub mod backend;
#[cfg(feature = "intel")]
#[allow(dead_code, reason = "the encoder and the driver use it")]
pub(crate) mod cmd;
// OS-neutral, but only the Linux transport exists yet; 64-bit only like
// the other raw backends (device sizes and addresses become `usize`).
#[cfg(all(feature = "intel", target_pointer_width = "64"))]
#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, reason = "the WDDM transport will use it")
)]
pub(crate) mod driver;
#[cfg(feature = "intel")]
#[allow(dead_code, reason = "the driver uses it")]
pub(crate) mod encode;
#[cfg(feature = "intel")]
#[allow(dead_code, reason = "the encoder and the driver use it")]
pub(crate) mod platform;
#[cfg(feature = "intel")]
#[allow(dead_code, reason = "the driver uses it")]
pub(crate) mod program;
pub mod tiers;
#[cfg(feature = "intel")]
#[allow(dead_code, reason = "the driver and the transports use it")]
pub(crate) mod transport;
#[cfg(all(feature = "intel", target_os = "linux"))]
#[allow(dead_code, reason = "the Intel driver (`intel::driver`) uses it")]
pub(crate) mod xe;
pub mod xess;

pub use tiers::Tier;
