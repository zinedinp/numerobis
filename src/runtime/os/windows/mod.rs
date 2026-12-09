//! Vendor-neutral Windows: WDDM's kernel thunks (`D3DKMT*`), the layer a
//! raw Windows backend sits on, as `os::linux` and `os::drm` are on Linux.
//!
//! - [`kmt`]: loading the thunks (a table per area) and `NTSTATUS` →
//!   [`Error`](crate::runtime::Error).
//! - [`types`]: the structs and constants they take, one file per area
//!   (adapter, device, memory, sync, submit), written from the docs and
//!   checked against the SDK headers.
//! - [`adapter`]: the adapters and what the kernel tells about them; public
//!   as [`crate::wddm`].
//! - [`device`]: a device and its paging queue; [`fence`]: monitored
//!   fences; [`va`]: GPU virtual address ranges. Each destroyed on drop,
//!   none needing driver data (the same on every vendor).
//! - [`allocation`]: the existing-heap allocation over [`host`] pages:
//!   mapped, made resident, locked.
//! - [`event`]: the Win32 event a wait with a timeout needs.

pub(crate) mod adapter;
pub(crate) mod allocation;
pub(crate) mod device;
pub(crate) mod event;
pub(crate) mod fence;
pub(crate) mod host;
pub(crate) mod kmt;
pub(crate) mod types;
pub(crate) mod va;
