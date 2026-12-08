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

pub(crate) mod adapter;
pub(crate) mod kmt;
pub(crate) mod types;
