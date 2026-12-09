//! Device memory (`cuMemAlloc`) and pinned host memory mapped into the
//! device (`cuMemHostAlloc`), the backend's two kinds.

use core::ffi::c_void;
use core::ptr;

use super::calls::{DevicePtr, host_alloc};
use super::context::{Context, check};
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;

/// One allocation; freed only through [`free`].
#[derive(Debug)]
pub(crate) struct Mem {
    /// The device's address: of the memory itself or of its mapping.
    pub(crate) addr: DevicePtr,
    pub(crate) size: u64,
    /// The pinned host pages; null for device memory.
    host: *mut c_void,
}

// SAFETY: a device address and a pinned host pointer, valid on any
// thread; who touches the bytes when is the core's business.
unsafe impl Send for Mem {}

impl Mem {
    /// The CPU's view of pinned host memory.
    pub(crate) fn cpu(&self) -> Option<View> {
        let len = usize::try_from(self.size).ok()?;
        (!self.host.is_null()).then(|| View {
            ptr: self.host.cast(),
            len,
        })
    }
}

/// `bytes` of device memory.
///
/// # Errors
///
/// [`Error::OutOfMemory`] when the device has no room; others as
/// [`check`] maps them.
pub(crate) fn device(c: &Context, bytes: u64) -> Result<Mem> {
    let len = usize::try_from(bytes).map_err(|_| too_big(bytes))?;
    c.enter()?;
    let mut addr = 0;
    // SAFETY: an out pointer to a local; the context is current.
    check(unsafe { (c.run().mem_alloc)(&raw mut addr, len.max(1)) })
        .map_err(|e| requested(e, bytes))?;
    Ok(Mem {
        addr,
        size: bytes,
        host: ptr::null_mut(),
    })
}

/// `bytes` of pinned host memory the device reaches through its address
/// space.
///
/// # Errors
///
/// As [`device`].
pub(crate) fn staging(c: &Context, bytes: u64) -> Result<Mem> {
    let len = usize::try_from(bytes).map_err(|_| too_big(bytes))?;
    c.enter()?;
    let run = c.run();
    let mut host = ptr::null_mut();
    let flags = host_alloc::PORTABLE | host_alloc::DEVICEMAP;
    // SAFETY: an out pointer to a local; the context is current.
    check(unsafe { (run.mem_host_alloc)(&raw mut host, len.max(1), flags) })
        .map_err(|e| requested(e, bytes))?;
    let mut addr = 0;
    // SAFETY: `host` came from `cuMemHostAlloc` with DEVICEMAP; flags 0.
    if let Err(e) = check(unsafe { (run.mem_host_get_device_pointer)(&raw mut addr, host, 0) }) {
        // SAFETY: allocated above, not handed out.
        unsafe { (run.mem_free_host)(host) };
        return Err(e);
    }
    Ok(Mem {
        addr,
        size: bytes,
        host,
    })
}

/// Gives `mem` back; the device is done with it.
pub(crate) fn free(c: &Context, mem: &Mem) {
    let run = c.run();
    // Nothing to do on failure: the context is lost, the memory with it.
    if c.enter().is_ok() {
        // SAFETY: allocated by `device` or `staging` in this context, freed once.
        unsafe {
            if mem.host.is_null() {
                (run.mem_free)(mem.addr);
            } else {
                (run.mem_free_host)(mem.host);
            }
        }
    }
}

fn requested(e: Error, bytes: u64) -> Error {
    match e {
        Error::OutOfMemory { .. } => too_big(bytes),
        e => e,
    }
}

fn too_big(bytes: u64) -> Error {
    Error::OutOfMemory {
        requested: usize::try_from(bytes).unwrap_or(usize::MAX),
    }
}
