//! A device's primary context, made current on the calling thread before
//! every call, and what a `CUresult` means for the backend.

use core::ptr;

use super::api::{CuDevice, result};
use super::calls::{Handle, status};
use super::library::driver;
use super::table::Run;
use crate::runtime::error::{Error, Result};

/// `r` as a result: out of memory and the errors that lose the context
/// get their own variants, the rest stays [`Error::Cuda`].
pub(crate) fn check(r: i32) -> Result<()> {
    match r {
        result::SUCCESS => Ok(()),
        status::OUT_OF_MEMORY => Err(Error::OutOfMemory { requested: 0 }),
        status::ILLEGAL_ADDRESS => Err(Error::DeviceLost),
        r if status::STICKY.contains(&r) => Err(Error::DeviceLost),
        r => Err(Error::Cuda(r)),
    }
}

/// The primary context of one device, retained while this lives.
#[derive(Debug)]
pub(crate) struct Context {
    run: &'static Run,
    device: CuDevice,
    handle: Handle,
}

// SAFETY: a context may be current on any number of threads; every call
// makes it current first.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Retains the primary context of the device with this ordinal
    /// (after `cuInit`, which [`probe`](super::probe) calls).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] without the backend's calls in the driver
    /// library; failing calls as [`check`] maps them.
    pub(crate) fn retain(ordinal: i32) -> Result<Context> {
        let d = driver().ok_or_else(|| Error::Unsupported("no CUDA driver".into()))?;
        let run = d
            .run
            .as_ref()
            .ok_or_else(|| Error::Unsupported("CUDA driver without the backend's calls".into()))?;
        let mut device: CuDevice = 0;
        // SAFETY: an out pointer to a local.
        check(unsafe { (d.device_get)(&raw mut device, ordinal) })?;
        let mut handle = ptr::null_mut();
        // SAFETY: an out pointer to a local, a device the driver named.
        check(unsafe { (run.primary_ctx_retain)(&raw mut handle, device) })?;
        let c = Context {
            run,
            device,
            handle,
        };
        c.enter()?;
        Ok(c)
    }

    /// Makes the context current on this thread.
    ///
    /// # Errors
    ///
    /// As [`check`] maps the call's result.
    pub(crate) fn enter(&self) -> Result<()> {
        // SAFETY: a retained context.
        check(unsafe { (self.run.ctx_set_current)(self.handle) })
    }

    /// The calls, for the context's other objects.
    pub(crate) fn run(&self) -> &'static Run {
        self.run
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: retained in `retain`, released once; the thread's
        // current context is left as it was.
        unsafe { (self.run.primary_ctx_release)(self.device) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_map_to_errors() {
        assert_eq!(check(0), Ok(()));
        assert_eq!(check(2), Err(Error::OutOfMemory { requested: 0 }));
        assert_eq!(check(700), Err(Error::DeviceLost));
        assert_eq!(check(719), Err(Error::DeviceLost));
        assert_eq!(check(1), Err(Error::Cuda(1)));
        assert_eq!(check(600), Err(Error::Cuda(600)));
    }
}
