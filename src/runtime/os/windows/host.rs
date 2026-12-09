//! Committed pages of this process (`VirtualAlloc`), released on drop:
//! the memory an existing-heap allocation lies over.

use core::ffi::c_void;

use crate::runtime::error::{Error, Result};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(address: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
}

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;

/// `VirtualAlloc`'s granularity: regions start on 64 KiB.
pub(crate) const GRANULARITY: usize = 64 << 10;

/// Zeroed, committed, read-write pages, whole 64 KiB regions.
#[derive(Debug)]
pub(crate) struct HostPages {
    ptr: *mut u8,
    len: usize,
}

impl HostPages {
    /// `len` bytes, a multiple of [`GRANULARITY`].
    pub(crate) fn new(len: usize) -> Result<HostPages> {
        if len == 0 || !len.is_multiple_of(GRANULARITY) {
            return Err(Error::InvalidArgument(format!(
                "host pages of {len} bytes: not a whole number of 64 KiB"
            )));
        }
        // SAFETY: a new region anywhere; the result is checked.
        let p = unsafe {
            VirtualAlloc(
                core::ptr::null_mut(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if p.is_null() {
            return Err(Error::OutOfMemory { requested: len });
        }
        Ok(HostPages { ptr: p.cast(), len })
    }

    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        // SAFETY: our region, released once, whole (size 0 with RELEASE).
        unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_come_zeroed_and_whole() {
        let p = HostPages::new(GRANULARITY).expect("64 KiB");
        assert!((p.as_ptr() as usize).is_multiple_of(GRANULARITY));
        // SAFETY: committed and ours for `len` bytes.
        let bytes = unsafe { core::slice::from_raw_parts(p.as_ptr(), p.len()) };
        assert!(bytes.iter().all(|&b| b == 0));
        assert!(matches!(
            HostPages::new(4096),
            Err(Error::InvalidArgument(_))
        ));
    }
}
