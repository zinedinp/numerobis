//! Mapped device or host memory seen from the CPU, independent of the OS
//! that mapped it (`mmap` on Linux, `D3DKMTLock2` on Windows).

/// A non-owning view of mapped memory with volatile accessors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct View {
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
}

// SAFETY: the view is plain memory; synchronisation is the owner's job.
unsafe impl Send for View {}
unsafe impl Sync for View {}

impl View {
    pub(crate) fn addr(&self) -> usize {
        self.ptr as usize
    }

    /// Volatile 32-bit read at byte offset `off`.
    pub(crate) fn read32(&self, off: usize) -> u32 {
        assert!(off + 4 <= self.len);
        debug_assert!(off.is_multiple_of(4), "unaligned 32-bit access at {off:#x}");
        // SAFETY: in bounds; the mapping is page aligned and `off` a multiple of 4.
        #[allow(clippy::cast_ptr_alignment, reason = "alignment checked above")]
        unsafe {
            self.ptr.add(off).cast::<u32>().read_volatile()
        }
    }

    /// Volatile 32-bit write at byte offset `off`.
    pub(crate) fn write32(&self, off: usize, v: u32) {
        assert!(off + 4 <= self.len);
        debug_assert!(off.is_multiple_of(4), "unaligned 32-bit access at {off:#x}");
        // SAFETY: in bounds; the mapping is page aligned and `off` a multiple of 4.
        #[allow(clippy::cast_ptr_alignment, reason = "alignment checked above")]
        unsafe {
            self.ptr.add(off).cast::<u32>().write_volatile(v);
        }
    }

    /// Volatile 64-bit read at byte offset `off`.
    pub(crate) fn read64(&self, off: usize) -> u64 {
        assert!(off + 8 <= self.len);
        debug_assert!(off.is_multiple_of(8), "unaligned 64-bit access at {off:#x}");
        // SAFETY: in bounds; the mapping is page aligned and `off` a multiple of 8.
        #[allow(clippy::cast_ptr_alignment, reason = "alignment checked above")]
        unsafe {
            self.ptr.add(off).cast::<u64>().read_volatile()
        }
    }

    /// Volatile 64-bit write at byte offset `off`.
    pub(crate) fn write64(&self, off: usize, v: u64) {
        assert!(off + 8 <= self.len);
        debug_assert!(off.is_multiple_of(8), "unaligned 64-bit access at {off:#x}");
        // SAFETY: in bounds; the mapping is page aligned and `off` a multiple of 8.
        #[allow(clippy::cast_ptr_alignment, reason = "alignment checked above")]
        unsafe {
            self.ptr.add(off).cast::<u64>().write_volatile(v);
        }
    }

    pub(crate) fn write_bytes(&self, off: usize, src: &[u8]) {
        assert!(off + src.len() <= self.len);
        // SAFETY: in bounds; the device does not access this range concurrently
        // (callers order host writes before submission).
        unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(off), src.len()) }
    }

    pub(crate) fn read_bytes(&self, off: usize, dst: &mut [u8]) {
        assert!(off + dst.len() <= self.len);
        // SAFETY: as in write_bytes, after the producing work has signalled.
        unsafe { core::ptr::copy_nonoverlapping(self.ptr.add(off), dst.as_mut_ptr(), dst.len()) }
    }
}
