//! Allocations without driver data: the standard existing-heap allocation
//! over this process's own pages ([`HostPages`]), which every WDDM 2
//! driver takes (D3D12's `OpenExistingHeapFromAddress` is made of it).
//!
//! The order: create over the pages, map into a [`VaRange`], make
//! resident (both wait for the paging fence), and the GPU reaches the
//! pages at the mapped address. Destroyed on drop, which unmaps it.

use core::marker::PhantomData;
use std::time::Duration;

use super::device::{Device, PagingQueue};
use super::host::HostPages;
use super::kmt::{self, kmt};
use super::types::{
    AllocationInfo2, CreateAllocation, CreateStandardAllocation, DestroyAllocation2, Evict, GpuVa,
    Handle, Lock2, MakeResident, MapGpuVa, Unlock2, alloc_flags, protection,
};
use super::va::{PAGE, VaRange};
use crate::runtime::error::{Error, Result};

/// An allocation over [`HostPages`] it borrows (they outlive it).
#[derive(Debug)]
pub(crate) struct Allocation<'a> {
    device: &'a Device,
    handle: Handle,
    size: u64,
    pages: PhantomData<&'a HostPages>,
}

impl<'a> Allocation<'a> {
    /// The existing-heap allocation over all of `pages`.
    pub(crate) fn existing_heap(
        device: &'a Device,
        pages: &'a HostPages,
    ) -> Result<Allocation<'a>> {
        let size = pages.len() as u64;
        let standard = CreateStandardAllocation::existing_heap(pages.len());
        let mut info = AllocationInfo2::with_driver_data(&[]);
        info.system_mem = pages.as_ptr().cast_const().cast();
        info.driver_data = core::ptr::null();
        let mut c = CreateAllocation {
            device: device.handle(),
            resource: 0,
            global_share: 0,
            runtime_data: core::ptr::null(),
            runtime_data_size: 0,
            driver_data: (&raw const standard).cast(),
            driver_data_size: 0,
            count: 1,
            allocations: &raw mut info,
            flags: alloc_flags::STANDARD_ALLOCATION | alloc_flags::EXISTING_SYS_MEM,
            runtime_resource: core::ptr::null_mut(),
        };
        // SAFETY: `standard` and `info` live across the call; the pages are
        // committed for `size` bytes and outlive the allocation (`'a`).
        let s = unsafe { kmt()?.memory()?.create_allocation2.call(&mut c) };
        kmt::check_alloc(s, pages.len())?;
        Ok(Allocation {
            device,
            handle: info.allocation,
            size,
            pages: PhantomData,
        })
    }

    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    /// Maps all of it, read-write, at the start of `range`, and waits for
    /// the mapping. The range is unmapped when it or the allocation goes.
    pub(crate) fn map(&self, range: &VaRange<'_, '_>, timeout: Option<Duration>) -> Result<GpuVa> {
        if range.size() < self.size {
            return Err(Error::InvalidArgument(format!(
                "a range of {} bytes for an allocation of {}",
                range.size(),
                self.size
            )));
        }
        let mut m = MapGpuVa {
            paging_queue: range.queue().handle(),
            base: range.base(),
            allocation: self.handle,
            size_pages: self.size / PAGE,
            protection: protection::WRITE,
            ..MapGpuVa::default()
        };
        // SAFETY: a plain struct; the range and the allocation are ours.
        let s = unsafe { kmt()?.memory()?.map_gpu_va.call(&mut m) };
        kmt::check_pending(s)?;
        range.queue().wait(m.paging_fence, timeout)?;
        Ok(m.va)
    }

    /// Makes it resident through `queue` and waits until it is.
    pub(crate) fn make_resident(
        &self,
        queue: &PagingQueue<'_>,
        timeout: Option<Duration>,
    ) -> Result<()> {
        let mut r = MakeResident {
            paging_queue: queue.handle(),
            count: 1,
            allocations: &raw const self.handle,
            priorities: core::ptr::null(),
            flags: 0,
            paging_fence: 0,
            bytes_to_trim: 0,
        };
        // SAFETY: one handle, live across the call.
        let s = unsafe { kmt()?.memory()?.make_resident.call(&mut r) };
        if kmt::check_pending(s)? {
            queue.wait(r.paging_fence, timeout)?;
        }
        Ok(())
    }

    /// Lets the kernel page it out (the GPU must be done with it).
    pub(crate) fn evict(&self) -> Result<()> {
        let mut e = Evict {
            device: self.device.handle(),
            count: 1,
            allocations: &raw const self.handle,
            flags: 0,
            bytes_to_trim: 0,
        };
        // SAFETY: one handle, live across the call.
        kmt::check(unsafe { kmt()?.memory()?.evict.call(&mut e) })
    }

    /// The CPU's view of it, until the returned lock drops.
    pub(crate) fn lock(&self) -> Result<Locked<'_, 'a>> {
        let mut l = Lock2 {
            device: self.device.handle(),
            allocation: self.handle,
            flags: 0,
            data: core::ptr::null_mut(),
        };
        // SAFETY: a plain struct; the kernel fills in the pointer.
        kmt::check(unsafe { kmt()?.memory()?.lock2.call(&mut l) })?;
        if l.data.is_null() {
            return Err(Error::Unsupported("Lock2 without a pointer".into()));
        }
        Ok(Locked {
            allocation: self,
            ptr: l.data.cast(),
        })
    }
}

impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        if let Ok(m) = kmt().and_then(kmt::Kmt::memory) {
            let mut d = DestroyAllocation2 {
                device: self.device.handle(),
                resource: 0,
                allocations: &raw const self.handle,
                count: 1,
                flags: 0,
            };
            // SAFETY: our handle, destroyed once; the kernel waits for the
            // GPU to be done with it (no `ASSUME_NOT_IN_USE`).
            let _ = unsafe { m.destroy_allocation2.call(&mut d) };
        }
    }
}

/// A locked allocation: its bytes at [`ptr`](Self::ptr), unlocked on drop.
#[derive(Debug)]
pub(crate) struct Locked<'l, 'a> {
    allocation: &'l Allocation<'a>,
    ptr: *mut u8,
}

impl Locked<'_, '_> {
    pub(crate) fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for Locked<'_, '_> {
    fn drop(&mut self) {
        if let Ok(m) = kmt().and_then(kmt::Kmt::memory) {
            let mut u = Unlock2 {
                device: self.allocation.device.handle(),
                allocation: self.allocation.handle,
            };
            // SAFETY: our lock, released once.
            let _ = unsafe { m.unlock2.call(&mut u) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::device::render_adapters;
    use super::super::host::GRANULARITY;
    use super::super::types::PagingQueuePriority;
    use super::*;

    /// A pattern written into the pages reads back through the lock; on
    /// `GpuMmu` adapters the allocation also maps into a range and goes
    /// resident.
    #[test]
    fn existing_heaps_lie_over_our_pages() {
        let wait = Some(Duration::from_secs(5));
        for (luid, name) in render_adapters() {
            let fail = |what: &str, e: Error| -> ! { panic!("{name}: {what}: {e}") };
            let pages = HostPages::new(4 * GRANULARITY).expect("host pages");
            // SAFETY: committed and ours.
            let bytes = unsafe { core::slice::from_raw_parts_mut(pages.as_ptr(), pages.len()) };
            for (b, v) in bytes.iter_mut().zip((0..251u8).cycle()) {
                *b = v;
            }
            let device = Device::open(luid).unwrap_or_else(|e| fail("device", e));
            let alloc = Allocation::existing_heap(&device, &pages)
                .unwrap_or_else(|e| fail("existing heap", e));
            assert_ne!(alloc.handle(), 0, "{name}");
            {
                let locked = alloc.lock().unwrap_or_else(|e| fail("lock", e));
                // SAFETY: the lock maps the whole allocation.
                let seen = unsafe { core::slice::from_raw_parts(locked.ptr(), pages.len()) };
                assert!(seen == &*bytes, "{name}: the lock shows other bytes");
            }
            if !device.gpu_va() {
                continue;
            }
            let q = PagingQueue::new(&device, PagingQueuePriority::Normal)
                .unwrap_or_else(|e| fail("paging queue", e));
            let range =
                VaRange::reserve(&q, alloc.size(), wait).unwrap_or_else(|e| fail("reserve", e));
            let va = alloc.map(&range, wait).unwrap_or_else(|e| fail("map", e));
            assert_eq!(va, range.base(), "{name}");
            alloc
                .make_resident(&q, wait)
                .unwrap_or_else(|e| fail("make resident", e));
            alloc.evict().unwrap_or_else(|e| fail("evict", e));
            eprintln!(
                "existing heap on {name}: {} KiB at GPU VA {va:#x}",
                alloc.size() >> 10
            );
        }
    }
}
