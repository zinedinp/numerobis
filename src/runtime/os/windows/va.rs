//! Ranges of the process's GPU virtual address space: reserved through a
//! paging queue, freed on drop. Mapping allocations into them comes with
//! the allocations.

use std::time::Duration;

use super::device::PagingQueue;
use super::kmt::{self, kmt};
use super::types::{FreeGpuVa, GpuVa, ReserveGpuVa};
use crate::runtime::error::{Error, Result};

/// GPU VA pages: 4 KiB, as `MapGpuVirtualAddress` counts them.
pub(crate) const PAGE: u64 = 4096;

/// A reserved range, nothing mapped in it yet.
#[derive(Debug)]
pub(crate) struct VaRange<'q, 'd> {
    queue: &'q PagingQueue<'d>,
    base: GpuVa,
    size: u64,
}

impl<'q, 'd> VaRange<'q, 'd> {
    /// `size` bytes (whole pages) anywhere the kernel chooses; waits up to
    /// `timeout` for the paging work the reservation queues.
    /// [`Error::Unsupported`] on an adapter without `GpuMmu` (`IoMmu`, or a
    /// software adapter such as the Basic Render Driver).
    pub(crate) fn reserve(
        queue: &'q PagingQueue<'d>,
        size: u64,
        timeout: Option<Duration>,
    ) -> Result<VaRange<'q, 'd>> {
        if !queue.device().gpu_va() {
            return Err(Error::Unsupported(
                "GPU VA ranges need a GpuMmu adapter".into(),
            ));
        }
        if size == 0 || !size.is_multiple_of(PAGE) {
            return Err(Error::InvalidArgument(format!(
                "GPU VA size {size} is not a whole number of 4 KiB pages"
            )));
        }
        let mut r = ReserveGpuVa {
            paging_queue: queue.handle(),
            size,
            ..ReserveGpuVa::default()
        };
        // SAFETY: a plain struct; the kernel fills in the address.
        kmt::check(unsafe { kmt()?.memory()?.reserve_gpu_va.call(&mut r) })?;
        let range = VaRange {
            queue,
            base: r.va,
            size,
        };
        queue.wait(r.paging_fence, timeout)?;
        Ok(range)
    }

    pub(crate) fn base(&self) -> GpuVa {
        self.base
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn queue(&self) -> &'q PagingQueue<'d> {
        self.queue
    }
}

impl Drop for VaRange<'_, '_> {
    fn drop(&mut self) {
        if let Ok(m) = kmt().and_then(kmt::Kmt::memory) {
            let mut free = FreeGpuVa {
                adapter: self.queue.device().adapter(),
                base: self.base,
                size: self.size,
            };
            // SAFETY: our range, freed once.
            let _ = unsafe { m.free_gpu_va.call(&mut free) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::device::{Device, render_adapters};
    use super::super::types::PagingQueuePriority;
    use super::*;

    /// On `GpuMmu` adapters; the others say so.
    #[test]
    fn va_ranges_are_reserved_apart_and_freed() {
        let wait = Some(Duration::from_secs(5));
        for (luid, name) in render_adapters() {
            let device = Device::open(luid).unwrap_or_else(|e| panic!("{name}: {e}"));
            let q = PagingQueue::new(&device, PagingQueuePriority::Normal)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            if !device.gpu_va() {
                let r = VaRange::reserve(&q, 1 << 20, wait);
                assert!(matches!(r, Err(Error::Unsupported(_))), "{name}: {r:?}");
                continue;
            }
            let a = VaRange::reserve(&q, 1 << 20, wait).unwrap_or_else(|e| panic!("{name}: {e}"));
            let b = VaRange::reserve(&q, 64 << 10, wait).unwrap_or_else(|e| panic!("{name}: {e}"));
            for r in [&a, &b] {
                assert!(
                    r.base() != 0 && r.base().is_multiple_of(PAGE),
                    "{name}: {r:?}"
                );
            }
            let apart = a.base() + a.size() <= b.base() || b.base() + b.size() <= a.base();
            assert!(apart, "{name}: {a:?} {b:?}");
            assert!(matches!(
                VaRange::reserve(&q, 100, wait),
                Err(Error::InvalidArgument(_))
            ));
            // Freed and reserved again.
            drop(a);
            VaRange::reserve(&q, 1 << 20, wait).unwrap_or_else(|e| panic!("{name}: {e}"));
            eprintln!("GPU VA ranges on {name}: {:#x}", b.base());
        }
    }
}
