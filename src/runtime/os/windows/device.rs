//! A device on an adapter and its paging queue, each destroyed on drop.
//!
//! A [`Device`] owns allocations, fences and contexts; a [`PagingQueue`]
//! is where residency and GPU VA mapping run, its monitored fence telling
//! when they are done. Vendor-neutral: no driver data in either.

use std::time::Duration;

use super::adapter::{MemoryModel, OpenAdapter};
use super::fence::FenceView;
use super::kmt::{self, kmt};
use super::types::{
    CreateDevice, CreatePagingQueue, DestroyDevice, DestroyPagingQueue, Handle, PagingQueuePriority,
};
use crate::runtime::error::{Error, Result};

/// A WDDM 2 device (no command buffer of its own: work goes through
/// contexts and queues), on an adapter it keeps open.
#[derive(Debug)]
pub(crate) struct Device {
    handle: Handle,
    memory_model: Option<MemoryModel>,
    // Closed after the device is destroyed (fields drop after `drop`).
    adapter: OpenAdapter,
}

impl Device {
    /// A device on the adapter with this LUID.
    pub(crate) fn open(luid: u64) -> Result<Device> {
        let adapter = OpenAdapter::from_luid(luid)?;
        let mut c = CreateDevice::on(adapter.handle(), 0);
        // SAFETY: a plain struct; the out pointers stay null for WDDM 2.
        kmt::check(unsafe { kmt()?.device()?.create_device.call(&mut c) })?;
        Ok(Device {
            handle: c.device,
            memory_model: adapter.memory_model(),
            adapter,
        })
    }

    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    pub(crate) fn adapter(&self) -> Handle {
        self.adapter.handle()
    }

    /// Whether this process has a GPU VA space of its own here (`GpuMmu`).
    pub(crate) fn gpu_va(&self) -> bool {
        self.memory_model.is_some_and(|m| m.gpu_mmu)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if let Ok(d) = kmt().and_then(kmt::Kmt::device) {
            let mut destroy = DestroyDevice {
                device: self.handle,
            };
            // SAFETY: our handle, destroyed once; whatever still borrowed
            // the device is gone (the borrows end before drop).
            let _ = unsafe { d.destroy_device.call(&mut destroy) };
        }
    }
}

/// A paging queue of a [`Device`], with its monitored fence.
#[derive(Debug)]
pub(crate) struct PagingQueue<'d> {
    device: &'d Device,
    handle: Handle,
    fence: FenceView,
}

impl<'d> PagingQueue<'d> {
    pub(crate) fn new(
        device: &'d Device,
        priority: PagingQueuePriority,
    ) -> Result<PagingQueue<'d>> {
        let mut c = CreatePagingQueue::on(device.handle(), priority);
        // SAFETY: a plain struct; the kernel fills in the handles and the
        // fence's address.
        kmt::check(unsafe { kmt()?.device()?.create_paging_queue.call(&mut c) })?;
        let queue = PagingQueue {
            device,
            handle: c.paging_queue,
            // SAFETY: the queue's fence mapping, valid until the queue is
            // destroyed (our drop). A null one is never read: dropped below.
            fence: unsafe { FenceView::new(device.handle(), c.fence, c.fence_cpu_va.cast()) },
        };
        if c.fence_cpu_va.is_null() {
            return Err(Error::Unsupported(
                "paging queue without a CPU-mapped fence".into(),
            ));
        }
        Ok(queue)
    }

    pub(crate) fn handle(&self) -> Handle {
        self.handle
    }

    pub(crate) fn device(&self) -> &'d Device {
        self.device
    }

    pub(crate) fn fence(&self) -> &FenceView {
        &self.fence
    }

    /// Waits until the paging work up to `value` is done (the value a
    /// mapping or `MakeResident` returned).
    pub(crate) fn wait(&self, value: u64, timeout: Option<Duration>) -> Result<()> {
        self.fence.wait(value, timeout)
    }
}

impl Drop for PagingQueue<'_> {
    fn drop(&mut self) {
        if let Ok(d) = kmt().and_then(kmt::Kmt::device) {
            let mut destroy = DestroyPagingQueue {
                paging_queue: self.handle,
            };
            // SAFETY: our handle, destroyed once (its fence with it).
            let _ = unsafe { d.destroy_paging_queue.call(&mut destroy) };
        }
    }
}

/// The LUID and name of every adapter that renders (no display-only
/// ones: they have no engines), the live tests' targets.
#[cfg(test)]
pub(crate) fn render_adapters() -> Vec<(u64, String)> {
    super::adapter::adapters()
        .expect("D3DKMT")
        .into_iter()
        .filter(|a| a.kind.render())
        .map(|a| (a.luid, a.name.unwrap_or_default()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_render_adapter_opens_a_device_and_paging_queues() {
        let adapters = render_adapters();
        assert_ne!(adapters, []);
        for (luid, name) in adapters {
            let device = Device::open(luid).unwrap_or_else(|e| panic!("{name}: device: {e}"));
            assert_ne!(device.handle(), 0, "{name}");
            for priority in [
                PagingQueuePriority::Normal,
                PagingQueuePriority::AboveNormal,
            ] {
                let q = PagingQueue::new(&device, priority)
                    .unwrap_or_else(|e| panic!("{name}: paging queue: {e}"));
                assert_ne!((q.handle(), q.fence().handle()), (0, 0), "{name}");
                // Nothing queued: the fence is where it started.
                let now = q.fence().value();
                q.wait(now, Some(Duration::ZERO))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        }
    }
}
