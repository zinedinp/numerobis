//! Monitored fences: a `u64` in memory the CPU reads directly, raised by
//! signals (from the CPU or a GPU context) and waited on by value.
//!
//! - [`FenceView`]: reading and waiting, for any monitored fence: one of
//!   ours or a paging queue's.
//! - [`MonitoredFence`]: one created on a [`Device`], destroyed on drop.

use std::time::Duration;

use super::device::Device;
use super::event::Event;
use super::kmt::{self, kmt};
use super::types::{
    CreateSyncObject2, DestroySyncObject, GpuVa, Handle, SignalFromCpu, WaitFromCpu,
};
use crate::runtime::error::{Error, Result};

/// A monitored fence as the CPU sees it: its handle, its device and where
/// its value is mapped (read-only).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FenceView {
    device: Handle,
    object: Handle,
    cpu: *const u64,
}

// SAFETY: the pointer is a read-only kernel mapping, read with volatile
// loads; the handles are plain numbers the kernel checks. Any thread may
// read and wait.
unsafe impl Send for FenceView {}
// SAFETY: as above.
unsafe impl Sync for FenceView {}

impl FenceView {
    /// # Safety
    ///
    /// `cpu` is the fence's `FenceValueCPUVirtualAddress`: mapped, 8-byte
    /// aligned and readable for as long as the view is used.
    pub(crate) unsafe fn new(device: Handle, object: Handle, cpu: *const u64) -> FenceView {
        FenceView {
            device,
            object,
            cpu,
        }
    }

    pub(crate) fn handle(&self) -> Handle {
        self.object
    }

    /// The value now. The GPU writes it whole; a 32-bit build reads it in
    /// two halves, so it reads again until two reads agree.
    pub(crate) fn value(&self) -> u64 {
        // SAFETY: `new`'s promise.
        let read = || unsafe { self.cpu.read_volatile() };
        let mut v = read();
        if cfg!(target_pointer_width = "64") {
            return v;
        }
        loop {
            let again = read();
            if again == v {
                return v;
            }
            v = again;
        }
    }

    pub(crate) fn reached(&self, value: u64) -> bool {
        self.value() >= value
    }

    /// Blocks until the fence reaches `value`, or [`Error::Timeout`] after
    /// `timeout` (`None`: no timeout).
    pub(crate) fn wait(&self, value: u64, timeout: Option<Duration>) -> Result<()> {
        if self.reached(value) {
            return Ok(());
        }
        let event = Event::new()?;
        let mut w = WaitFromCpu {
            device: self.device,
            count: 1,
            objects: &raw const self.object,
            values: &raw const value,
            event: event.raw(),
            flags: 0,
        };
        // SAFETY: one handle and one value, both live across the call; the
        // kernel references the event itself.
        kmt::check(unsafe { kmt()?.sync()?.wait_from_cpu.call(&mut w) })?;
        if event.wait(timeout)? || self.reached(value) {
            Ok(())
        } else {
            Err(Error::Timeout(timeout.unwrap_or(Duration::MAX)))
        }
    }
}

/// A monitored fence of a [`Device`], destroyed on drop.
#[derive(Debug)]
pub(crate) struct MonitoredFence<'d> {
    device: &'d Device,
    view: FenceView,
    gpu_va: GpuVa,
}

impl<'d> MonitoredFence<'d> {
    /// A fence on `device` starting at `initial`.
    pub(crate) fn new(device: &'d Device, initial: u64) -> Result<MonitoredFence<'d>> {
        let mut c = CreateSyncObject2::monitored_fence(device.handle(), initial, 0);
        // SAFETY: a plain struct; the kernel fills in the handle and the
        // two addresses.
        kmt::check(unsafe { kmt()?.sync()?.create.call(&mut c) })?;
        // SAFETY: created as the monitored member; the kernel wrote it.
        let m = unsafe { c.info.payload.monitored };
        let fence = MonitoredFence {
            device,
            // SAFETY: the kernel's CPU mapping of this fence, valid until it
            // is destroyed (our drop, after every use of the view). A null
            // one is never read: the fence is dropped below.
            view: unsafe { FenceView::new(device.handle(), c.sync_object, m.cpu_va.cast()) },
            gpu_va: m.gpu_va,
        };
        if m.cpu_va.is_null() {
            return Err(Error::Unsupported(
                "monitored fence without a CPU mapping".into(),
            ));
        }
        Ok(fence)
    }

    pub(crate) fn view(&self) -> &FenceView {
        &self.view
    }

    /// Where a GPU context writes the value.
    pub(crate) fn gpu_va(&self) -> GpuVa {
        self.gpu_va
    }

    pub(crate) fn value(&self) -> u64 {
        self.view.value()
    }

    /// Raises the fence to `value` from the CPU.
    pub(crate) fn signal(&self, value: u64) -> Result<()> {
        let mut s = SignalFromCpu {
            device: self.device.handle(),
            count: 1,
            objects: &raw const self.view.object,
            values: &raw const value,
            flags: 0,
        };
        // SAFETY: one handle and one value, live across the call.
        kmt::check(unsafe { kmt()?.sync()?.signal_from_cpu.call(&mut s) })
    }

    /// [`FenceView::wait`].
    pub(crate) fn wait(&self, value: u64, timeout: Option<Duration>) -> Result<()> {
        self.view.wait(value, timeout)
    }
}

impl Drop for MonitoredFence<'_> {
    fn drop(&mut self) {
        if let Ok(sync) = kmt().and_then(kmt::Kmt::sync) {
            let mut d = DestroySyncObject {
                sync_object: self.view.object,
            };
            // SAFETY: our handle, destroyed once.
            let _ = unsafe { sync.destroy.call(&mut d) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::device::render_adapters;
    use super::*;

    /// Signalled from the CPU, read back through the mapping, waited on:
    /// at once when reached, a timeout when not, and woken by a signal
    /// from another thread.
    #[test]
    fn monitored_fences_round_trip_on_every_render_adapter() {
        let short = Some(Duration::from_millis(20));
        for (luid, name) in render_adapters() {
            let device = Device::open(luid).unwrap_or_else(|e| panic!("{name}: {e}"));
            let fence = MonitoredFence::new(&device, 3).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(fence.value(), 3, "{name}");
            fence
                .wait(3, short)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            fence.signal(7).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(fence.value(), 7, "{name}");
            fence
                .wait(5, short)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                matches!(fence.wait(8, short), Err(Error::Timeout(_))),
                "{name}"
            );
            std::thread::scope(|s| {
                s.spawn(|| {
                    std::thread::sleep(Duration::from_millis(30));
                    fence.signal(9).expect("signal");
                });
                fence
                    .wait(9, Some(Duration::from_secs(5)))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            });
            assert_eq!(fence.value(), 9, "{name}");
        }
    }
}
