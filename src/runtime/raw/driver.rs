//! The [`Driver`] trait: what one vendor's raw path has to provide so
//! that [`RawBackend`](super::RawBackend) can implement
//! [`Backend`](crate::runtime::Backend) on top of it.
//!
//! A driver knows its device memory, its queues and its kernel binary. The
//! core knows everything else: handle tables, bounds checks, staging,
//! the order between queues, deferred frees and the fence encoding.
//!
//! Work runs on *timelines*: queues whose submissions complete in order,
//! each counting its own values up from 1. A [`Point`] names one
//! submission on one timeline.

#[cfg(target_os = "linux")]
use std::os::fd::{BorrowedFd, OwnedFd};
use std::time::Duration;

use crate::engine::FeatureSet;
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;

/// Timelines a driver may have; the core keeps per-buffer state for each.
pub(crate) const MAX_TIMELINES: usize = 4;

/// One submission: value `value` on timeline `timeline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Point {
    pub(crate) timeline: u8,
    pub(crate) value: u64,
}

/// What an allocation is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemKind {
    /// A user buffer: device memory where the device has its own.
    Device,
    /// Host memory the copy timeline reads and writes, mapped for the CPU.
    Staging,
}

/// One 32-bit-or-pointer kernel argument after the core resolved buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Word {
    /// A whole buffer: its device address and size.
    Buf {
        addr: u64,
        bytes: u64,
    },
    B32(u32),
}

/// One kernel launch of a [`Work::Launch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Item {
    pub(crate) symbol: &'static str,
    pub(crate) words: Vec<Word>,
    /// Work items, never 0.
    pub(crate) items: u32,
}

/// One device-side copy of a [`Work::Copy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) dst: u64,
    pub(crate) src: u64,
    /// Never 0.
    pub(crate) bytes: u64,
}

/// One submission's work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Work<'a> {
    /// Nothing; still a point on the timeline (self-test, ordering).
    Nop,
    Copy(&'a [Region]),
    /// Launches in order, each seeing every earlier one's writes.
    Launch(&'a [Item]),
}

/// A host transfer of [`Driver::host_io`].
#[derive(Debug)]
pub(crate) enum HostIo<'a> {
    Write(&'a [u8]),
    Read(&'a mut [u8]),
}

/// How uploads and downloads reach device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Copies {
    /// A copy engine on this timeline, through [`MemKind::Staging`] memory.
    Engine(u8),
    /// The CPU through the buffer's mapping ([`Driver::cpu`]), once the
    /// device is done with the buffer.
    Cpu,
    /// The driver moves the bytes itself ([`Driver::host_io`]), synchronously.
    HostIo,
}

/// What the core needs to know about a driver.
#[derive(Debug, Clone)]
pub(crate) struct Info {
    pub(crate) features: FeatureSet,
    /// Timelines `0..timelines`; at most [`MAX_TIMELINES`].
    pub(crate) timelines: u8,
    /// The timeline kernels run on.
    pub(crate) compute: u8,
    pub(crate) copies: Copies,
    /// Where the device sits on PCI, if the driver knows it: [`Device::all`](crate::Device::all)
    /// keeps one device per address.
    pub(crate) pci: Option<crate::pci::PciAddress>,
}

/// One vendor's raw path. Everything is called through
/// [`RawBackend`](super::RawBackend); [`submit`](Self::submit) and
/// [`host_io`](Self::host_io) run under its lock with the driver's mutable
/// queue state, the completion side ([`done`](Self::done),
/// [`wait`](Self::wait), [`elapsed`](Self::elapsed)) runs without it and
/// must be callable from any thread at any time.
///
/// What a driver promises:
/// - submissions to one timeline complete in submission order;
/// - the items of one [`Work::Launch`] run in order, with a barrier between
///   two;
/// - a submission starts only after every point of its `after` list.
pub(crate) trait Driver: Send + Sync + 'static {
    /// One allocation; returned to [`free`](Self::free), never dropped.
    type Mem: Send;
    /// Submission state, owned by the core's lock.
    type Queues: Send;

    fn info(&self) -> &Info;

    /// Allocates at least `bytes` bytes.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] when the device has no room; errors of the
    /// device pass through.
    fn alloc(&self, bytes: u64, kind: MemKind) -> Result<Self::Mem>;
    fn free(&self, mem: Self::Mem);
    /// Device address of the allocation.
    fn addr(&self, mem: &Self::Mem) -> u64;
    /// Usable bytes (as asked for, or more).
    fn size(&self, mem: &Self::Mem) -> u64;
    /// The CPU mapping, if there is one.
    fn cpu(&self, mem: &Self::Mem) -> Option<View>;

    /// Does the kernel binary export `symbol`?
    fn has_kernel(&self, symbol: &str) -> bool;

    /// Queues `work` on `timeline` after every point in `after` (points of
    /// other timelines that may not have completed yet); returns its value.
    ///
    /// # Errors
    ///
    /// Errors of the device; [`Error::DeviceLost`] once it died.
    fn submit(
        &self,
        q: &mut Self::Queues,
        timeline: u8,
        work: Work<'_>,
        after: &[Point],
    ) -> Result<u64>;

    /// Moves bytes between the host and `mem` at `offset` directly
    /// ([`Copies::HostIo`]); done when it returns.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] by default.
    fn host_io(
        &self,
        _q: &mut Self::Queues,
        _mem: &Self::Mem,
        _offset: u64,
        _io: HostIo<'_>,
    ) -> Result<()> {
        Err(Error::Unsupported("host transfers on this driver".into()))
    }

    /// Has `p` completed? Cheap, never blocks.
    fn done(&self, p: Point) -> bool;
    /// Blocks until `p` has completed.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], [`Error::DeviceLost`].
    fn wait(&self, p: Point, timeout: Duration) -> Result<()>;
    /// Device time from start to end of `p`, once completed.
    fn elapsed(&self, p: Point) -> Option<Duration>;
    /// Device time from the start of `first` to the end of `last`, both on
    /// one timeline (a transfer the core split into several submissions).
    fn elapsed_between(&self, first: Point, last: Point) -> Option<Duration> {
        (first == last).then(|| self.elapsed(last)).flatten()
    }

    /// Tears the queues down; everything submitted has completed or the
    /// device is lost.
    fn close(&self, q: Self::Queues);

    /// The allocation as a dma-buf.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] by default.
    #[cfg(target_os = "linux")]
    fn export(&self, _mem: &Self::Mem) -> Result<OwnedFd> {
        Err(Error::Unsupported(format!(
            "dma-buf export on {}",
            self.info().features.name
        )))
    }
    /// A dma-buf of `bytes` bytes as an allocation of this device.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] by default.
    #[cfg(target_os = "linux")]
    fn import(&self, _fd: BorrowedFd<'_>, _bytes: u64) -> Result<Self::Mem> {
        Err(Error::Unsupported(format!(
            "dma-buf import on {}",
            self.info().features.name
        )))
    }
    /// A `sync_file` that signals with `p`, for DRM drivers.
    #[cfg(target_os = "linux")]
    fn sync_file(&self, _p: Point) -> Option<OwnedFd> {
        None
    }
}
