//! What an operating system gives the OS-neutral Intel driver: memory at
//! fixed GPU virtual addresses, batch submission on an engine, completion.
//!
//! The driver (`intel::driver`) owns everything above that: the kernel
//! program, the batch, indirect and instruction arenas, the encoding. Each
//! OS brings one `Transport`: `xe` on Linux (`intel::xe`), WDDM on Windows
//! (`intel::wddm`, later). Both place every allocation at a VA the driver
//! chooses inside [`TransportInfo::va`], so the 32-bit offsets of
//! `STATE_BASE_ADDRESS` work the same on both.

use std::ops::Range;
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::time::Duration;

use crate::pci::PciAddress;
#[cfg_attr(
    not(target_os = "linux"),
    allow(unused_imports, reason = "the Linux-only defaults return `Error`")
)]
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;

/// The engine a batch runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Engine {
    /// The compute engine (CCS); on parts without one (Xe-LP) the render
    /// engine in GPGPU mode ([`TransportInfo::render_compute`]).
    Compute,
    /// The blitter (BCS).
    Copy,
}

/// Where an allocation lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    /// Device memory (VRAM); system memory on integrated parts.
    Device,
    /// System memory, CPU-cached and coherent with the GPU.
    System,
}

/// A graphics IP version (`GMD_ID` on Xe-LPG and later; derived from the
/// device id before that): 12.0 is Xe-LP, 12.55 DG2, 12.70/12.71/12.74
/// Meteor/Arrow Lake, 20.01 Battlemage, 20.04 Lunar Lake, 30.x Xe3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Ip {
    pub(crate) major: u16,
    pub(crate) minor: u16,
    pub(crate) revision: u16,
}

/// What the transport found out about the device.
#[derive(Debug, Clone)]
pub(crate) struct TransportInfo {
    /// Marketing or driver name of the device.
    pub(crate) name: String,
    /// Driver and version, for [`FeatureSet::driver`](crate::engine::FeatureSet).
    pub(crate) driver: String,
    pub(crate) device_id: u16,
    pub(crate) revision: u16,
    pub(crate) ip: Ip,
    /// The command streamer timestamp's frequency (`PIPE_CONTROL` timestamps).
    pub(crate) timestamp_hz: u64,
    /// Where the driver may place allocations; starts 4 GiB aligned and
    /// spans at least 4 GiB.
    pub(crate) va: Range<u64>,
    /// Size and VA alignment every allocation is rounded to.
    pub(crate) va_align: u64,
    /// Bytes of device-local memory; 0 on integrated parts.
    pub(crate) vram: u64,
    /// Execution units of the compute engine's GT; 0 where the OS does not
    /// say (the driver then refuses: the walker's thread limit needs it).
    pub(crate) eus: u32,
    /// Is there a copy engine ([`Engine::Copy`])?
    pub(crate) copy_engine: bool,
    /// [`Engine::Compute`] is the render engine (needs `PIPELINE_SELECT`).
    pub(crate) render_compute: bool,
    pub(crate) pci: Option<PciAddress>,
}

/// One OS's way to the device. Allocation and [`submit`](Self::submit) are
/// called under the raw core's lock; [`done`](Self::done) and
/// [`wait`](Self::wait) from any thread at any time.
///
/// Promises: submissions to one engine complete in order; a submission
/// starts only after every point of its `after` list.
pub(crate) trait Transport: Send + Sync + 'static {
    /// One buffer object, bound at its VA until [`free`](Self::free).
    type Bo: Send;

    fn info(&self) -> &TransportInfo;

    /// `bytes` (a multiple of [`TransportInfo::va_align`]) at `va`, bound
    /// and resident when this returns; CPU-mapped if `cpu`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`]; errors of the device pass through.
    fn alloc(&self, bytes: u64, place: Place, va: u64, cpu: bool) -> Result<Self::Bo>;
    /// Unbinds and releases; nothing in flight uses it any more.
    fn free(&self, bo: Self::Bo);
    /// The CPU mapping of an allocation made with `cpu`.
    fn cpu(&self, bo: &Self::Bo) -> Option<View>;

    /// Runs the batch at `batch_va` (`len` bytes, ending in
    /// `MI_BATCH_BUFFER_END`) on `engine` after every `(engine, value)` of
    /// `after`; returns its value on `engine`, counting up from 1.
    ///
    /// # Errors
    ///
    /// Errors of the device; [`Error::DeviceLost`] once it died.
    fn submit(
        &self,
        engine: Engine,
        batch_va: u64,
        len: u32,
        after: &[(Engine, u64)],
    ) -> Result<u64>;
    /// Has `value` on `engine` completed? Never blocks.
    fn done(&self, engine: Engine, value: u64) -> bool;
    /// Blocks until `value` on `engine` has completed.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], [`Error::DeviceLost`].
    fn wait(&self, engine: Engine, value: u64, timeout: Duration) -> Result<()>;
    /// Tears down; everything submitted has completed or the device is lost.
    fn close(&self);

    /// The allocation as a dma-buf.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] by default.
    #[cfg(target_os = "linux")]
    fn export(&self, _bo: &Self::Bo) -> Result<OwnedFd> {
        Err(Error::Unsupported(
            "dma-buf export on this transport".into(),
        ))
    }
    /// A `sync_file` that signals with `value` on `engine`.
    #[cfg(target_os = "linux")]
    fn sync_file(&self, _engine: Engine, _value: u64) -> Option<OwnedFd> {
        None
    }
}
