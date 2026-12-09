//! [`Driver`] over the CUDA Driver API: `cuMemAlloc` buffers, pinned
//! host memory for staging, `cuLaunchKernel` launches of the shared
//! Emulated kernels on one stream. Like the raw NVIDIA path: blocks of
//! [`BLOCK`] threads, one timeline for copies and kernels alike.

use core::ffi::c_void;
use core::ptr;
use std::sync::Arc;
use std::time::Duration;

use super::calls::Handle;
use super::context::{Context, check};
use super::device::CudaDevice;
use super::memory::{self, Mem};
use super::module::{Image, Module};
use super::probe::CudaVersion;
use super::timeline::{Submissions, Timeline};
use crate::engine::{Access, Comfort, DeviceClass, Engine, FeatureSet};
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;
use crate::runtime::raw::driver::{Copies, Driver, Info, Item, MemKind, Point, Word, Work};
use crate::tiers::Tier;

const BLOCK: u32 = 128;
/// The one timeline.
const TIMELINE: u8 = 0;

/// Blocks for `items` work items.
fn grid(items: u32) -> u32 {
    items.div_ceil(BLOCK).max(1)
}

/// One CUDA device under the raw core.
pub(crate) struct CudaDriver {
    info: Info,
    timeline: Timeline,
    module: Module,
    ctx: Arc<Context>,
}

impl CudaDriver {
    /// Retains `device`'s primary context, loads the kernels for it (the
    /// cubin of its capability, else the PTX) and makes its stream.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] below compute capability 7.5 or without the
    /// backend's calls; [`Error::BadBinary`] when the kernels do not load;
    /// failing calls as [`check`] maps them.
    pub(crate) fn open(
        device: &CudaDevice,
        version: CudaVersion,
    ) -> Result<(CudaDriver, Submissions)> {
        let image = Image::for_device(device.compute).ok_or_else(|| {
            Error::Unsupported(format!("CUDA kernels on sm_{}", device.compute.sm()))
        })?;
        Self::open_with(device, version, image)
    }

    /// As [`open`](Self::open), from `image`.
    ///
    /// # Errors
    ///
    /// As [`open`](Self::open).
    pub(crate) fn open_with(
        device: &CudaDevice,
        version: CudaVersion,
        image: Image,
    ) -> Result<(CudaDriver, Submissions)> {
        let ctx = Arc::new(Context::retain(device.ordinal)?);
        let module = Module::load(ctx.clone(), image)?;
        let (timeline, q) = Timeline::new(ctx.clone())?;
        let mut tiers = vec![Tier::Emulated];
        tiers.extend(device.compute.tier().map(Tier::Nvidia));
        let cuda = Access::Comfort(Comfort::Cuda);
        let info = Info {
            features: FeatureSet {
                name: device.name.clone(),
                class: DeviceClass::Gpu,
                driver: format!("CUDA {version} ({image:?} kernels)"),
                engines: vec![(Engine::Matrix, cuda), (Engine::Copy, cuda)],
                tiers,
            },
            timelines: 1,
            compute: TIMELINE,
            copies: Copies::Engine(TIMELINE),
            pci: device.pci,
        };
        let driver = CudaDriver {
            info,
            timeline,
            module,
            ctx,
        };
        Ok((driver, q))
    }

    /// Queues the launches of `items` on the stream, in order.
    fn launch(&self, items: &[Item]) -> Result<()> {
        let mut functions = Vec::with_capacity(items.len());
        for item in items {
            let f = self
                .module
                .function(item.symbol)?
                .ok_or_else(|| Error::BadBinary(format!("missing kernel {}", item.symbol)))?;
            f.takes(item.symbol, &item.words)?;
            functions.push(f.handle);
        }
        for (item, f) in items.iter().zip(functions) {
            self.launch_one(f, item)?;
        }
        Ok(())
    }

    fn launch_one(&self, f: Handle, item: &Item) -> Result<()> {
        // Every parameter's bytes start at its own `u64`: an address, or a
        // 32-bit value in the low half (little-endian), which is all the
        // driver reads of it.
        let mut values: Vec<u64> = item
            .words
            .iter()
            .map(|w| match *w {
                Word::Buf { addr, .. } => addr,
                Word::B32(v) => u64::from(v),
            })
            .collect();
        let mut params: Vec<*mut c_void> =
            values.iter_mut().map(|v| ptr::from_mut(v).cast()).collect();
        // SAFETY: a function of the loaded module, the timeline's stream,
        // one pointer per parameter to storage that outlives the call
        // (the driver copies the values before it returns).
        check(unsafe {
            (self.ctx.run().launch_kernel)(
                f,
                grid(item.items),
                1,
                1,
                BLOCK,
                1,
                1,
                0,
                self.timeline.stream(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }

    /// Queues the copies of `regions` on the stream.
    fn copy(&self, regions: &[crate::runtime::raw::driver::Region]) -> Result<()> {
        for r in regions {
            let len = usize::try_from(r.bytes)
                .map_err(|_| Error::InvalidArgument(format!("copy of {} bytes", r.bytes)))?;
            // SAFETY: device addresses of this context (memory or mapped
            // host pages) the core checked, the timeline's stream.
            check(unsafe {
                (self.ctx.run().memcpy_async)(r.dst, r.src, len, self.timeline.stream())
            })?;
        }
        Ok(())
    }
}

impl Driver for CudaDriver {
    type Mem = Mem;
    type Queues = Submissions;

    fn info(&self) -> &Info {
        &self.info
    }

    fn alloc(&self, bytes: u64, kind: MemKind) -> Result<Mem> {
        match kind {
            MemKind::Device => memory::device(&self.ctx, bytes),
            MemKind::Staging => memory::staging(&self.ctx, bytes),
        }
    }

    fn free(&self, mem: Mem) {
        memory::free(&self.ctx, &mem);
    }

    fn addr(&self, mem: &Mem) -> u64 {
        mem.addr
    }

    fn size(&self, mem: &Mem) -> u64 {
        mem.size
    }

    fn cpu(&self, mem: &Mem) -> Option<View> {
        mem.cpu()
    }

    fn has_kernel(&self, symbol: &str) -> bool {
        matches!(self.module.function(symbol), Ok(Some(_)))
    }

    fn submit(&self, q: &mut Submissions, _: u8, work: Work<'_>, _: &[Point]) -> Result<u64> {
        // One stream: everything submitted before has run when this starts.
        self.timeline.submit(q, || match work {
            Work::Nop => Ok(()),
            Work::Copy(regions) => self.copy(regions),
            Work::Launch(items) => self.launch(items),
        })
    }

    fn done(&self, p: Point) -> bool {
        // A lost context ends everything; `wait` says why.
        self.timeline.ended(p.value).unwrap_or(true)
    }

    fn wait(&self, p: Point, timeout: Duration) -> Result<()> {
        self.timeline.wait(p.value, timeout)
    }

    fn elapsed(&self, p: Point) -> Option<Duration> {
        self.timeline.between(p.value, p.value)
    }

    fn elapsed_between(&self, first: Point, last: Point) -> Option<Duration> {
        self.timeline.between(first.value, last.value)
    }

    fn close(&self, _: Submissions) {
        self.timeline.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_cover_every_item() {
        assert_eq!(grid(1), 1);
        assert_eq!(grid(128), 1);
        assert_eq!(grid(129), 2);
        assert_eq!(grid(1 << 20), 8192);
    }
}
