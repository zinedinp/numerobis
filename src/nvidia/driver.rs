//! [`Driver`] over the raw RM path: VRAM buffers, pinned system memory for
//! staging, QMD launches of the shared Emulated kernels
//! (`kernels/bin/nvidia`).
//!
//! One timeline: every submission, on the compute or the copy channel,
//! waits for the one before (see [`queue`](super::queue)), so the core
//! never has to order the two channels.

use std::time::Duration;

use super::Tier as NvTier;
use super::gpu::{Alloc, Gpu, Mem};
use super::program::{Kernel, Program};
use super::qmd::{self, Qmd};
use super::queue::{Completion, Engine as Ch, Queues};
use super::sys::{
    ADA_COMPUTE_A, AMPERE_COMPUTE_B, AMPERE_DMA_COPY_B, ARCH_AD100, ARCH_GA100,
    NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS, NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI,
    NVC7C0_SEND_PCAS_A, NVC7C0_SEND_SIGNALING_PCAS2_B, PCAS_ACTION_INVALIDATE_SCHEDULE,
    SUBC_COMPUTE,
};
use crate::engine::{Access, DeviceClass, Engine, FeatureSet};
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;
use crate::runtime::os::Fd;
use crate::runtime::raw::driver::{Copies, Driver, Info, Item, MemKind, Point, Word, Work};
use crate::tiers::Tier;

static SM80: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_80-emulated.cubin");
static SM89: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_89-emulated.cubin");

/// Generic-address windows for shared and local memory (must not overlap allocations).
const SHARED_WINDOW: u64 = 0xfe00_0000;
const LOCAL_WINDOW: u64 = 0xff00_0000;
/// Local memory per thread reserved at setup.
const SLM_PER_THREAD: u64 = 0x200;
const BLOCK: u32 = 128;
const AMPERE_COMPUTE_A: u32 = 0xc6c0;
/// The one timeline.
const TIMELINE: u8 = 0;

/// CTAs for `items` work items.
fn grid(items: u32) -> u32 {
    items.div_ceil(BLOCK).max(1)
}

/// Compute class, kernel image and tier for an RM architecture.
fn select(arch: &NV2080_CTRL_MC_GET_ARCH_INFO_PARAMS) -> Option<(u32, &'static [u8], NvTier)> {
    match arch.architecture {
        ARCH_GA100 if arch.implementation == 0 => Some((AMPERE_COMPUTE_A, SM80, NvTier::Sm80)),
        ARCH_GA100 => Some((AMPERE_COMPUTE_B, SM80, NvTier::Sm80)),
        ARCH_AD100 => Some((ADA_COMPUTE_A, SM89, NvTier::Sm89)),
        _ => None,
    }
}

/// One NVIDIA GPU on the raw path.
pub(crate) struct NvDriver {
    info: Info,
    sass: u32,
    completion: Completion,
    program: Program,
    /// The kernel image in VRAM.
    code: Alloc,
    _local: Alloc,
    gpu: Gpu,
}

impl NvDriver {
    /// Opens GPU `gpu_id` behind `/dev/nvidia<minor>` (driver `version`),
    /// sets up its channels and uploads its Emulated kernels.
    ///
    /// # Errors
    ///
    /// [`Error::Os`] when a device node or RM call fails,
    /// [`Error::Unsupported`] for an architecture the raw path has no
    /// kernels for, [`Error::BadBinary`] for kernels that do not load or
    /// need more stack than reserved; errors while setting up the queues pass through.
    pub(crate) fn open(minor: u32, gpu_id: u32, version: &str) -> Result<(NvDriver, Queues)> {
        let gpu = Gpu::open(Fd::open("/dev/nvidiactl")?, minor, gpu_id)?;
        let (compute_class, image, tier) = select(&gpu.arch).ok_or_else(|| {
            Error::Unsupported(format!(
                "NVIDIA architecture {:#x} on the raw path",
                gpu.arch.architecture
            ))
        })?;
        let mut program = Program::parse(image)?;
        if u64::from(program.stack) > SLM_PER_THREAD {
            return Err(Error::BadBinary(format!(
                "kernels need {} bytes of stack",
                program.stack
            )));
        }
        let mut q = Queues::new(&gpu, compute_class, AMPERE_DMA_COPY_B)?;

        let gr = gpu.gr;
        let per_tpc = ((SLM_PER_THREAD * 32).next_multiple_of(0x200)
            * u64::from(gr.max_warps_per_sm.max(1))
            * u64::from(gr.sm_per_tpc.max(1)))
        .next_multiple_of(0x8000);
        let local_size = (per_tpc * u64::from(gr.tpc_per_gpc.max(1)) * u64::from(gr.gpcs.max(1)))
            .next_multiple_of(0x20000);
        let local = gpu.alloc(local_size, Mem::Vram)?;
        q.init(
            compute_class,
            AMPERE_DMA_COPY_B,
            (local.va, per_tpc),
            (SHARED_WINDOW, LOCAL_WINDOW),
        )?;

        // Kernel image: VRAM, uploaded once through staging, with the
        // constant banks 2 moved to aligned offsets.
        let image = &program.device_image(image)?[..];
        let code = gpu.alloc(image.len() as u64, Mem::Vram)?;
        let staging = gpu.alloc(image.len() as u64, Mem::Sys)?;
        staging.cpu().write_bytes(0, image);
        let v = q.submit(Ch::Copy, |p| {
            Queues::copy(p, code.va, staging.va, image.len() as u64);
            Ok(())
        })?;
        q.completion().wait(v, Duration::from_secs(10))?;
        gpu.free(staging);

        let sv = gr.sm_version;
        let sass = (((sv >> 8) & 0xf) << 4) | (sv & 0xf);
        let info = Info {
            features: FeatureSet {
                name: gpu.name.clone(),
                class: DeviceClass::Gpu,
                driver: format!("nvidia {version} (raw RM)"),
                engines: vec![(Engine::Matrix, Access::Raw), (Engine::Copy, Access::Raw)],
                tiers: vec![Tier::Emulated, Tier::Nvidia(tier)],
            },
            timelines: 1,
            compute: TIMELINE,
            copies: Copies::Engine(TIMELINE),
            pci: gpu.pci,
        };
        let driver = NvDriver {
            info,
            sass,
            completion: q.completion(),
            program,
            code,
            _local: local,
            gpu,
        };
        Ok((driver, q))
    }

    fn qmd(&self, k: &Kernel, cbuf0: u64, items: u32) -> Qmd {
        let image = self.code.va;
        let mut q = Qmd::default();
        let prog = image + k.text.0;
        let shared = (0x400 + k.shared).next_multiple_of(128);
        // SM config in 4 KiB units + 1, smallest of 32/64/100 KiB that fits.
        let cfg = [32u32, 64, 100]
            .into_iter()
            .map(|c| c * 1024)
            .find(|&c| c >= shared)
            .unwrap_or(100 * 1024)
            / 4096
            + 1;
        q.set(qmd::QMD_GROUP_ID, 0x3f);
        q.set(qmd::SM_GLOBAL_CACHING_ENABLE, 1);
        q.set(qmd::INVALIDATE_TEXTURE_HEADER_CACHE, 1);
        q.set(qmd::INVALIDATE_TEXTURE_SAMPLER_CACHE, 1);
        q.set(qmd::INVALIDATE_TEXTURE_DATA_CACHE, 1);
        q.set(qmd::INVALIDATE_SHADER_DATA_CACHE, 1);
        q.set(qmd::API_VISIBLE_CALL_LIMIT, 1);
        q.set(qmd::SAMPLER_INDEX, 1);
        q.set(
            qmd::CWD_MEMBAR_TYPE,
            u64::from(qmd::CWD_MEMBAR_L1_SYSMEMBAR),
        );
        q.set(qmd::QMD_MAJOR_VERSION, 3);
        q.set(qmd::QMD_VERSION, 0);
        q.set(qmd::SHARED_MEMORY_SIZE, u64::from(shared));
        q.set(qmd::MIN_SM_CONFIG_SHARED_MEM_SIZE, u64::from(cfg));
        q.set(qmd::TARGET_SM_CONFIG_SHARED_MEM_SIZE, u64::from(cfg));
        q.set(qmd::MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a);
        q.set(qmd::REGISTER_COUNT_V, u64::from(k.registers));
        q.set(qmd::BARRIER_COUNT, 1);
        q.set(qmd::SHADER_LOCAL_MEMORY_HIGH_SIZE, SLM_PER_THREAD);
        q.set(qmd::PROGRAM_ADDRESS_LOWER, prog & 0xffff_ffff);
        q.set(qmd::PROGRAM_ADDRESS_UPPER, prog >> 32);
        q.set(
            qmd::PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED,
            (prog >> 8) & 0xffff_ffff,
        );
        q.set(qmd::PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, prog >> 40);
        q.set(qmd::PROGRAM_PREFETCH_SIZE, (k.text.1 >> 8).min(0x1ff));
        q.set(qmd::SASS_VERSION, u64::from(self.sass));
        q.set(qmd::CTA_RASTER_WIDTH, u64::from(grid(items)));
        q.set(qmd::CTA_RASTER_HEIGHT, 1);
        q.set(qmd::CTA_RASTER_DEPTH, 1);
        q.set(qmd::CTA_THREAD_DIMENSION0, u64::from(BLOCK));
        q.set(qmd::CTA_THREAD_DIMENSION1, 1);
        q.set(qmd::CTA_THREAD_DIMENSION2, 1);
        q.constant_buffer(0, cbuf0, k.cbuf0_size);
        if let Some((off, size)) = k.cbuf2 {
            q.constant_buffer(2, image + off, size);
        }
        q
    }

    /// Constant bank 0: driver area (launch dimensions, windows, stack top)
    /// plus the kernel parameters.
    fn cbuf0(k: &Kernel, item: &Item) -> Result<Vec<u8>> {
        if item.words.len() != k.param_offsets.len() {
            return Err(Error::InvalidArgument(format!(
                "{}: {} args for {} parameters",
                k.name,
                item.words.len(),
                k.param_offsets.len()
            )));
        }
        let mut c = vec![0u8; k.cbuf0_size as usize];
        // ntid.{x,y,z} at 0x0 and nctaid.{x,y,z} at 0xc: SASS reads them from here.
        for (i, v) in [BLOCK, 1, 1, grid(item.items), 1, 1]
            .into_iter()
            .enumerate()
        {
            c[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        c[0x18..0x20].copy_from_slice(&SHARED_WINDOW.to_le_bytes());
        c[0x20..0x28].copy_from_slice(&LOCAL_WINDOW.to_le_bytes());
        c[0x28..0x30].copy_from_slice(&0x00ff_fdc0_u64.to_le_bytes());
        for (w, &off) in item.words.iter().zip(&k.param_offsets) {
            let at = (k.params.0 + off) as usize;
            let bytes: &[u8] = match w {
                Word::Buf { addr, .. } => &addr.to_le_bytes(),
                Word::B32(v) => &v.to_le_bytes(),
            };
            c.get_mut(at..at + bytes.len())
                .ok_or_else(|| Error::BadBinary(format!("{}: parameter outside bank 0", k.name)))?
                .copy_from_slice(bytes);
        }
        Ok(c)
    }
}

impl Driver for NvDriver {
    type Mem = Alloc;
    type Queues = Queues;

    fn info(&self) -> &Info {
        &self.info
    }

    fn alloc(&self, bytes: u64, kind: MemKind) -> Result<Alloc> {
        self.gpu.alloc(
            bytes,
            match kind {
                MemKind::Device => Mem::Vram,
                MemKind::Staging => Mem::Sys,
            },
        )
    }

    fn free(&self, mem: Alloc) {
        self.gpu.free(mem);
    }

    fn addr(&self, mem: &Alloc) -> u64 {
        mem.va
    }

    fn size(&self, mem: &Alloc) -> u64 {
        mem.size
    }

    fn cpu(&self, mem: &Alloc) -> Option<View> {
        (mem.kind != Mem::Vram).then(|| mem.cpu())
    }

    fn has_kernel(&self, symbol: &str) -> bool {
        self.program.kernel(symbol).is_some()
    }

    fn submit(&self, q: &mut Queues, _: u8, work: Work<'_>, _: &[Point]) -> Result<u64> {
        match work {
            Work::Nop => q.submit(Ch::Compute, |_| Ok(())),
            Work::Copy(regions) => q.submit(Ch::Copy, |p| {
                for r in regions {
                    Queues::copy(p, r.dst, r.src, r.bytes);
                }
                Ok(())
            }),
            Work::Launch(items) => {
                // Every launch's data first, then the push buffer.
                let mut prepared = Vec::with_capacity(items.len());
                for item in items {
                    let k = self.program.kernel(item.symbol).ok_or_else(|| {
                        Error::BadBinary(format!("missing kernel {}", item.symbol))
                    })?;
                    prepared.push((k, Self::cbuf0(k, item)?, item.items));
                }
                q.submit(Ch::Compute, |p| {
                    for (i, (k, c, items)) in prepared.iter().enumerate() {
                        if i > 0 {
                            p.barrier();
                        }
                        let cb = p.data(c, 256)?;
                        let qmd = self.qmd(k, cb, *items);
                        let qa = p.data(&qmd.to_bytes(), 256)?;
                        p.method(
                            SUBC_COMPUTE,
                            NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI,
                            &[(1 << 12) | (1 << 4) | 1],
                        );
                        p.method(SUBC_COMPUTE, NVC7C0_SEND_PCAS_A, &[(qa >> 8) as u32]);
                        p.method(
                            SUBC_COMPUTE,
                            NVC7C0_SEND_SIGNALING_PCAS2_B,
                            &[PCAS_ACTION_INVALIDATE_SCHEDULE],
                        );
                    }
                    Ok(())
                })
            }
        }
    }

    fn done(&self, p: Point) -> bool {
        self.completion.completed() >= p.value
    }

    fn wait(&self, p: Point, timeout: Duration) -> Result<()> {
        self.completion.wait(p.value, timeout)
    }

    fn elapsed(&self, p: Point) -> Option<Duration> {
        self.elapsed_between(p, p)
    }

    fn elapsed_between(&self, first: Point, last: Point) -> Option<Duration> {
        let (a, _) = self.completion.timestamps(first.value)?;
        let (_, b) = self.completion.timestamps(last.value)?;
        Some(Duration::from_nanos(b.saturating_sub(a)))
    }

    fn close(&self, _: Queues) {
        // RM releases the channels with the client, when `gpu` drops.
    }
}
