//! [`Driver`] over KFD: buffers the CPU and GPU share an address for, the
//! AQL compute queue (timeline 0) for the shared Emulated kernels, and the
//! SDMA engine (timeline 1) for copies, or the CPU.
//!
//! Order between the two engines is the core's (`after` points); here it
//! becomes a GPU-side wait: an AQL barrier packet on the SDMA signal before
//! a launch, a `POLL_REGMEM` on the AQL signal before a copy. The signal
//! slots of both engines are reused only after the other engine's waiter
//! ran ([`signals`](super::signals)).

use std::collections::VecDeque;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use super::Tier as AmdTier;
use super::backend::CopyEngine;
use super::kfd::{self, Bo, Gpu, Kind, Node};
use super::program::{Program, Word as Karg};
use super::queue::{Launch, Queue};
use super::sdma::{self, Route, Sdma};
use super::signals::Progress;
use crate::engine::{Access, DeviceClass, Engine, FeatureSet};
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;
use crate::runtime::raw::driver::{Copies, Driver, Info, MemKind, Point, Word, Work};
use crate::runtime::raw::poll::poll_until;
use crate::tiers::Tier;

/// Work-group size of every launch (the shared kernels allow 256).
const GROUP: u16 = 256;
/// How long the queues get to show they run when the backend opens.
const SELF_TEST: Duration = Duration::from_secs(2);
/// Waits for a ring or signal slot inside a submission.
const SLOT_WAIT: Duration = Duration::from_secs(10);
const COMPUTE: u8 = 0;
const COPY: u8 = 1;
/// SDMA spans kept for timing (first fence of a multi-submission copy).
const SPANS: usize = 256;

/// Before the compute queue arms its next signal: the copy that waits on
/// that slot's previous fence must have run.
pub(super) fn compute_slot_free(q: &Queue, sdma: Option<&mut Sdma>) -> Result<()> {
    let c = q.signals.next_consumer();
    match sdma {
        Some(e) if c != 0 => e.wait(c, SLOT_WAIT),
        _ => Ok(()),
    }
}

/// Queues `copies` on the SDMA engine after compute fence `after`.
pub(super) fn sdma_copy(
    q: &mut Queue,
    e: &mut Sdma,
    after: u64,
    copies: &[sdma::Copy],
) -> Result<u64> {
    let wait = (!q.done(after)).then(|| q.signals.value_address(after));
    let first = e.last() + 1;
    let f = e.copy(wait, copies, |c| {
        if c == 0 { Ok(()) } else { q.wait(c, SLOT_WAIT) }
    })?;
    if wait.is_some() {
        q.signals.add_consumer(after, first);
    }
    Ok(f)
}

/// Opens the SDMA engine by `route` and checks it copies.
pub(super) fn open_sdma(gpu: &Gpu, route: Route) -> Result<Sdma> {
    let mut e = Sdma::new(gpu, route)?;
    let probe = gpu.alloc(4096, Kind::Gtt)?;
    let cpu = probe.cpu().expect("GTT is CPU-mapped");
    cpu.write_bytes(0, &[0x5a; 64]);
    cpu.write_bytes(64, &[0; 64]);
    let copied = e
        .copy(
            None,
            &[sdma::Copy {
                dst: probe.va + 64,
                src: probe.va,
                bytes: 64,
            }],
            |_| Ok(()),
        )
        .and_then(|f| e.wait(f, SELF_TEST));
    let mut back = [0u8; 64];
    cpu.read_bytes(64, &mut back);
    gpu.free(probe);
    match copied {
        Ok(()) if back == [0x5a; 64] => Ok(e),
        r => {
            e.close(gpu);
            Err(match r {
                Err(Error::Timeout(_)) => Error::Unsupported(format!(
                    "the SDMA engine ({route:?}) does not run (a copy never completed)"
                )),
                Err(e) => e,
                Ok(()) => {
                    Error::Unsupported(format!("the SDMA engine ({route:?}) copied wrong bytes"))
                }
            })
        }
    }
}

/// The queues the core's lock owns.
pub(crate) struct AmdQueues {
    q: Queue,
    sdma: Option<Sdma>,
}

/// One AMD GPU on the raw KFD path.
pub(crate) struct AmdDriver {
    info: Info,
    copies: CopyEngine,
    program: Program,
    code: Option<Bo>,
    /// GPU timestamp ticks per nanosecond.
    tick_ns: Option<f64>,
    compute: Progress,
    copy: Option<Progress>,
    /// Multi-submission SDMA copies: (last fence, first fence).
    spans: Mutex<VecDeque<(u64, u64)>>,
    gpu: Gpu,
}

/// The copy engine `wanted`, or SDMA with the CPU as fallback (and why).
fn copy_engine(
    gpu: &Gpu,
    wanted: Option<CopyEngine>,
) -> Result<(CopyEngine, Option<Sdma>, String)> {
    let route = |e| match e {
        CopyEngine::Sdma => Some(Route::Kfd),
        CopyEngine::DriverSdma => Some(Route::Drm),
        CopyEngine::Cpu => None,
    };
    Ok(match wanted {
        Some(wanted) => match route(wanted) {
            None => (wanted, None, String::new()),
            Some(r) => (wanted, Some(open_sdma(gpu, r)?), String::new()),
        },
        None => match open_sdma(gpu, Route::Kfd) {
            Ok(s) => (CopyEngine::Sdma, Some(s), String::new()),
            Err(err) => (CopyEngine::Cpu, None, format!(", SDMA: {err}")),
        },
    })
}

pub(super) fn name(node: &Node) -> String {
    let gpu = crate::pci::Gpu::from_pci(node.vendor_id, node.device_id);
    match gpu.architecture.name() {
        Some(arch) => format!("AMD {arch} {} ({})", node.gfx(), node.name),
        None => format!("AMD {} ({})", node.gfx(), node.name),
    }
}

impl AmdDriver {
    /// Opens the GPU of topology node `node`, copying with `engine`, or
    /// (`None`) with the SDMA user queue where it runs and the CPU where
    /// not (the reason goes into the driver string).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a GPU without a built code object or
    /// queues that don't run, [`Error::BadBinary`] for kernels that need
    /// scratch; errors of KFD and DRM pass through.
    pub(crate) fn open(node: Node, engine: Option<CopyEngine>) -> Result<(AmdDriver, AmdQueues)> {
        let (image, tier) = super::backend::select(node.gfx_target_version)
            .ok_or_else(|| Error::Unsupported(format!("{} on the raw AMD path", node.gfx())))?;
        let program = Program::parse(image)?;
        if let Some(k) = program
            .kernels
            .iter()
            .find(|k| k.private_segment > 0 || k.dynamic_stack)
        {
            return Err(Error::BadBinary(format!(
                "{} needs scratch memory, which the raw queue has none of",
                k.name
            )));
        }
        let display = name(&node);
        let gpu = Gpu::open(node)?;
        let code = gpu.alloc(program.image.len() as u64, Kind::Code)?;
        // Code memory is CPU-mapped (`Kind::Code`).
        if let Some(cpu) = code.cpu() {
            cpu.write_bytes(0, &program.image);
        }
        let mut q = match Queue::new(&gpu) {
            Ok(q) => q,
            Err(e) => {
                gpu.free(code);
                return Err(e);
            }
        };
        // A packet that runs nothing: does the queue run at all?
        let ran = q.barrier(&[]).and_then(|f| q.wait(f, SELF_TEST));
        if let Err(e) = ran {
            q.close(&gpu);
            gpu.free(code);
            return Err(match e {
                Error::Timeout(_) => Error::Unsupported(
                    "the AQL queue does not run (a barrier packet never completed)".into(),
                ),
                e => e,
            });
        }

        let (copies, sdma, fallback) = match copy_engine(&gpu, engine) {
            Ok(c) => c,
            Err(err) => {
                q.close(&gpu);
                gpu.free(code);
                return Err(err);
            }
        };

        let (major, minor) = gpu.version;
        let tick_ns = gpu.timestamp_frequency().map(|hz| hz / 1e9);
        let mut engines = Vec::new();
        if tier.is_some() {
            engines.push((Engine::Matrix, Access::Raw));
        }
        engines.push((Engine::Vector, Access::Raw));
        if sdma.is_some() {
            engines.push((Engine::Copy, Access::Raw));
        }
        let info = Info {
            features: FeatureSet {
                name: display,
                class: DeviceClass::Gpu,
                driver: format!(
                    "amdgpu KFD {major}.{minor} (raw AQL, copies: {}{fallback})",
                    copies.name()
                ),
                engines,
                tiers: std::iter::once(Tier::Emulated)
                    .chain(tier.map(|t: AmdTier| Tier::Amd(t)))
                    .collect(),
            },
            timelines: if sdma.is_some() { 2 } else { 1 },
            compute: COMPUTE,
            copies: if sdma.is_some() {
                Copies::Engine(COPY)
            } else {
                Copies::Cpu
            },
            pci: gpu.node.pci(),
        };
        let driver = AmdDriver {
            info,
            copies,
            program,
            code: Some(code),
            tick_ns,
            compute: q.signals.progress(),
            copy: sdma.as_ref().map(|e| e.signals.progress()),
            spans: Mutex::new(VecDeque::new()),
            gpu,
        };
        Ok((driver, AmdQueues { q, sdma }))
    }

    /// How this driver copies.
    pub(crate) fn copy_engine(&self) -> CopyEngine {
        self.copies
    }

    fn progress(&self, timeline: u8) -> Option<&Progress> {
        match timeline {
            COMPUTE => Some(&self.compute),
            COPY => self.copy.as_ref(),
            _ => None,
        }
    }

    fn launch(
        &self,
        aq: &mut AmdQueues,
        items: &[crate::runtime::raw::driver::Item],
    ) -> Result<u64> {
        let code = self.code.as_ref().ok_or(Error::DeviceLost)?.va;
        // Kernel arguments are all built before anything is queued.
        let mut prepared = Vec::with_capacity(items.len());
        for item in items {
            let k = self
                .program
                .kernel(item.symbol)
                .ok_or_else(|| Error::BadBinary(format!("missing kernel {}", item.symbol)))?;
            let group = GROUP.min(u16::try_from(k.max_workgroup).unwrap_or(GROUP));
            let grid = item
                .items
                .checked_next_multiple_of(u32::from(group))
                .ok_or_else(|| Error::InvalidArgument("grid too large".into()))?;
            let words: Vec<Karg> = item
                .words
                .iter()
                .map(|w| match *w {
                    Word::Buf { addr, .. } => Karg::Ptr(addr),
                    Word::B32(v) => Karg::B32(v),
                })
                .collect();
            let kernargs = k.kernargs(&words, grid, group)?;
            prepared.push((code + k.descriptor, kernargs, grid, group, k.group_segment));
        }
        let AmdQueues { q, sdma } = aq;
        let mut last = q.last();
        for (descriptor, kernargs, grid, group, lds) in &prepared {
            compute_slot_free(q, sdma.as_mut())?;
            last = q.dispatch(&Launch {
                descriptor: *descriptor,
                kernargs,
                grid: *grid,
                group: *group,
                lds: *lds,
            })?;
        }
        Ok(last)
    }

    fn ticks(&self, (a, b): (u64, u64)) -> Option<Duration> {
        let per_ns = self.tick_ns?;
        (a != 0 && b >= a).then(|| Duration::from_nanos(((b - a) as f64 / per_ns) as u64))
    }
}

impl Driver for AmdDriver {
    type Mem = Bo;
    type Queues = AmdQueues;

    fn info(&self) -> &Info {
        &self.info
    }

    fn alloc(&self, bytes: u64, kind: MemKind) -> Result<Bo> {
        if kind == MemKind::Staging {
            return self.gpu.alloc(bytes, Kind::Staging);
        }
        // Device memory the CPU can map, else (with SDMA, which reaches all
        // of it: a discrete card with a small BAR) device memory it can't,
        // else system memory.
        let sdma = self.copy.is_some();
        let mut bo = self.gpu.alloc(bytes, Kind::Vram);
        if sdma && matches!(bo, Err(Error::OutOfMemory { .. })) {
            bo = self.gpu.alloc(bytes, Kind::VramPrivate);
        }
        match bo {
            Err(Error::OutOfMemory { .. }) => self.gpu.alloc(bytes, Kind::Gtt),
            r => r,
        }
    }

    fn free(&self, mem: Bo) {
        self.gpu.free(mem);
    }

    fn addr(&self, mem: &Bo) -> u64 {
        mem.va
    }

    fn size(&self, mem: &Bo) -> u64 {
        mem.size
    }

    fn cpu(&self, mem: &Bo) -> Option<View> {
        mem.cpu()
    }

    fn has_kernel(&self, symbol: &str) -> bool {
        self.program.kernel(symbol).is_some()
    }

    fn submit(&self, aq: &mut AmdQueues, t: u8, work: Work<'_>, after: &[Point]) -> Result<u64> {
        let other = |tl: u8| after.iter().find(|p| p.timeline == tl).map(|p| p.value);
        match t {
            COMPUTE => {
                // The copies into or out of these buffers first, on the GPU.
                if let Some(copied) = other(COPY) {
                    let AmdQueues { q, sdma } = aq;
                    let e = sdma.as_mut().ok_or(Error::DeviceLost)?;
                    if !e.done(copied) {
                        compute_slot_free(q, Some(e))?;
                        let address = e.signals.address(copied);
                        let f = q.barrier(&[address])?;
                        e.signals.add_consumer(copied, f);
                        if matches!(work, Work::Nop) {
                            return Ok(f);
                        }
                    }
                }
                match work {
                    Work::Nop => {
                        let AmdQueues { q, sdma } = aq;
                        compute_slot_free(q, sdma.as_mut())?;
                        q.barrier(&[])
                    }
                    Work::Launch(items) => self.launch(aq, items),
                    Work::Copy(_) => Err(Error::InvalidArgument(
                        "copies on the compute timeline".into(),
                    )),
                }
            }
            COPY => {
                let AmdQueues { q, sdma } = aq;
                let e = sdma.as_mut().ok_or(Error::DeviceLost)?;
                let copies: Vec<sdma::Copy> = match work {
                    // An SDMA submission without copies still signals.
                    Work::Nop => Vec::new(),
                    Work::Copy(regions) => regions
                        .iter()
                        .map(|r| sdma::Copy {
                            dst: r.dst,
                            src: r.src,
                            bytes: r.bytes,
                        })
                        .collect(),
                    Work::Launch(_) => {
                        return Err(Error::InvalidArgument(
                            "launches on the copy timeline".into(),
                        ));
                    }
                };
                let first = e.last() + 1;
                let f = sdma_copy(q, e, other(COMPUTE).unwrap_or(0), &copies)?;
                if f != first {
                    let mut spans = self.spans.lock().unwrap_or_else(PoisonError::into_inner);
                    if spans.len() == SPANS {
                        spans.pop_front();
                    }
                    spans.push_back((f, first));
                }
                Ok(f)
            }
            _ => Err(Error::InvalidArgument(format!("timeline {t}"))),
        }
    }

    fn done(&self, p: Point) -> bool {
        self.progress(p.timeline).is_some_and(|g| g.done(p.value))
    }

    fn wait(&self, p: Point, timeout: Duration) -> Result<()> {
        let g = self
            .progress(p.timeline)
            .ok_or_else(|| Error::InvalidArgument(format!("timeline {}", p.timeline)))?;
        let r = poll_until(timeout, || Ok(g.done(p.value)));
        if let Err(e) = &r {
            kfd::trace(
                &format!(
                    "timeline {} fence {} (last {}): signal {}",
                    p.timeline,
                    p.value,
                    g.last(),
                    g.value(p.value)
                ),
                e,
            );
        }
        // Device writes released at system scope; order the host's reads after.
        fence(Ordering::Acquire);
        r
    }

    fn elapsed(&self, p: Point) -> Option<Duration> {
        let first = if p.timeline == COPY {
            self.spans
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .find(|(last, _)| *last == p.value)
                .map_or(p.value, |&(_, first)| first)
        } else {
            p.value
        };
        self.elapsed_between(
            Point {
                timeline: p.timeline,
                value: first,
            },
            p,
        )
    }

    fn elapsed_between(&self, first: Point, last: Point) -> Option<Duration> {
        let g = self.progress(last.timeline)?;
        if first.timeline != last.timeline || !g.done(last.value) {
            return None;
        }
        // CP and SDMA timestamps count the same global clock.
        let (a, _) = g.timestamps_of(first.value)?;
        let (_, b) = g.timestamps_of(last.value)?;
        self.ticks((a, b))
    }

    fn close(&self, aq: AmdQueues) {
        if let Some(e) = aq.sdma {
            e.close(&self.gpu);
        }
        aq.q.close(&self.gpu);
    }

    fn export(&self, mem: &Bo) -> Result<std::os::fd::OwnedFd> {
        self.gpu.export(mem)
    }

    fn import(&self, fd: std::os::fd::BorrowedFd<'_>, bytes: u64) -> Result<Bo> {
        use std::os::fd::AsRawFd;
        self.gpu.import(fd.as_raw_fd(), bytes)
    }
}

impl Drop for AmdDriver {
    fn drop(&mut self) {
        if let Some(code) = self.code.take() {
            self.gpu.free(code);
        }
    }
}
