//! [`Driver`] over a [`Transport`]: the OS-neutral half of the raw Intel
//! path. It owns the kernel program, the platform facts, the GPU virtual
//! address space the transport offers and the arenas the encoder's batches
//! point into; the transport only allocates at the addresses chosen here
//! and runs batches.
//!
//! Address space ([`TransportInfo::va`], 4 GiB aligned): the window W
//! every `STATE_BASE_ADDRESS` base points at is its first 4 GiB. W starts
//! with three arenas, then user buffers follow (first fit, up to the end
//! of the range; stateless A64 kernels reach them anywhere):
//!
//! | Offset | Arena | Memory |
//! |---|---|---|
//! | 0 | instruction heap: every kernel's ISA, uploaded once at open, aligned and padded as [`Platform`] says | device |
//! | after it | timestamp records: per submission start and end timestamp and the sequence number, [`STAMPS`] of them, reused round robin | system |
//! | after it | the ring: [`SLOTS`] slots of a batch buffer and its state (descriptors, payloads) | system |
//!
//! A ring slot is written again only once the submission that used it
//! completed. One timeline on the compute engine (the render engine in
//! GPGPU mode on Xe-LP); there is no blitter encoder, so uploads and
//! downloads go through the CPU mapping of every buffer ([`Copies::Cpu`]).

#[cfg(test)]
mod fake;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::encode::{self, Batch, Fence, Launch, PayloadOrder, PerThread, Target};
use super::platform::{Gen, Platform};
use super::program::{self, Dispatch, Program};
use super::transport::{Engine as Ring, Place, Transport, TransportInfo};
use crate::engine::{Access, DeviceClass, Engine, FeatureSet};
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;
use crate::runtime::raw::alloc::Ranges;
use crate::runtime::raw::driver::{Copies, Driver, Info, Item, MemKind, Point, Word, Work};
use crate::tiers::Tier;

/// The one timeline.
const COMPUTE: u8 = 0;
/// Work items per group of every launch (the shared kernels take any size;
/// 128 is at most 16 threads even at SIMD8, inside the 64 a group may have).
const LOCAL: u32 = 128;
/// Batch buffers in the ring.
pub(crate) const SLOTS: usize = 32;
/// Bytes of commands one slot holds.
const BATCH_BYTES: u64 = 32 << 10;
/// Bytes of state (descriptors, payloads) one slot holds.
const STATE_BYTES: u64 = 96 << 10;
const SLOT_BYTES: u64 = BATCH_BYTES + STATE_BYTES;
/// Timestamp records, used round robin by submission value: a submission's
/// time can be read until [`STAMPS`] later ones ran.
pub(crate) const STAMPS: u64 = 1024;
/// Start timestamp, end timestamp, sequence number, one spare qword.
const STAMP_BYTES: u64 = 32;
/// How long a submission waits for a ring slot to come free.
const SLOT_WAIT: Duration = Duration::from_secs(10);
/// Split launches kept for timing: (last value, first value).
const SPANS: usize = 256;
/// 4 GiB: the window's size and alignment.
const GIB4: u64 = 1 << 32;

/// Choices the facts leave to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Options {
    /// Where Xe-LP kernels expect the cross-thread data in their registers.
    // open: neither the TGL PRM nor ZE Info says which of the two orders
    // the hardware supports (TGL Vol 9 pp. 318-319, 345-346) the kernels
    // ocloc builds expect. `None` refuses Xe-LP launches; ignored on
    // Xe-HPG, whose kernels load their data themselves.
    pub(crate) order: Option<PayloadOrder>,
}

/// One allocation: a transport object at a VA of this driver.
#[derive(Debug)]
pub(crate) struct IntelMem<B> {
    bo: B,
    va: u64,
    bytes: u64,
}

/// Submission state, under the core's lock.
#[derive(Debug)]
pub(crate) struct IntelQueues {
    /// The ring slot the next batch takes.
    next: usize,
    /// The value of the last submission per slot (0: never used).
    slots: [u64; SLOTS],
    /// The last value the transport returned.
    last: u64,
}

/// The arenas' objects: instruction heap, timestamp records, ring.
struct Arenas<B>([IntelMem<B>; 3]);

/// A kernel the encoder can launch.
#[derive(Debug, Clone)]
struct Prepared {
    /// Its `.ze_info` name.
    name: String,
    kernel: encode::Kernel,
    /// Work items per group.
    local: u32,
}

/// The Intel driver over transport `T`.
pub(crate) struct IntelDriver<T: Transport> {
    info: Info,
    platform: Platform,
    options: Options,
    program: Program,
    kernels: Vec<Prepared>,
    window: u64,
    max_threads: u32,
    render: bool,
    hz: u64,
    stamps_va: u64,
    ring_va: u64,
    stamps: View,
    ring: View,
    va: Mutex<Ranges>,
    arenas: Mutex<Option<Arenas<T::Bo>>>,
    spans: Mutex<VecDeque<(u64, u64)>>,
    transport: T,
}

fn lock<V>(m: &Mutex<V>) -> MutexGuard<'_, V> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn usize_of(v: u64) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::Unsupported(format!("{v:#x} bytes on this CPU")))
}

/// The encoder's view of program kernel `k`, starting at `isa_offset` in
/// the window.
///
/// # Errors
///
/// [`Error::BadBinary`] for kernels the encoder cannot launch: SIMD1 or a
/// width the platform lacks, packed or misplaced local ids, inline data
/// the walker does not have, a multi-dimensional required group size.
fn prepare(platform: &Platform, k: &program::Kernel, isa_offset: u32) -> Result<Prepared> {
    let bad = |what: String| Error::BadBinary(format!("{}: {what}", k.name()));
    if !platform.simd.contains(&k.simd()) {
        return Err(bad(format!("SIMD{} on {}", k.simd(), platform.name)));
    }
    let per_thread = match k.per_thread() {
        program::PerThread::None => PerThread::None,
        program::PerThread::PackedLocalIds { .. } => {
            return Err(bad("packed local ids (SIMD1 kernels)".into()));
        }
        program::PerThread::LocalIds { .. } => {
            let ids = k
                .local_ids(platform.grf_bytes)?
                .ok_or_else(|| bad("local ids without a layout".into()))?;
            // The encoder writes the ids at the start of each thread's
            // data, a whole register per dimension (`encode::PerThread`),
            // which is the stride `local_ids` gives.
            if ids.offset != 0 {
                return Err(bad(format!(
                    "local ids at {} in the thread's data",
                    ids.offset
                )));
            }
            PerThread::LocalIds {
                dims: u8::try_from(ids.dims).map_err(|_| bad("local id dimensions".into()))?,
            }
        }
    };
    let env = k.env();
    let inline_bytes = env.inline_data_size;
    if inline_bytes != 0 && inline_bytes != platform.inline_bytes {
        return Err(bad(format!(
            "{inline_bytes} bytes of inline data, the walker of {} takes {}",
            platform.name, platform.inline_bytes
        )));
    }
    let local = match env.required_work_group_size {
        None => LOCAL,
        Some([x, 1, 1]) => x,
        Some(r) => return Err(bad(format!("requires a {r:?} group; launches are 1-D"))),
    };
    Ok(Prepared {
        name: k.name().to_string(),
        kernel: encode::Kernel {
            isa_offset,
            simd: k.simd(),
            grf_count: k.grf_count(),
            per_thread,
            cross_thread_bytes: k.payload_size(),
            inline_bytes,
            // Set per launch from `Options::order` on Xe-LP; ignored on Xe-HPG.
            order: PayloadOrder::PerThreadFirst,
            barrier: env.barrier_count > 0,
            // The program refuses kernels with SLM.
            slm_bytes: 0,
            systolic: env.has_dpas,
        },
        local,
    })
}

/// The instruction heap (device memory), the timestamp records and the
/// ring (system memory) back to back from `window`, `bytes` each, with
/// their CPU mappings.
///
/// # Errors
///
/// Errors of the transport; [`Error::Unsupported`] if it maps none.
fn place_arenas<T: Transport>(
    transport: &T,
    window: u64,
    bytes: [u64; 3],
) -> Result<(Arenas<T::Bo>, [View; 3])> {
    let places = [Place::Device, Place::System, Place::System];
    let mut made: Vec<IntelMem<T::Bo>> = Vec::with_capacity(3);
    let mut at = window;
    let mut views = Vec::with_capacity(3);
    for (bytes, place) in bytes.into_iter().zip(places) {
        let r = transport.alloc(bytes, place, at, true).and_then(|bo| {
            let view = transport.cpu(&bo);
            made.push(IntelMem { bo, va: at, bytes });
            view.ok_or_else(|| Error::Unsupported("the transport did not map an arena".into()))
        });
        match r {
            Ok(v) => views.push(v),
            Err(e) => {
                for m in made {
                    transport.free(m.bo);
                }
                return Err(e);
            }
        }
        at += bytes;
    }
    let three = || Error::Unsupported("Intel arenas".into());
    Ok((
        Arenas(made.try_into().map_err(|_| three())?),
        views.try_into().map_err(|_| three())?,
    ))
}

impl<T: Transport> IntelDriver<T> {
    /// Takes over `transport` for a device of `platform`, loads the kernels
    /// of zebin `image` and uploads them.
    ///
    /// # Errors
    ///
    /// - [`Error::Unsupported`] for a platform without a known MOCS index,
    ///   a VA range without a 4 GiB window, an unknown EU count, or kernels
    ///   built for another IP version;
    /// - [`Error::BadBinary`] for a zebin the program or the encoder
    ///   cannot use;
    /// - errors of the transport's allocations.
    pub(crate) fn open(
        transport: T,
        platform: Platform,
        image: &[u8],
        options: Options,
    ) -> Result<(IntelDriver<T>, IntelQueues)> {
        // Every batch sets the uncached MOCS index: refuse now where no
        // public PRM names it, not at the first submission.
        platform.mocs()?;
        let t = transport.info().clone();
        let program = Program::parse(image)?;
        if let Some(ip) = program.target().ip()
            && (ip.major, ip.minor) != (platform.ip.major, platform.ip.minor)
        {
            return Err(Error::Unsupported(format!(
                "Intel kernels built for {ip}, the device is {}",
                platform.ip
            )));
        }
        let window = t.va.start;
        let align = t.va_align;
        if !window.is_multiple_of(GIB4)
            || t.va.end.saturating_sub(window) < GIB4
            || !align.is_power_of_two()
        {
            return Err(Error::Unsupported(format!(
                "Intel VA range {:#x?} (alignment {align:#x}): needs a 4 GiB aligned window",
                t.va
            )));
        }
        let max_threads = (u64::from(t.eus) * u64::from(platform.threads_per_eu)).min(0xFFFF);
        if max_threads < 64 {
            return Err(Error::Unsupported(format!(
                "{}: {} EUs reported, the walker needs the thread count",
                t.name, t.eus
            )));
        }

        // Instruction heap: each kernel at the platform's alignment, the
        // prefetch padding after the last.
        let mut kernels = Vec::with_capacity(program.kernels().len());
        let mut end = 0u64;
        for k in program.kernels() {
            let at = end.next_multiple_of(u64::from(platform.isa_align));
            let offset =
                u32::try_from(at).map_err(|_| Error::BadBinary("ISA over 4 GiB".into()))?;
            kernels.push(prepare(&platform, k, offset)?);
            end = at + k.isa().len() as u64;
        }
        let isa_bytes = (end + u64::from(platform.isa_padding)).next_multiple_of(align);
        let stamps_bytes = (STAMPS * STAMP_BYTES).next_multiple_of(align);
        let ring_bytes = (SLOTS as u64 * SLOT_BYTES).next_multiple_of(align);
        let user = window + isa_bytes + stamps_bytes + ring_bytes;
        let va = Mutex::new(Ranges::new(user, t.va.end - user, align));
        let (arenas, [isa_view, stamps_view, ring_view]) =
            place_arenas(&transport, window, [isa_bytes, stamps_bytes, ring_bytes])?;
        let (stamps_va, ring_va) = (arenas.0[1].va, arenas.0[2].va);

        // Upload: the ISA, zeros between kernels and in the padding.
        isa_view.write_bytes(0, &vec![0; usize_of(isa_bytes)?]);
        for (k, p) in program.kernels().iter().zip(&kernels) {
            isa_view.write_bytes(p.kernel.isa_offset as usize, k.isa());
        }
        stamps_view.write_bytes(0, &vec![0; usize_of(stamps_bytes)?]);
        fence(Ordering::SeqCst);

        let info = Info {
            features: FeatureSet {
                name: format!("{} ({})", t.name, platform.name),
                class: DeviceClass::Gpu,
                driver: format!("{} (raw, copies: CPU)", t.driver),
                engines: vec![(Engine::Matrix, Access::Raw), (Engine::Copy, Access::Raw)],
                tiers: vec![Tier::Emulated],
            },
            timelines: 1,
            compute: COMPUTE,
            copies: Copies::Cpu,
            pci: t.pci,
        };
        let driver = IntelDriver {
            info,
            options,
            program,
            kernels,
            window,
            max_threads: u32::try_from(max_threads).unwrap_or(0xFFFF),
            render: t.render_compute,
            hz: t.timestamp_hz,
            stamps_va,
            ring_va,
            stamps: stamps_view,
            ring: ring_view,
            va,
            arenas: Mutex::new(Some(arenas)),
            spans: Mutex::new(VecDeque::new()),
            platform,
            transport,
        };
        let q = IntelQueues {
            next: 0,
            slots: [0; SLOTS],
            last: 0,
        };
        Ok((driver, q))
    }

    #[cfg(test)]
    pub(crate) fn transport(&self) -> &T {
        &self.transport
    }

    fn transport_info(&self) -> &TransportInfo {
        self.transport.info()
    }

    /// The next ring slot, once the submission that last used it completed.
    fn slot(&self, q: &mut IntelQueues) -> Result<usize> {
        let s = q.next;
        let v = q.slots[s];
        if v != 0 && !self.transport.done(Ring::Compute, v) {
            self.transport.wait(Ring::Compute, v, SLOT_WAIT)?;
        }
        q.next = (s + 1) % SLOTS;
        Ok(s)
    }

    /// The timestamp record of submission `value`.
    fn fence(&self, value: u64) -> Fence {
        let at = self.stamps_va + value % STAMPS * STAMP_BYTES;
        Fence {
            start: at,
            end: at + 8,
            seqno_va: at + 16,
            seqno: value,
        }
    }

    fn target(&self, slot: usize) -> Target {
        Target {
            window: self.window,
            state_va: self.ring_va + slot as u64 * SLOT_BYTES + BATCH_BYTES,
            max_threads: self.max_threads,
            render: self.render,
        }
    }

    /// Copies `batch` into ring slot `slot` and submits it.
    fn run(&self, q: &mut IntelQueues, slot: usize, batch: &Batch) -> Result<u64> {
        let commands = batch.command_bytes();
        let at = slot as u64 * SLOT_BYTES;
        self.ring.write_bytes(usize_of(at)?, &commands);
        self.ring
            .write_bytes(usize_of(at + BATCH_BYTES)?, &batch.state);
        // The batch reaches memory before the device is told about it.
        fence(Ordering::SeqCst);
        let len =
            u32::try_from(commands.len()).map_err(|_| Error::InvalidArgument("batch".into()))?;
        let v = self
            .transport
            .submit(Ring::Compute, self.ring_va + at, len, &[])?;
        debug_assert_eq!(v, q.last + 1, "the transport numbers submissions from 1");
        q.last = v;
        q.slots[slot] = v;
        Ok(v)
    }

    fn fits(batch: &Batch) -> bool {
        batch.commands.len() as u64 * 4 <= BATCH_BYTES && batch.state.len() as u64 <= STATE_BYTES
    }

    fn nop(&self, q: &mut IntelQueues) -> Result<u64> {
        let slot = self.slot(q)?;
        let batch =
            encode::fence_only(&self.platform, &self.target(slot), &self.fence(q.last + 1))?;
        self.run(q, slot, &batch)
    }

    /// The order Xe-LP payloads are laid out in, or the refusal.
    fn order(&self) -> Result<PayloadOrder> {
        match (self.platform.generation, self.options.order) {
            (Gen::Gen12, None) => Err(Error::Unsupported(format!(
                "Intel {}: the register order of kernel payloads is not documented \
                 (set NUMEROBIS_INTEL_PAYLOAD to try one)",
                self.platform.name
            ))),
            (_, order) => Ok(order.unwrap_or(PayloadOrder::PerThreadFirst)),
        }
    }

    /// The launches in order, in as few batches as the ring slots hold.
    fn launch(&self, q: &mut IntelQueues, items: &[Item]) -> Result<u64> {
        let order = self.order()?;
        // Every launch's data before anything is written.
        let mut prepared = Vec::with_capacity(items.len());
        for item in items {
            let p = self
                .kernels
                .iter()
                .find(|k| k.name == item.symbol)
                .ok_or_else(|| Error::BadBinary(format!("missing kernel {}", item.symbol)))?;
            let k = self
                .program
                .kernel(item.symbol)
                .ok_or_else(|| Error::BadBinary(format!("missing kernel {}", item.symbol)))?;
            let groups = item.items.max(1).div_ceil(p.local);
            let words: Vec<program::Word> = item
                .words
                .iter()
                .map(|w| match *w {
                    Word::Buf { addr, .. } => program::Word::Ptr(addr),
                    Word::B32(v) => program::Word::B32(v),
                })
                .collect();
            let dispatch = Dispatch {
                groups: [groups, 1, 1],
                group: [p.local, 1, 1],
                dims: 1,
            };
            let payload = k.payload(&words, &dispatch)?;
            let kernel = encode::Kernel { order, ..p.kernel };
            prepared.push((kernel, payload, dispatch));
        }
        let launches: Vec<Launch<'_>> = prepared
            .iter()
            .enumerate()
            .map(|(i, (kernel, payload, d))| Launch {
                kernel,
                groups: d.groups,
                local: d.group,
                cross_thread: payload,
                after_previous: i > 0,
            })
            .collect();

        let (mut at, mut first, mut last) = (0, None, 0);
        while at < launches.len() {
            let slot = self.slot(q)?;
            let (target, fence) = (self.target(slot), self.fence(q.last + 1));
            let mut n = launches.len() - at;
            let batch = loop {
                let b = encode::encode(&self.platform, &target, &launches[at..at + n], &fence)?;
                if Self::fits(&b) {
                    break b;
                }
                if n == 1 {
                    return Err(Error::Unsupported(format!(
                        "{}: one launch needs more than a batch slot",
                        items[at].symbol
                    )));
                }
                n /= 2;
            };
            last = self.run(q, slot, &batch)?;
            first.get_or_insert(last);
            at += n;
        }
        if let Some(first) = first.filter(|&f| f != last) {
            let mut spans = lock(&self.spans);
            if spans.len() == SPANS {
                spans.pop_front();
            }
            spans.push_back((last, first));
        }
        Ok(last)
    }

    /// The `(start, end)` timestamps of submission `value`, while its record
    /// still holds them.
    fn stamps(&self, value: u64) -> Option<(u64, u64)> {
        let at = usize::try_from(value % STAMPS * STAMP_BYTES).ok()?;
        let ours = || self.stamps.read64(at + 16) == value;
        if !ours() {
            return None;
        }
        let (start, end) = (self.stamps.read64(at), self.stamps.read64(at + 8));
        // A later submission may have taken the record meanwhile.
        (ours() && end >= start).then_some((start, end))
    }
}

impl<T: Transport> Drop for IntelDriver<T> {
    fn drop(&mut self) {
        if let Some(Arenas(mems)) = lock(&self.arenas).take() {
            for m in mems {
                self.transport.free(m.bo);
            }
        }
        self.transport.close();
    }
}

impl<T: Transport> Driver for IntelDriver<T> {
    type Mem = IntelMem<T::Bo>;
    type Queues = IntelQueues;

    fn info(&self) -> &Info {
        &self.info
    }

    fn alloc(&self, bytes: u64, kind: MemKind) -> Result<Self::Mem> {
        let oom = || Error::OutOfMemory {
            requested: usize::try_from(bytes).unwrap_or(usize::MAX),
        };
        let size = bytes
            .max(1)
            .checked_next_multiple_of(self.transport_info().va_align)
            .ok_or_else(oom)?;
        let va = lock(&self.va).alloc(size).ok_or_else(oom)?;
        let place = match kind {
            MemKind::Device => Place::Device,
            MemKind::Staging => Place::System,
        };
        // Every buffer is CPU-mapped: uploads and downloads are the CPU's.
        match self.transport.alloc(size, place, va, true) {
            Ok(bo) => Ok(IntelMem {
                bo,
                va,
                bytes: size,
            }),
            Err(e) => {
                lock(&self.va).release(va, size);
                Err(e)
            }
        }
    }

    fn free(&self, mem: Self::Mem) {
        self.transport.free(mem.bo);
        lock(&self.va).release(mem.va, mem.bytes);
    }

    fn addr(&self, mem: &Self::Mem) -> u64 {
        mem.va
    }

    fn size(&self, mem: &Self::Mem) -> u64 {
        mem.bytes
    }

    fn cpu(&self, mem: &Self::Mem) -> Option<View> {
        self.transport.cpu(&mem.bo)
    }

    fn has_kernel(&self, symbol: &str) -> bool {
        self.kernels.iter().any(|k| k.name == symbol)
    }

    fn submit(
        &self,
        q: &mut IntelQueues,
        timeline: u8,
        work: Work<'_>,
        after: &[Point],
    ) -> Result<u64> {
        // One timeline, completing in order: `after` names only earlier
        // points of it.
        if timeline != COMPUTE || after.iter().any(|p| p.timeline != COMPUTE) {
            return Err(Error::InvalidArgument(format!(
                "Intel: timeline {timeline} after {after:?}; there is only timeline 0"
            )));
        }
        match work {
            Work::Nop | Work::Launch([]) => self.nop(q),
            Work::Copy(_) => Err(Error::Unsupported(
                "Intel: device copies (this driver copies with the CPU)".into(),
            )),
            Work::Launch(items) => self.launch(q, items),
        }
    }

    fn done(&self, p: Point) -> bool {
        self.transport.done(Ring::Compute, p.value)
    }

    fn wait(&self, p: Point, timeout: Duration) -> Result<()> {
        self.transport.wait(Ring::Compute, p.value, timeout)
    }

    fn elapsed(&self, p: Point) -> Option<Duration> {
        let first = lock(&self.spans)
            .iter()
            .find(|(last, _)| *last == p.value)
            .map_or(p.value, |&(_, first)| first);
        self.elapsed_between(
            Point {
                timeline: p.timeline,
                value: first,
            },
            p,
        )
    }

    fn elapsed_between(&self, first: Point, last: Point) -> Option<Duration> {
        if self.hz == 0 || !self.done(last) {
            return None;
        }
        let (start, _) = self.stamps(first.value)?;
        let (_, end) = self.stamps(last.value)?;
        let ns = u128::from(end.checked_sub(start)?) * 1_000_000_000 / u128::from(self.hz);
        Some(Duration::from_nanos(u64::try_from(ns).unwrap_or(u64::MAX)))
    }

    fn close(&self, _: IntelQueues) {
        // The arenas and the transport go when the driver drops.
    }

    #[cfg(target_os = "linux")]
    fn export(&self, mem: &Self::Mem) -> Result<OwnedFd> {
        self.transport.export(&mem.bo)
    }

    #[cfg(target_os = "linux")]
    fn sync_file(&self, p: Point) -> Option<OwnedFd> {
        self.transport.sync_file(Ring::Compute, p.value)
    }
}
