//! A simulated [`Driver`]: host memory at made-up device addresses, two
//! timelines (compute 0, copy 1) each run by a worker thread with random
//! delays, kernels run by a caller's function.
//!
//! It checks the core, not kernels. Recorded as violations
//! ([`Sim::violations`]):
//! - work that starts before earlier work of another timeline on the same
//!   memory completed;
//! - a free of memory that queued work still uses;
//! - an `after` list naming the submission's own timeline;
//! - copies or launches outside allocated memory.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::driver::{Copies, Driver, HostIo, Info, Item, MemKind, Point, Region, Word, Work};
use crate::engine::{Access, DeviceClass, Engine, FeatureSet};
use crate::runtime::abi::{Launch, SYMBOLS};
use crate::runtime::backend::{Arg, BufId};
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;
use crate::tiers::Tier;

/// Runs one launch: buffer arguments are `Arg::Buf(BufId(address))`, their
/// bytes in `mem` under that address; the bytes left there are written back.
pub(crate) type Exec = Arc<dyn Fn(&Launch, &mut HashMap<u64, Vec<u8>>) -> Result<()> + Send + Sync>;

const TIMELINES: usize = 2;
/// [`TIMELINES`] as the driver reports it.
const TIMELINES_U8: u8 = 2;
const COMPUTE: u8 = 0;
const COPY: u8 = 1;
const BASE: u64 = 0x1_0000_0000;
const PAGE: u64 = 4096;

/// How a [`Sim`] behaves.
#[derive(Clone)]
pub(crate) struct Config {
    pub(crate) copies: Copies,
    /// Random delays before each submission runs.
    pub(crate) jitter: bool,
    /// Copies write wrong bytes (for the self-test).
    pub(crate) broken_copies: bool,
    pub(crate) exec: Exec,
    /// The PCI address the device reports.
    pub(crate) pci: Option<crate::pci::PciAddress>,
}

impl Config {
    pub(crate) fn new(exec: Exec) -> Config {
        Config {
            copies: Copies::Engine(COPY),
            jitter: true,
            broken_copies: false,
            exec,
            pci: None,
        }
    }
}

/// A simulated allocation.
#[derive(Debug)]
pub(crate) struct SimMem {
    addr: u64,
    size: u64,
}

/// Bytes the simulator owns: a leaked boxed slice, touched only through
/// its pointer.
struct Block {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain memory; who touches it when is what the simulator checks.
unsafe impl Send for Block {}

impl Block {
    fn new(len: usize) -> Block {
        let b: Box<[u8]> = vec![0; len.max(1)].into_boxed_slice();
        Block {
            ptr: Box::into_raw(b).cast::<u8>(),
            len,
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let raw = core::ptr::slice_from_raw_parts_mut(self.ptr, self.len.max(1));
        // SAFETY: made by `Box::into_raw` of a slice of this length in `new`.
        drop(unsafe { Box::from_raw(raw) });
    }
}

#[derive(Debug)]
enum Owned {
    Nop,
    Copy(Vec<Region>),
    Launch(Vec<Item>),
}

struct Job {
    point: Point,
    after: Vec<Point>,
    /// Earlier work of other timelines on the same memory.
    must: Vec<Point>,
    work: Owned,
}

#[derive(Default)]
struct Shared {
    blocks: Mutex<BTreeMap<u64, Block>>,
    /// Last value per timeline submitted on each block.
    touched: Mutex<HashMap<u64, [u64; TIMELINES]>>,
    completed: [AtomicU64; TIMELINES],
    paused: [AtomicBool; TIMELINES],
    lost: AtomicBool,
    signal: (Mutex<()>, Condvar),
    violations: Mutex<Vec<String>>,
    submissions: AtomicUsize,
    staging_allocs: AtomicUsize,
    times: Mutex<HashMap<Point, (Instant, Instant)>>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn violation(&self, v: String) {
        lock(&self.violations).push(v);
    }

    fn notify(&self) {
        let _g = lock(&self.signal.0);
        self.signal.1.notify_all();
    }

    /// Sleeps until `ready` or `timeout`; whether it got ready.
    fn block_until(&self, timeout: Duration, ready: impl Fn() -> bool) -> bool {
        let t0 = Instant::now();
        let mut g = lock(&self.signal.0);
        while !ready() {
            let left = timeout.saturating_sub(t0.elapsed());
            if left.is_zero() {
                return false;
            }
            g = self
                .signal
                .1
                .wait_timeout(g, left.min(Duration::from_millis(10)))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }

    fn done(&self, p: Point) -> bool {
        self.completed[usize::from(p.timeline)].load(Ordering::Acquire) >= p.value
    }

    /// The block base holding `addr..addr + bytes`.
    fn base(&self, addr: u64, bytes: u64) -> Option<u64> {
        let blocks = lock(&self.blocks);
        let (&base, b) = blocks.range(..=addr).next_back()?;
        (addr + bytes <= base + b.len as u64).then_some(base)
    }

    /// `addr..addr + bytes` of a live block.
    fn view(&self, addr: u64, bytes: u64) -> Option<View> {
        let blocks = lock(&self.blocks);
        let (&base, b) = blocks.range(..=addr).next_back()?;
        if addr + bytes > base + b.len as u64 {
            return None;
        }
        let at = usize::try_from(addr - base).ok()?;
        let len = usize::try_from(bytes).ok()?;
        Some(View {
            // SAFETY: in the block (checked above).
            ptr: unsafe { b.ptr.add(at) },
            len,
        })
    }

    /// Block bases the work reads or writes.
    fn bases(&self, work: &Owned) -> Vec<u64> {
        let mut v = Vec::new();
        match work {
            Owned::Nop => {}
            Owned::Copy(regions) => {
                for r in regions {
                    v.extend(self.base(r.src, r.bytes));
                    v.extend(self.base(r.dst, r.bytes));
                }
            }
            Owned::Launch(items) => {
                for w in items.iter().flat_map(|i| &i.words) {
                    if let Word::Buf { addr, bytes } = *w {
                        v.extend(self.base(addr, bytes));
                    }
                }
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    fn run(&self, job: &Job, exec: &Exec, broken_copies: bool) {
        let fail = |e: String| self.violation(format!("{:?}: {e}", job.point));
        match &job.work {
            Owned::Nop => {}
            Owned::Copy(regions) => {
                for r in regions {
                    let (Some(s), Some(d)) = (self.view(r.src, r.bytes), self.view(r.dst, r.bytes))
                    else {
                        fail(format!("copy outside memory: {r:?}"));
                        continue;
                    };
                    // SAFETY: both ranges lie in live blocks.
                    unsafe { core::ptr::copy(s.ptr, d.ptr, s.len) };
                    if broken_copies {
                        d.write_bytes(0, &[0xEE]);
                    }
                }
            }
            Owned::Launch(items) => {
                for item in items {
                    let mut mem = HashMap::new();
                    let mut args = Vec::with_capacity(item.words.len());
                    for w in &item.words {
                        args.push(match *w {
                            Word::Buf { addr, bytes } => {
                                let Some(v) = self.view(addr, bytes) else {
                                    fail(format!("launch on unknown memory {addr:#x}"));
                                    return;
                                };
                                let mut b = vec![0; v.len];
                                v.read_bytes(0, &mut b);
                                mem.insert(addr, b);
                                Arg::Buf(BufId(addr))
                            }
                            Word::B32(x) => Arg::U32(x),
                        });
                    }
                    let launch = Launch {
                        symbol: item.symbol,
                        args,
                        items: item.items,
                    };
                    if let Err(e) = exec(&launch, &mut mem) {
                        fail(format!("{}: {e}", item.symbol));
                    }
                    for (addr, b) in mem {
                        if let Some(v) = self.view(addr, b.len() as u64) {
                            v.write_bytes(0, &b);
                        }
                    }
                }
            }
        }
    }
}

/// The simulated driver.
pub(crate) struct Sim {
    info: Info,
    config: Config,
    shared: Arc<Shared>,
    next_addr: AtomicU64,
}

/// Its submission side.
pub(crate) struct Queues {
    next: [u64; TIMELINES],
    tx: Vec<Sender<Job>>,
    workers: Vec<JoinHandle<()>>,
}

fn worker(shared: &Shared, exec: &Exec, config: &Config, t: usize, job: &Job) {
    // The device-side wait for `after`.
    for p in &job.after {
        shared.block_until(Duration::from_secs(3600), || {
            shared.done(*p) || shared.lost.load(Ordering::Relaxed)
        });
    }
    shared.block_until(Duration::from_secs(3600), || {
        !shared.paused[t].load(Ordering::Relaxed) || shared.lost.load(Ordering::Relaxed)
    });
    if shared.lost.load(Ordering::Relaxed) {
        return;
    }
    for p in &job.must {
        if !shared.done(*p) {
            shared.violation(format!(
                "{:?} started before {p:?} on the same memory",
                job.point
            ));
        }
    }
    if config.jitter {
        // xorshift of the point: reproducible per submission.
        let mut x = job.point.value.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (t as u64 + 1);
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        std::thread::sleep(Duration::from_micros(x % 300));
    }
    let start = Instant::now();
    shared.run(job, exec, config.broken_copies);
    lock(&shared.times).insert(job.point, (start, Instant::now()));
    shared.completed[t].store(job.point.value, Ordering::Release);
    shared.notify();
}

impl Sim {
    pub(crate) fn new(config: Config) -> (Sim, Queues) {
        let shared = Arc::new(Shared::default());
        let mut tx = Vec::new();
        let mut workers = Vec::new();
        for t in 0..TIMELINES {
            let (s, r) = channel::<Job>();
            let (sh, cfg) = (shared.clone(), config.clone());
            let exec = config.exec.clone();
            workers.push(std::thread::spawn(move || {
                for job in r {
                    worker(&sh, &exec, &cfg, t, &job);
                }
            }));
            tx.push(s);
        }
        let info = Info {
            features: FeatureSet {
                name: "simulated raw device".into(),
                class: DeviceClass::Gpu,
                driver: "numerobis raw core, simulated".into(),
                engines: vec![(Engine::Matrix, Access::Host), (Engine::Copy, Access::Host)],
                tiers: vec![Tier::Emulated],
            },
            timelines: TIMELINES_U8,
            compute: COMPUTE,
            copies: config.copies,
            pci: config.pci,
        };
        (
            Sim {
                info,
                config,
                shared,
                next_addr: AtomicU64::new(BASE),
            },
            Queues {
                next: [0; TIMELINES],
                tx,
                workers,
            },
        )
    }

    pub(crate) fn violations(&self) -> Vec<String> {
        lock(&self.shared.violations).clone()
    }

    pub(crate) fn submissions(&self) -> usize {
        self.shared.submissions.load(Ordering::Relaxed)
    }

    pub(crate) fn staging_allocs(&self) -> usize {
        self.shared.staging_allocs.load(Ordering::Relaxed)
    }

    /// Allocations alive.
    pub(crate) fn live(&self) -> usize {
        lock(&self.shared.blocks).len()
    }

    /// Holds back work on `timeline` until [`resume`](Self::resume).
    pub(crate) fn pause(&self, timeline: u8) {
        self.shared.paused[usize::from(timeline)].store(true, Ordering::Relaxed);
    }

    pub(crate) fn resume(&self, timeline: u8) {
        self.shared.paused[usize::from(timeline)].store(false, Ordering::Relaxed);
        self.shared.notify();
    }

    /// The device dies.
    pub(crate) fn kill(&self) {
        self.shared.lost.store(true, Ordering::Relaxed);
        self.shared.notify();
    }

    /// The device comes back (the core must not believe it).
    pub(crate) fn revive(&self) {
        self.shared.lost.store(false, Ordering::Relaxed);
    }
}

impl Driver for Sim {
    type Mem = SimMem;
    type Queues = Queues;

    fn info(&self) -> &Info {
        &self.info
    }

    fn alloc(&self, bytes: u64, kind: MemKind) -> Result<SimMem> {
        if bytes > 1 << 32 {
            return Err(Error::OutOfMemory {
                requested: usize::try_from(bytes).unwrap_or(usize::MAX),
            });
        }
        let len = usize::try_from(bytes).map_err(|_| Error::OutOfMemory {
            requested: usize::MAX,
        })?;
        let span = bytes.max(1).next_multiple_of(PAGE) + PAGE;
        let addr = self.next_addr.fetch_add(span, Ordering::Relaxed);
        lock(&self.shared.blocks).insert(addr, Block::new(len));
        if kind == MemKind::Staging {
            self.shared.staging_allocs.fetch_add(1, Ordering::Relaxed);
        }
        Ok(SimMem { addr, size: bytes })
    }

    fn free(&self, mem: SimMem) {
        let touched = lock(&self.shared.touched).remove(&mem.addr);
        if let Some(last) = touched {
            for (t, value) in (0u8..).zip(last) {
                let p = Point { timeline: t, value };
                if value > 0 && !self.shared.done(p) && !self.shared.lost.load(Ordering::Relaxed) {
                    self.shared
                        .violation(format!("freed {:#x} while {p:?} uses it", mem.addr));
                    // Leaked, so the queued work stays memory-safe.
                    return;
                }
            }
        }
        lock(&self.shared.blocks).remove(&mem.addr);
    }

    fn addr(&self, mem: &SimMem) -> u64 {
        mem.addr
    }

    fn size(&self, mem: &SimMem) -> u64 {
        mem.size
    }

    fn cpu(&self, mem: &SimMem) -> Option<View> {
        self.shared.view(mem.addr, mem.size)
    }

    fn has_kernel(&self, symbol: &str) -> bool {
        SYMBOLS.contains(&symbol)
    }

    fn submit(&self, q: &mut Queues, timeline: u8, work: Work<'_>, after: &[Point]) -> Result<u64> {
        if self.shared.lost.load(Ordering::Relaxed) {
            return Err(Error::DeviceLost);
        }
        let t = usize::from(timeline);
        if after.iter().any(|p| p.timeline == timeline) {
            self.shared
                .violation(format!("after list {after:?} names timeline {timeline}"));
        }
        self.shared.submissions.fetch_add(1, Ordering::Relaxed);
        q.next[t] += 1;
        let point = Point {
            timeline,
            value: q.next[t],
        };
        let work = match work {
            Work::Nop => Owned::Nop,
            Work::Copy(r) => Owned::Copy(r.to_vec()),
            Work::Launch(l) => Owned::Launch(l.to_vec()),
        };
        let mut must = Vec::new();
        {
            let mut touched = lock(&self.shared.touched);
            for base in self.shared.bases(&work) {
                let last = touched.entry(base).or_default();
                for (other, &value) in (0u8..).zip(last.iter()) {
                    if other != timeline && value > 0 {
                        must.push(Point {
                            timeline: other,
                            value,
                        });
                    }
                }
                last[t] = point.value;
            }
        }
        q.tx[t]
            .send(Job {
                point,
                after: after.to_vec(),
                must,
                work,
            })
            .map_err(|_| Error::DeviceLost)?;
        Ok(point.value)
    }

    fn host_io(&self, _q: &mut Queues, mem: &SimMem, offset: u64, io: HostIo<'_>) -> Result<()> {
        let v = self
            .shared
            .view(mem.addr, mem.size)
            .ok_or(Error::DeviceLost)?;
        let at = usize::try_from(offset).map_err(|_| Error::InvalidArgument("offset".into()))?;
        match io {
            HostIo::Write(src) => v.write_bytes(at, src),
            HostIo::Read(dst) => v.read_bytes(at, dst),
        }
        Ok(())
    }

    fn done(&self, p: Point) -> bool {
        self.shared.done(p)
    }

    fn wait(&self, p: Point, timeout: Duration) -> Result<()> {
        let sh = &self.shared;
        sh.block_until(timeout, || sh.done(p) || sh.lost.load(Ordering::Relaxed));
        if sh.lost.load(Ordering::Relaxed) {
            Err(Error::DeviceLost)
        } else if sh.done(p) {
            Ok(())
        } else {
            Err(Error::Timeout(timeout))
        }
    }

    fn elapsed(&self, p: Point) -> Option<Duration> {
        self.elapsed_between(p, p)
    }

    fn elapsed_between(&self, first: Point, last: Point) -> Option<Duration> {
        let times = lock(&self.shared.times);
        let (start, _) = times.get(&first)?;
        let (_, end) = times.get(&last)?;
        Some(end.duration_since(*start))
    }

    fn close(&self, q: Queues) {
        drop(q.tx);
        // Paused or lost workers drop their jobs once told.
        self.shared.lost.store(true, Ordering::Relaxed);
        self.shared.notify();
        for w in q.workers {
            let _ = w.join();
        }
    }
}

/// A [`Device`](crate::Device) on the simulated driver, running kernels
/// with `exec`, through the whole raw core. Buffer arguments reach `exec`
/// as `Arg::Buf(BufId(address))`, their bytes in the map under that
/// address; the bytes left there are written back.
///
/// # Errors
///
/// Errors of the core's self-test.
#[cfg(feature = "mock")]
pub fn device(
    exec: impl Fn(&Launch, &mut HashMap<u64, Vec<u8>>) -> Result<()> + Send + Sync + 'static,
) -> Result<crate::Device> {
    let (sim, q) = Sim::new(Config::new(Arc::new(exec)));
    let b = super::RawBackend::new(sim, q)?;
    Ok(crate::Device::from_backend(Arc::new(b)))
}

#[cfg(test)]
mod tests;
