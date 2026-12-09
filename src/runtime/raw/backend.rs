//! [`RawBackend`]: the one [`Backend`] implementation of every raw path.
//!
//! The lock covers the tables and the driver's submission state, never a
//! wait: waits run on the driver's completion side, so one thread waiting
//! for a long kernel does not hold up another one submitting.
//!
//! Order between timelines comes from each buffer's last use per timeline:
//! work on one timeline goes after the open points of every other timeline
//! that touched any of its buffers (reads and writes alike). Within a
//! timeline the driver keeps submission order.
//!
//! A [`Fence`] is `(timeline + 1) << 56 | value`; `0xFF << 56 | n` marks a
//! fence of work the host did itself, done when made.

use std::collections::{HashMap, VecDeque};
#[cfg(target_os = "linux")]
use std::os::fd::{BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::driver::{
    Copies, Driver, HostIo, Item, MAX_TIMELINES, MemKind, Point, Region, Word, Work,
};
use super::staging::{CHUNK, POOL_BYTES, Pool, staging_size};
use super::table::{Table, span};
use super::trace::trace;
use crate::engine::FeatureSet;
use crate::runtime::abi::{Launch, lower, supported};
use crate::runtime::backend::{Arg, Backend, BufId, Fence, KernelId, KernelKey, OpSig};
use crate::runtime::error::{Error, Result};
use crate::tiers::Tier;

/// How long the device gets to show it runs when it opens.
const SELF_TEST: Duration = Duration::from_secs(2);
/// Waits the host does on its own behalf (staging room, downloads).
const COPY_WAIT: Duration = Duration::from_secs(60);
/// How long dropping the backend waits for outstanding work.
const DRAIN: Duration = Duration::from_secs(5);
/// Transfers of several submissions remembered for `elapsed`.
const SPANS: usize = 256;

const SHIFT: u32 = 56;
const VALUE: u64 = (1 << SHIFT) - 1;
const HOST: u64 = 0xFF;

/// Staging sizes; the defaults suit real devices, tests use small ones.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// Bytes per copy submission.
    pub(crate) chunk: usize,
    /// Staging kept for reuse.
    pub(crate) pool: u64,
    /// Upload chunks in flight before the host waits for the oldest.
    pub(crate) in_flight: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            chunk: CHUNK,
            pool: POOL_BYTES,
            in_flight: usize::try_from(POOL_BYTES / CHUNK as u64).unwrap_or(1),
        }
    }
}

fn encode(p: Point) -> Fence {
    debug_assert!(p.value <= VALUE);
    Fence(((u64::from(p.timeline) + 1) << SHIFT) | p.value)
}

/// What one buffer is.
struct Buf<M> {
    mem: M,
    addr: u64,
    size: u64,
    /// Last value per timeline that used it (0: none).
    last: [u64; MAX_TIMELINES],
}

/// A download's bytes until [`Backend::take_download`].
enum Staged<M> {
    /// Read by the host already.
    Host(Vec<u8>),
    /// In staging, chunk after chunk, once `point` completed.
    Device {
        pieces: Vec<(M, u64, usize)>,
        point: Point,
    },
}

struct State<D: Driver> {
    q: D::Queues,
    bufs: Table<Buf<D::Mem>>,
    kernels: Vec<OpSig>,
    downloads: HashMap<u64, Staged<D::Mem>>,
    /// Upload staging (with its size), back to the pool once its point completed.
    retire: Vec<(Point, D::Mem, u64)>,
    /// Freed buffers the device may still use.
    deferred: Vec<([u64; MAX_TIMELINES], D::Mem)>,
    pool: Pool<D::Mem>,
    /// Last value submitted per timeline.
    latest: [u64; MAX_TIMELINES],
}

/// [`Backend`] over a [`Driver`]. Vendors wrap it in their public type
/// (`NvBackend`, ...) with [`delegate_backend!`](super::delegate_backend).
pub(crate) struct RawBackend<D: Driver> {
    state: Mutex<Option<State<D>>>,
    /// Fences of split transfers with the first submission's point.
    spans: Mutex<VecDeque<(u64, Point)>>,
    lost: AtomicBool,
    host: AtomicU64,
    limits: Limits,
    driver: D,
}

impl<D: Driver> RawBackend<D> {
    /// Takes over `driver` with its queues `q` and checks the device runs:
    /// an empty submission on every timeline, then 64 bytes up and back.
    ///
    /// # Errors
    ///
    /// Errors of the self-test.
    pub(crate) fn new(driver: D, q: D::Queues) -> Result<Self> {
        Self::with_limits(driver, q, Limits::default())
    }

    /// As [`new`](Self::new), with other staging sizes.
    ///
    /// # Errors
    ///
    /// Errors of the self-test.
    pub(crate) fn with_limits(driver: D, q: D::Queues, limits: Limits) -> Result<Self> {
        let info = driver.info();
        assert!(
            usize::from(info.timelines) <= MAX_TIMELINES
                && info.compute < info.timelines
                && match info.copies {
                    Copies::Engine(t) => t < info.timelines,
                    Copies::Cpu | Copies::HostIo => true,
                },
            "driver info out of range"
        );
        let b = RawBackend {
            state: Mutex::new(Some(State {
                q,
                bufs: Table::new("buffer"),
                kernels: Vec::new(),
                downloads: HashMap::new(),
                retire: Vec::new(),
                deferred: Vec::new(),
                pool: Pool::new(limits.pool),
                latest: [0; MAX_TIMELINES],
            })),
            spans: Mutex::new(VecDeque::new()),
            lost: AtomicBool::new(false),
            host: AtomicU64::new(0),
            limits,
            driver,
        };
        b.self_test()?;
        Ok(b)
    }

    pub(crate) fn driver(&self) -> &D {
        &self.driver
    }

    fn self_test(&self) -> Result<()> {
        for t in 0..self.driver.info().timelines {
            let v = self.with(|s| self.submit(s, t, Work::Nop, &[]))?;
            self.wait_point(
                Point {
                    timeline: t,
                    value: v,
                },
                SELF_TEST,
            )?;
        }
        let pattern: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect();
        let id = self.alloc(64)?;
        let r = (|| {
            let up = self.upload(id, 0, &pattern)?;
            self.wait(up, SELF_TEST)?;
            let down = self.download(id, 0, 64)?;
            self.wait(down, SELF_TEST)?;
            let mut back = [0; 64];
            self.take_download(down, &mut back)?;
            if back[..] == pattern[..] {
                Ok(())
            } else {
                Err(Error::BadBinary(
                    "self-test: 64 bytes did not come back from the device".into(),
                ))
            }
        })();
        self.free(id);
        r
    }

    fn lock(&self) -> MutexGuard<'_, Option<State<D>>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Remembers a lost device: every later call fails the same way.
    fn note<T>(&self, r: Result<T>) -> Result<T> {
        if matches!(r, Err(Error::DeviceLost)) {
            self.lost.store(true, Ordering::Relaxed);
        }
        r
    }

    /// Runs `f` under the lock, after giving back what completed.
    fn with<T>(&self, f: impl FnOnce(&mut State<D>) -> Result<T>) -> Result<T> {
        if self.lost.load(Ordering::Relaxed) {
            return Err(Error::DeviceLost);
        }
        let mut g = self.lock();
        let s = g.as_mut().ok_or(Error::DeviceLost)?;
        self.reap(s);
        let r = f(s);
        self.note(r)
    }

    /// Returns staging whose copies completed to the pool and frees
    /// buffers the device is done with.
    fn reap(&self, s: &mut State<D>) {
        let d = &self.driver;
        let (done, keep): (Vec<_>, Vec<_>) = core::mem::take(&mut s.retire)
            .into_iter()
            .partition(|(p, _, _)| d.done(*p));
        s.retire = keep;
        for (_, m, size) in done {
            if let Some(m) = s.pool.give(m, size) {
                d.free(m);
            }
        }
        let (done, keep): (Vec<_>, Vec<_>) = core::mem::take(&mut s.deferred)
            .into_iter()
            .partition(|(last, _)| self.open(last, None).is_empty());
        s.deferred = keep;
        for (_, m) in done {
            d.free(m);
        }
    }

    /// The points in `last` that have not completed, other than on `skip`.
    fn open(&self, last: &[u64; MAX_TIMELINES], skip: Option<u8>) -> Vec<Point> {
        (0..self.driver.info().timelines)
            .filter(|&t| Some(t) != skip)
            .map(|t| Point {
                timeline: t,
                value: last[usize::from(t)],
            })
            .filter(|p| p.value > 0 && !self.driver.done(*p))
            .collect()
    }

    fn submit(&self, s: &mut State<D>, t: u8, work: Work<'_>, after: &[Point]) -> Result<u64> {
        let v = self.driver.submit(&mut s.q, t, work, after)?;
        s.latest[usize::from(t)] = v;
        trace!(
            "{}: timeline {t} value {v}: {} after {after:?}",
            self.driver.info().features.name,
            match work {
                Work::Nop => "nop".to_string(),
                Work::Copy(r) => format!("{} copies", r.len()),
                Work::Launch(l) => format!("{} launches", l.len()),
            }
        );
        Ok(v)
    }

    fn wait_point(&self, p: Point, timeout: Duration) -> Result<()> {
        if self.lost.load(Ordering::Relaxed) {
            return Err(Error::DeviceLost);
        }
        self.note(self.driver.wait(p, timeout))
    }

    /// The fence of a transfer from `first` to `last` on one timeline.
    fn span(&self, first: Point, last: Point) -> Fence {
        let f = encode(last);
        if first != last {
            let mut spans = self.spans.lock().unwrap_or_else(PoisonError::into_inner);
            if spans.len() == SPANS {
                spans.pop_front();
            }
            spans.push_back((f.0, first));
        }
        f
    }

    fn host_fence(&self) -> Fence {
        let n = self.host.fetch_add(1, Ordering::Relaxed) + 1;
        Fence((HOST << SHIFT) | (n & VALUE))
    }

    /// `None` for a host fence.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a value no fence of this backend has.
    fn decode(&self, f: Fence) -> Result<Option<Point>> {
        let tag = f.0 >> SHIFT;
        if tag == HOST {
            return Ok(None);
        }
        match u8::try_from(tag) {
            Ok(t) if t >= 1 && t <= self.driver.info().timelines => Ok(Some(Point {
                timeline: t - 1,
                value: f.0 & VALUE,
            })),
            _ => Err(Error::InvalidArgument("not a fence of this device".into())),
        }
    }

    /// Waits, without the lock, until the device is done with buffer `id`.
    fn idle(&self, id: BufId) -> Result<()> {
        let open = self.with(|s| Ok(self.open(&s.bufs.get(id.0)?.last, None)))?;
        for p in open {
            self.wait_point(p, COPY_WAIT)?;
        }
        Ok(())
    }

    /// Staging for `len` bytes, kept or new; with `room`, first waits until
    /// fewer than `in_flight` uploads use staging.
    fn staging(&self, len: usize, room: bool) -> Result<(D::Mem, u64)> {
        let len = len as u64;
        loop {
            let got = self.with(|s| {
                if room && s.retire.len() >= self.limits.in_flight {
                    let oldest = s.retire.iter().map(|r| r.0).min_by_key(|p| p.value);
                    return Ok(Err(oldest));
                }
                Ok(Ok(s.pool.take(len)))
            })?;
            match got {
                Ok(Some(kept)) => return Ok(kept),
                Ok(None) => {
                    let size = staging_size(len);
                    let m = self.driver.alloc(size, MemKind::Staging)?;
                    return Ok((m, size));
                }
                Err(oldest) => {
                    if let Some(p) = oldest {
                        self.wait_point(p, COPY_WAIT)?;
                    }
                }
            }
        }
    }

    /// Gives staging back after a failure (the lock may be held by the caller's `s`).
    fn give_back(&self, s: &mut State<D>, pieces: impl IntoIterator<Item = (D::Mem, u64)>) {
        for (m, size) in pieces {
            if let Some(m) = s.pool.give(m, size) {
                self.driver.free(m);
            }
        }
    }

    fn give_back_unlocked(&self, pieces: Vec<(D::Mem, u64)>) {
        let mut g = self.lock();
        match g.as_mut() {
            Some(s) => self.give_back(s, pieces),
            None => pieces.into_iter().for_each(|(m, _)| self.driver.free(m)),
        }
    }

    fn cpu_view(&self, m: &D::Mem) -> Result<crate::runtime::mem::View> {
        self.driver
            .cpu(m)
            .ok_or_else(|| Error::Unsupported("memory without a CPU mapping".into()))
    }

    /// Uploads one chunk through staging on copy timeline `t`.
    fn upload_chunk(&self, t: u8, id: BufId, offset: usize, piece: &[u8]) -> Result<u64> {
        let (staging, size) = self.staging(piece.len(), true)?;
        match self.cpu_view(&staging) {
            Ok(v) => v.write_bytes(0, piece),
            Err(e) => {
                self.give_back_unlocked(vec![(staging, size)]);
                return Err(e);
            }
        }
        let src = self.driver.addr(&staging);
        let mut staging = Some(staging);
        let r = self.with(|s| {
            let b = s.bufs.get(id.0)?;
            span(offset, piece.len(), b.size)?;
            let after = self.open(&b.last, Some(t));
            let region = Region {
                dst: b.addr + offset as u64,
                src,
                bytes: piece.len() as u64,
            };
            let v = self.submit(s, t, Work::Copy(&[region]), &after)?;
            s.bufs.get_mut(id.0)?.last[usize::from(t)] = v;
            let m = staging.take().expect("taken once");
            s.retire.push((
                Point {
                    timeline: t,
                    value: v,
                },
                m,
                size,
            ));
            Ok(v)
        });
        if let Some(m) = staging {
            self.give_back_unlocked(vec![(m, size)]);
        }
        r
    }

    /// A download through staging on copy timeline `t`, chunk by chunk.
    fn download_staged(&self, t: u8, id: BufId, offset: usize, len: usize) -> Result<Fence> {
        let mut pieces: Vec<(D::Mem, u64, usize)> = Vec::new();
        let (mut first, mut last) = (0, 0);
        let mut done = 0;
        while done < len {
            let n = (len - done).min(self.limits.chunk);
            let r = self.staging(n, false).and_then(|(m, size)| {
                let dst = self.driver.addr(&m);
                pieces.push((m, size, n));
                self.with(|s| {
                    let b = s.bufs.get(id.0)?;
                    let after = self.open(&b.last, Some(t));
                    let region = Region {
                        dst,
                        src: b.addr + (offset + done) as u64,
                        bytes: n as u64,
                    };
                    let v = self.submit(s, t, Work::Copy(&[region]), &after)?;
                    s.bufs.get_mut(id.0)?.last[usize::from(t)] = v;
                    Ok(v)
                })
            });
            match r {
                Ok(v) => {
                    if last == 0 {
                        first = v;
                    }
                    last = v;
                }
                Err(e) => {
                    // Copies already queued may still write: wait first.
                    if last > 0 {
                        let _ = self.wait_point(
                            Point {
                                timeline: t,
                                value: last,
                            },
                            COPY_WAIT,
                        );
                    }
                    self.give_back_unlocked(
                        pieces.into_iter().map(|(m, size, _)| (m, size)).collect(),
                    );
                    return Err(e);
                }
            }
            done += n;
        }
        let point = Point {
            timeline: t,
            value: last,
        };
        let f = self.span(
            Point {
                timeline: t,
                value: first,
            },
            point,
        );
        let mut staged = Some(Staged::Device { pieces, point });
        let r = self.with(|s| {
            s.downloads.insert(f.0, staged.take().expect("taken once"));
            Ok(f)
        });
        if let Some(Staged::Device { pieces, .. }) = staged {
            let _ = self.wait_point(point, COPY_WAIT);
            for (m, _, _) in pieces {
                self.driver.free(m);
            }
        }
        r
    }

    /// Runs `launches` as one submission on the compute timeline.
    fn launch(&self, launches: &[Launch]) -> Result<Fence> {
        let t = self.driver.info().compute;
        self.with(|s| {
            let mut last = [0; MAX_TIMELINES];
            let mut items = Vec::with_capacity(launches.len());
            let mut used = Vec::new();
            for l in launches.iter().filter(|l| l.items > 0) {
                if !self.driver.has_kernel(l.symbol) {
                    return Err(Error::BadBinary(format!("missing kernel {}", l.symbol)));
                }
                let mut words = Vec::with_capacity(l.args.len());
                for a in &l.args {
                    words.push(match *a {
                        Arg::Buf(id) => {
                            let b = s.bufs.get(id.0)?;
                            for (m, &v) in last.iter_mut().zip(&b.last) {
                                *m = (*m).max(v);
                            }
                            used.push(id.0);
                            Word::Buf {
                                addr: b.addr,
                                bytes: b.size,
                            }
                        }
                        Arg::U32(v) => Word::B32(v),
                        Arg::I32(v) => Word::B32(v.cast_unsigned()),
                        Arg::F32(v) => Word::B32(v.to_bits()),
                    });
                }
                items.push(Item {
                    symbol: l.symbol,
                    words,
                    items: l.items,
                });
            }
            let after = self.open(&last, Some(t));
            let work = if items.is_empty() {
                Work::Nop
            } else {
                Work::Launch(&items)
            };
            let v = self.submit(s, t, work, &after)?;
            for id in used {
                s.bufs.get_mut(id)?.last[usize::from(t)] = v;
            }
            Ok(encode(Point {
                timeline: t,
                value: v,
            }))
        })
    }

    fn lowered(&self, kernel: KernelId, args: &[Arg]) -> Result<Vec<Launch>> {
        let sig = self.with(|s| {
            usize::try_from(kernel.0)
                .ok()
                .and_then(|i| s.kernels.get(i).copied())
                .ok_or_else(|| Error::InvalidArgument("unknown kernel".into()))
        })?;
        lower(sig, args)
    }
}

impl<D: Driver> Backend for RawBackend<D> {
    fn features(&self) -> &FeatureSet {
        &self.driver.info().features
    }

    fn pci_address(&self) -> Option<crate::pci::PciAddress> {
        self.driver.info().pci
    }

    fn alloc(&self, bytes: usize) -> Result<BufId> {
        let m = self.driver.alloc(bytes as u64, MemKind::Device)?;
        let (addr, size) = (self.driver.addr(&m), self.driver.size(&m));
        let mut m = Some(m);
        let r = self.with(|s| {
            Ok(BufId(s.bufs.insert(Buf {
                mem: m.take().expect("taken once"),
                addr,
                size,
                last: [0; MAX_TIMELINES],
            })))
        });
        if let Some(m) = m {
            self.driver.free(m);
        }
        r
    }

    fn free(&self, id: BufId) {
        let mut g = self.lock();
        let Some(s) = g.as_mut() else { return };
        if let Some(b) = s.bufs.remove(id.0) {
            if self.open(&b.last, None).is_empty() || self.lost.load(Ordering::Relaxed) {
                self.driver.free(b.mem);
            } else {
                s.deferred.push((b.last, b.mem));
            }
        }
    }

    fn upload(&self, id: BufId, offset: usize, src: &[u8]) -> Result<Fence> {
        self.with(|s| span(offset, src.len(), s.bufs.get(id.0)?.size))?;
        if src.is_empty() {
            return Ok(self.host_fence());
        }
        match self.driver.info().copies {
            Copies::Engine(t) => {
                let (mut first, mut last) = (0, 0);
                for (i, piece) in src.chunks(self.limits.chunk).enumerate() {
                    last = self.upload_chunk(t, id, offset + i * self.limits.chunk, piece)?;
                    if i == 0 {
                        first = last;
                    }
                }
                let at = |value| Point { timeline: t, value };
                Ok(self.span(at(first), at(last)))
            }
            Copies::Cpu => {
                self.idle(id)?;
                let v = self.with(|s| self.cpu_view(&s.bufs.get(id.0)?.mem))?;
                v.write_bytes(offset, src);
                Ok(self.host_fence())
            }
            Copies::HostIo => {
                self.idle(id)?;
                self.with(|s| {
                    let State { q, bufs, .. } = s;
                    let b = bufs.get(id.0)?;
                    self.driver
                        .host_io(q, &b.mem, offset as u64, HostIo::Write(src))
                })?;
                Ok(self.host_fence())
            }
        }
    }

    fn download(&self, id: BufId, offset: usize, len: usize) -> Result<Fence> {
        self.with(|s| span(offset, len, s.bufs.get(id.0)?.size))?;
        let host = |out: Vec<u8>| {
            let f = self.host_fence();
            self.with(|s| {
                s.downloads.insert(f.0, Staged::Host(out));
                Ok(f)
            })
        };
        if len == 0 {
            return host(Vec::new());
        }
        match self.driver.info().copies {
            Copies::Engine(t) => self.download_staged(t, id, offset, len),
            Copies::Cpu => {
                self.idle(id)?;
                let v = self.with(|s| self.cpu_view(&s.bufs.get(id.0)?.mem))?;
                let mut out = vec![0; len];
                v.read_bytes(offset, &mut out);
                host(out)
            }
            Copies::HostIo => {
                self.idle(id)?;
                let mut out = vec![0; len];
                self.with(|s| {
                    let State { q, bufs, .. } = s;
                    let b = bufs.get(id.0)?;
                    self.driver
                        .host_io(q, &b.mem, offset as u64, HostIo::Read(&mut out))
                })?;
                host(out)
            }
        }
    }

    fn take_download(&self, fence: Fence, dst: &mut [u8]) -> Result<()> {
        let staged = self
            .with(|s| Ok(s.downloads.remove(&fence.0)))?
            .ok_or_else(|| Error::InvalidArgument("unknown download".into()))?;
        match staged {
            Staged::Host(out) => {
                if out.len() != dst.len() {
                    return Err(Error::InvalidArgument("download size mismatch".into()));
                }
                dst.copy_from_slice(&out);
                Ok(())
            }
            Staged::Device { pieces, point } => {
                let len: usize = pieces.iter().map(|p| p.2).sum();
                let r = self.wait_point(point, COPY_WAIT).and_then(|()| {
                    if len != dst.len() {
                        return Err(Error::InvalidArgument("download size mismatch".into()));
                    }
                    let mut at = 0;
                    for (m, _, n) in &pieces {
                        self.cpu_view(m)?.read_bytes(0, &mut dst[at..at + n]);
                        at += n;
                    }
                    Ok(())
                });
                if r.is_ok() || !matches!(r, Err(Error::DeviceLost | Error::Timeout(_))) {
                    self.give_back_unlocked(
                        pieces.into_iter().map(|(m, size, _)| (m, size)).collect(),
                    );
                } else {
                    // The copy may still write into the staging: keep it
                    // until the device is gone.
                    let mut g = self.lock();
                    if let Some(s) = g.as_mut() {
                        for (m, size, _) in pieces {
                            s.retire.push((point, m, size));
                        }
                    }
                }
                r
            }
        }
    }

    fn supports(&self, key: &KernelKey) -> bool {
        key.tier == Tier::Emulated && supported(key.sig)
    }

    fn load_kernel(&self, key: &KernelKey) -> Result<KernelId> {
        if !self.supports(key) {
            return Err(Error::Unsupported(format!(
                "{} on {}",
                key.name,
                key.tier.name()
            )));
        }
        self.with(|s| {
            if let Some(i) = s.kernels.iter().position(|k| *k == key.sig) {
                return Ok(KernelId(i as u64));
            }
            s.kernels.push(key.sig);
            Ok(KernelId(s.kernels.len() as u64 - 1))
        })
    }

    fn dispatch(&self, kernel: KernelId, args: &[Arg]) -> Result<Fence> {
        let launches = self.lowered(kernel, args)?;
        self.launch(&launches)
    }

    fn dispatch_batch(&self, cmds: &[(KernelId, &[Arg])]) -> Result<Fence> {
        if cmds.is_empty() {
            return Err(Error::InvalidArgument("empty command list".into()));
        }
        let mut launches = Vec::new();
        for (k, a) in cmds {
            launches.extend(self.lowered(*k, a)?);
        }
        self.launch(&launches)
    }

    fn wait(&self, fence: Fence, timeout: Duration) -> Result<()> {
        let Some(p) = self.decode(fence)? else {
            return Ok(());
        };
        self.wait_point(p, timeout)?;
        // Give back what this completed, if nobody holds the lock.
        if let Ok(mut g) = self.state.try_lock()
            && let Some(s) = g.as_mut()
        {
            self.reap(s);
        }
        Ok(())
    }

    fn elapsed(&self, fence: Fence) -> Option<Duration> {
        let last = self.decode(fence).ok()??;
        let first = self
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|(f, _)| *f == fence.0)
            .map(|&(_, first)| first);
        match first {
            Some(first) => self.driver.elapsed_between(first, last),
            None => self.driver.elapsed(last),
        }
    }

    #[cfg(target_os = "linux")]
    fn export_dmabuf(&self, id: BufId) -> Result<OwnedFd> {
        self.with(|s| self.driver.export(&s.bufs.get(id.0)?.mem))
    }

    #[cfg(target_os = "linux")]
    fn import_dmabuf(&self, fd: BorrowedFd<'_>, bytes: usize) -> Result<BufId> {
        let size = crate::runtime::dmabuf::size(fd)?;
        if size < bytes {
            return Err(Error::InvalidArgument(format!(
                "dma-buf of {size} bytes for {bytes}"
            )));
        }
        let m = self.driver.import(fd, size as u64)?;
        let addr = self.driver.addr(&m);
        let mut m = Some(m);
        let r = self.with(|s| {
            Ok(BufId(s.bufs.insert(Buf {
                mem: m.take().expect("taken once"),
                addr,
                size: size as u64,
                last: [0; MAX_TIMELINES],
            })))
        });
        if let Some(m) = m {
            self.driver.free(m);
        }
        r
    }

    #[cfg(target_os = "linux")]
    fn export_sync_file(&self, fence: Fence) -> Option<OwnedFd> {
        self.driver.sync_file(self.decode(fence).ok()??)
    }
}

impl<D: Driver> Drop for RawBackend<D> {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let Some(mut s) = state else { return };
        if !self.lost.load(Ordering::Relaxed) {
            for (t, &value) in (0u8..).zip(&s.latest) {
                if value > 0 {
                    let _ = self.driver.wait(Point { timeline: t, value }, DRAIN);
                }
            }
        }
        let d = &self.driver;
        for b in s.bufs.drain() {
            d.free(b.mem);
        }
        for (_, m, _) in s.retire {
            d.free(m);
        }
        for (_, m) in s.deferred {
            d.free(m);
        }
        for (_, staged) in s.downloads {
            if let Staged::Device { pieces, .. } = staged {
                for (m, _, _) in pieces {
                    d.free(m);
                }
            }
        }
        for m in s.pool.drain() {
            d.free(m);
        }
        d.close(s.q);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fences_name_their_timeline_and_value() {
        let f = encode(Point {
            timeline: 2,
            value: 0x4d,
        });
        assert_eq!(f.0, (3 << 56) | 0x4d);
        assert_eq!(f.0 >> SHIFT, 3);
    }
}
