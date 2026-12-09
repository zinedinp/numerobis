//! A [`Transport`] in host memory for the driver's tests: buffer objects
//! are host blocks at the VAs the driver chose, and a submission is decoded
//! with the encoder's test decoder and checked instead of run.
//!
//! Recorded as violations ([`Fake::violations`]):
//! - allocations that are unaligned, outside the VA range or overlapping;
//! - a batch, descriptor, payload or post-sync write outside allocated
//!   memory, a `STATE_BASE_ADDRESS` base other than the window, a
//!   descriptor whose kernel start is outside allocated memory;
//! - a batch or its state written again, or freed, while its submission
//!   is still in flight.
//!
//! A submission "completes" by doing its post-sync writes: timestamps from
//! a fake clock ([`TICKS`] per write), immediate data as is. Up to
//! [`Fake::in_flight`] submissions stay pending; [`wait`](Transport::wait)
//! completes everything up to the value it waits for.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::intel::cmd::gen12::InterfaceDescriptorData;
use crate::intel::cmd::{PipeControl, PostSync};
use crate::intel::encode::tests::{Cmd, decode};
use crate::intel::platform::Gen;
use crate::intel::transport::{Engine, Ip, Place, Transport, TransportInfo};
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;

/// Timestamp ticks between two post-sync timestamp writes.
pub(crate) const TICKS: u64 = 1920;
/// The fake's timestamp frequency: [`TICKS`] are 100 µs.
pub(crate) const HZ: u64 = 19_200_000;
/// The fake's VA range and alignment.
pub(crate) const VA_START: u64 = 1 << 32;
pub(crate) const ALIGN: u64 = 64 << 10;

/// A buffer object of the fake.
#[derive(Debug)]
pub(crate) struct FakeBo {
    va: u64,
    bytes: u64,
    cpu: bool,
}

/// Host memory, qword aligned, owned through its pointer.
struct Block {
    ptr: *mut u64,
    words: usize,
}

// SAFETY: plain memory; the driver orders its accesses with submissions.
unsafe impl Send for Block {}

impl Block {
    fn new(bytes: u64) -> Block {
        let words = usize::try_from(bytes / 8).expect("test sizes");
        let b: Box<[u64]> = vec![0; words].into_boxed_slice();
        Block {
            ptr: Box::into_raw(b).cast::<u64>(),
            words,
        }
    }

    fn view(&self) -> View {
        View {
            ptr: self.ptr.cast::<u8>(),
            len: self.words * 8,
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let raw = core::ptr::slice_from_raw_parts_mut(self.ptr, self.words);
        // SAFETY: made by `Box::into_raw` of a slice of this length.
        drop(unsafe { Box::from_raw(raw) });
    }
}

/// One decoded submission.
#[derive(Debug)]
pub(crate) struct Submission {
    pub(crate) value: u64,
    pub(crate) batch_va: u64,
    pub(crate) cmds: Vec<Cmd>,
}

/// A submission not completed yet.
struct Pending {
    value: u64,
    /// `(va, bytes)` the device reads: the batch, descriptors, payloads.
    reads: Vec<(u64, Vec<u8>)>,
    writes: Vec<(u64, PostSync)>,
}

#[derive(Default)]
struct State {
    last: u64,
    pending: VecDeque<Pending>,
    log: Vec<Submission>,
}

/// The fake transport.
pub(crate) struct Fake {
    info: TransportInfo,
    generation: Gen,
    mem: Mutex<BTreeMap<u64, Block>>,
    state: Mutex<State>,
    completed: AtomicU64,
    clock: AtomicU64,
    /// Submissions left pending before the oldest completes by itself.
    pub(crate) in_flight: AtomicUsize,
    /// Waits that had to complete something.
    pub(crate) waits: AtomicUsize,
    violations: Mutex<Vec<String>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Little-endian dwords of `bytes` (a whole number of them).
pub(crate) fn dwords(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.0 + b.1 && b.0 < a.0 + a.1
}

impl Fake {
    /// An Xe-LP-like device (IP `ip`) without a copy engine: 96 EUs, the
    /// render engine for compute, 1 TiB of VA from 4 GiB.
    pub(crate) fn new(ip: Ip) -> Fake {
        Fake {
            info: TransportInfo {
                name: "Fake Intel GPU".into(),
                driver: "fake".into(),
                device_id: 0x9a49,
                revision: 1,
                ip,
                timestamp_hz: HZ,
                va: VA_START..1 << 40,
                va_align: ALIGN,
                vram: 0,
                eus: 96,
                copy_engine: false,
                render_compute: true,
                pci: None,
            },
            generation: Gen::of(ip).unwrap_or(Gen::Gen12),
            mem: Mutex::new(BTreeMap::new()),
            state: Mutex::new(State::default()),
            completed: AtomicU64::new(0),
            clock: AtomicU64::new(1_000_000),
            in_flight: AtomicUsize::new(0),
            waits: AtomicUsize::new(0),
            violations: Mutex::new(Vec::new()),
        }
    }

    /// As [`new`](Self::new) with other info.
    pub(crate) fn with_info(ip: Ip, f: impl FnOnce(&mut TransportInfo)) -> Fake {
        let mut fake = Fake::new(ip);
        f(&mut fake.info);
        fake
    }

    pub(crate) fn violations(&self) -> Vec<String> {
        lock(&self.violations).clone()
    }

    fn violation(&self, what: String) {
        lock(&self.violations).push(what);
    }

    /// Runs `f` over the decoded submissions.
    pub(crate) fn submissions<R>(&self, f: impl FnOnce(&[Submission]) -> R) -> R {
        f(&lock(&self.state).log)
    }

    /// Bytes `va..va + len` of one allocation, if they are allocated.
    pub(crate) fn read(&self, va: u64, len: u64) -> Option<Vec<u8>> {
        let mem = lock(&self.mem);
        let (&start, block) = mem.range(..=va).next_back()?;
        let off = usize::try_from(va - start).ok()?;
        let len = usize::try_from(len).ok()?;
        if off.checked_add(len)? > block.words * 8 {
            return None;
        }
        let mut out = vec![0; len];
        block.view().read_bytes(off, &mut out);
        Some(out)
    }

    fn write64(&self, va: u64, v: u64) -> bool {
        let mem = lock(&self.mem);
        let Some((&start, block)) = mem.range(..=va).next_back() else {
            return false;
        };
        let Ok(off) = usize::try_from(va - start) else {
            return false;
        };
        if off + 8 > block.words * 8 {
            return false;
        }
        block.view().write64(off, v);
        true
    }

    /// Reads `len` bytes at `va` for submission checks, or records why not.
    fn fetch(
        &self,
        what: &str,
        va: u64,
        len: u64,
        reads: &mut Vec<(u64, Vec<u8>)>,
    ) -> Option<Vec<u8>> {
        let window = self.info.va.start;
        if va < window || va + len > window + (1 << 32) {
            self.violation(format!("{what} at {va:#x} outside the window"));
            return None;
        }
        let Some(bytes) = self.read(va, len) else {
            self.violation(format!("{what} at {va:#x} (+{len:#x}) not allocated"));
            return None;
        };
        reads.push((va, bytes.clone()));
        Some(bytes)
    }

    /// Checks one decoded batch; returns what the device would read and
    /// the post-sync writes.
    fn check(&self, cmds: &[Cmd], reads: &mut Vec<(u64, Vec<u8>)>) -> Vec<(u64, PostSync)> {
        let w = self.info.va.start;
        let mut writes = Vec::new();
        for c in cmds {
            match c {
                Cmd::Sba12(s) => {
                    let bases = [s.general, s.surface, s.dynamic, s.indirect, s.instruction];
                    if bases.iter().any(|b| b.address != w) {
                        self.violation(format!("STATE_BASE_ADDRESS not at the window: {s:?}"));
                    }
                }
                Cmd::Idl(l) => {
                    let va = w + u64::from(l.offset);
                    if let Some(d) = self.fetch("descriptor", va, u64::from(l.length), reads) {
                        let dws = dwords(&d);
                        let idd = InterfaceDescriptorData::unpack(&dws).expect("descriptor");
                        if self.read(w + idd.kernel_start, 64).is_none() {
                            self.violation(format!(
                                "kernel start {:#x} not allocated",
                                idd.kernel_start
                            ));
                        }
                    }
                }
                Cmd::Curbe(l) if l.length > 0 => {
                    let va = w + u64::from(l.offset);
                    self.fetch("CURBE", va, u64::from(l.length), reads);
                }
                Cmd::Gpgpu(g) if g.indirect_length > 0 => {
                    let va = w + u64::from(g.indirect_offset);
                    self.fetch("indirect data", va, u64::from(g.indirect_length), reads);
                }
                Cmd::PipeControl(PipeControl {
                    post_sync, address, ..
                }) if *post_sync != PostSync::None => {
                    if !address.is_multiple_of(8) || self.read(*address, 8).is_none() {
                        self.violation(format!("post-sync write to {address:#x}"));
                    }
                    writes.push((*address, *post_sync));
                }
                _ => {}
            }
        }
        writes
    }

    /// Does the device's writes of the oldest pending submission.
    fn complete_one(&self, s: &mut State) {
        let Some(p) = s.pending.pop_front() else {
            return;
        };
        for (va, bytes) in &p.reads {
            if self.read(*va, bytes.len() as u64).as_ref() != Some(bytes) {
                self.violation(format!(
                    "submission {}: {va:#x} changed while in flight",
                    p.value
                ));
            }
        }
        for (va, w) in p.writes {
            let v = match w {
                PostSync::Timestamp => self.clock.fetch_add(TICKS, Ordering::Relaxed) + TICKS,
                PostSync::Immediate(v) => v,
                PostSync::None => continue,
            };
            self.write64(va, v);
        }
        self.completed.store(p.value, Ordering::Release);
    }
}

impl Transport for Fake {
    type Bo = FakeBo;

    fn info(&self) -> &TransportInfo {
        &self.info
    }

    fn alloc(&self, bytes: u64, _place: Place, va: u64, cpu: bool) -> Result<FakeBo> {
        let a = self.info.va_align;
        let inside = va >= self.info.va.start && va + bytes <= self.info.va.end;
        let mut mem = lock(&self.mem);
        let taken = mem
            .iter()
            .any(|(&s, b)| overlaps((s, b.words as u64 * 8), (va, bytes)));
        if bytes == 0 || !bytes.is_multiple_of(a) || !va.is_multiple_of(a) || !inside || taken {
            drop(mem);
            self.violation(format!("allocation of {bytes:#x} at {va:#x}"));
            return Err(Error::InvalidArgument("fake allocation".into()));
        }
        mem.insert(va, Block::new(bytes));
        Ok(FakeBo { va, bytes, cpu })
    }

    fn free(&self, bo: FakeBo) {
        let s = lock(&self.state);
        for p in &s.pending {
            if p.reads
                .iter()
                .any(|(va, b)| overlaps((*va, b.len() as u64), (bo.va, bo.bytes)))
            {
                self.violation(format!(
                    "{:#x} freed while submission {} reads it",
                    bo.va, p.value
                ));
            }
        }
        drop(s);
        lock(&self.mem).remove(&bo.va);
    }

    fn cpu(&self, bo: &FakeBo) -> Option<View> {
        let mem = lock(&self.mem);
        bo.cpu.then(|| mem.get(&bo.va).map(Block::view)).flatten()
    }

    fn submit(
        &self,
        engine: Engine,
        batch_va: u64,
        len: u32,
        after: &[(Engine, u64)],
    ) -> Result<u64> {
        if engine != Engine::Compute || !after.is_empty() {
            self.violation(format!("submit on {engine:?} after {after:?}"));
        }
        let mut reads = Vec::new();
        let Some(bytes) = self.fetch("batch", batch_va, u64::from(len), &mut reads) else {
            return Err(Error::InvalidArgument("fake batch".into()));
        };
        let dws = dwords(&bytes);
        let cmds = decode(&dws, self.generation);
        let end = cmds.iter().position(|c| *c == Cmd::End);
        if end.is_none_or(|at| cmds[at + 1..].iter().any(|c| *c != Cmd::Noop)) {
            self.violation(format!(
                "batch at {batch_va:#x} does not end in MI_BATCH_BUFFER_END"
            ));
        }
        let writes = self.check(&cmds, &mut reads);
        let mut s = lock(&self.state);
        for p in &s.pending {
            let busy = p.reads.iter().any(|(pva, pb)| {
                reads
                    .iter()
                    .any(|(va, b)| overlaps((*pva, pb.len() as u64), (*va, b.len() as u64)))
            });
            if busy {
                self.violation(format!(
                    "batch at {batch_va:#x} reuses memory of submission {}",
                    p.value
                ));
            }
        }
        s.last += 1;
        let value = s.last;
        s.pending.push_back(Pending {
            value,
            reads,
            writes,
        });
        s.log.push(Submission {
            value,
            batch_va,
            cmds,
        });
        while s.pending.len() > self.in_flight.load(Ordering::Relaxed) {
            self.complete_one(&mut s);
        }
        Ok(value)
    }

    fn done(&self, _engine: Engine, value: u64) -> bool {
        self.completed.load(Ordering::Acquire) >= value
    }

    fn wait(&self, _engine: Engine, value: u64, _timeout: Duration) -> Result<()> {
        let mut s = lock(&self.state);
        if value > s.last {
            return Err(Error::InvalidArgument(format!(
                "wait for {value}, submitted {}",
                s.last
            )));
        }
        if self.completed.load(Ordering::Acquire) < value {
            self.waits.fetch_add(1, Ordering::Relaxed);
        }
        while self.completed.load(Ordering::Acquire) < value {
            self.complete_one(&mut s);
        }
        Ok(())
    }

    fn close(&self) {}
}
