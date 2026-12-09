//! [`Driver`] over tt-kmd: device buffers in DRAM, the Emulated kernels run
//! on the BRISC core of one Tensix tile (`kernels/bin/tt`).
//!
//! First version, deliberately simple:
//! - buffers live in DRAM channel 0; the host moves bytes through a TLB
//!   window ([`HostIo`]), the card has no copy timeline;
//! - one launch at a time, synchronous: the core's runtime pulls every
//!   argument buffer into its L1 over the `NoC`, runs the kernel over all
//!   work items, and writes the buffers back, so a launch's buffers must
//!   fit the L1 staging area (~1.4 MiB);
//! - one Tensix core, scalar soft-float. Spreading work items over the 140
//!   cores and the FPU (matrix) tier are the next steps.
//!
//! The opened core stays owned by this process (one backend instance per
//! card, shared by every `Device`); closing puts the core back into reset.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::Tier as TtTier;
use super::card::{Arch, Card, Noc};
use crate::engine::{Access, DeviceClass, Engine, FeatureSet};
use crate::loader::elf::Elf;
use crate::runtime::abi::SYMBOLS;
use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;
use crate::runtime::raw::alloc::Ranges;
use crate::runtime::raw::driver::{Copies, Driver, HostIo, Info, Item, MemKind, Point, Word, Work};
use crate::tiers::Tier;

static BLACKHOLE: &[u8] = include_bytes!("../../kernels/bin/tt/blackhole-emulated.elf");

/// Tensix debug register: soft reset of the five baby RISC-V cores.
const SOFT_RESET: u64 = 0xFFB1_21B0;
const RESET_ALL: u32 = (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 18);
/// BRISC running, NCRISC and TRISC0..2 held in reset.
const RUN_BRISC: u32 = RESET_ALL & !(1 << 11);

/// L1 layout shared with `kernels/tt/tensix.ld` and `runtime.c`.
const MAILBOX: u64 = 0x18000;
const STAGING: u64 = 0x20000;
const L1_SIZE: u64 = 0x18_0000;
const MAX_ARGS: usize = 16;
const MAX_BUFS: usize = 8;
/// Mailbox field offsets.
const MB_SEQ: u64 = 0;
const MB_DONE: u64 = 4;
const MB_STATUS: u64 = 8;
const MB_KERNEL: u64 = 12;

/// DRAM channel 0 endpoint (`NoC` 0) and the range handed out.
const DRAM_XY: (u16, u16) = (0, 0);
const DRAM_BASE: u64 = 64 << 20;
/// Channel size the firmware exposes (4 GiB minus 16 MiB reserved at the top).
const DRAM_END: u64 = 4_278_190_080;
const ALIGN: u64 = 64;
/// Scalar soft-float on one core: generous, scales with the work.
const LAUNCH_TIMEOUT: Duration = Duration::from_secs(60);

/// Tensix tile used by default (`NoC` 0 coordinates). Never probe tiles by
/// reading them: a `NoC` read to a harvested or non-Tensix tile can hang the
/// Blackhole `NoC` (and with it the ARC), which only a reset clears.
/// `NUMEROBIS_TT_CORE=x,y` picks another tile.
const DEFAULT_CORE: (u16, u16) = (1, 2);

pub(super) fn core_from_env() -> Result<(u16, u16)> {
    let Some(v) = std::env::var_os("NUMEROBIS_TT_CORE") else {
        return Ok(DEFAULT_CORE);
    };
    let v = v.to_string_lossy();
    let parsed = v
        .split_once(',')
        .and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?)));
    parsed.ok_or_else(|| Error::InvalidArgument(format!("NUMEROBIS_TT_CORE={v}: expected x,y")))
}

fn xy(x: u16, y: u16) -> u32 {
    (u32::from(y) << 6) | u32::from(x)
}

/// A DRAM buffer.
#[derive(Debug)]
pub(crate) struct Dram {
    addr: u64,
    size: u64,
}

/// What the core's lock owns: the `NoC` windows and the mailbox sequence.
pub(crate) struct TtQueues {
    noc: Noc,
    seq: u32,
    next: u64,
}

/// One Blackhole card on the raw path.
pub(crate) struct TtDriver {
    info: Info,
    core: (u16, u16),
    dram: Mutex<Ranges>,
    completed: AtomicU64,
    _card: Card,
}

impl TtDriver {
    /// Opens the card at `path` and starts the Emulated kernels on one Tensix core.
    ///
    /// # Errors
    ///
    /// [`Error::DeviceLost`] when the ARC firmware is not alive or the
    /// core does not answer, [`Error::Unsupported`] for a card other
    /// than Blackhole, [`Error::InvalidArgument`] for a malformed
    /// `NUMEROBIS_TT_CORE`, [`Error::BadBinary`] for a kernel image that
    /// overlaps the mailbox; [`Error::Os`] for failed driver calls.
    pub(crate) fn open(path: &str) -> Result<(TtDriver, TtQueues)> {
        if !super::card::arc_alive(path) {
            return Err(Error::DeviceLost);
        }
        let card = Card::open(path)?;
        if card.arch != Arch::Blackhole {
            return Err(Error::Unsupported(
                "Wormhole on the raw path (Blackhole only so far)".into(),
            ));
        }
        let mut noc = Noc::new(&card)?;
        let core = core_from_env()?;
        let (x, y) = core;
        if noc.read32(x, y, SOFT_RESET)? == u32::MAX {
            return Err(Error::DeviceLost);
        }
        // Load the image while all five cores are held in reset.
        noc.write32(x, y, SOFT_RESET, RESET_ALL)?;
        let elf = Elf::parse(BLACKHOLE)?;
        for s in elf
            .sections
            .iter()
            .filter(|s| s.flags & 2 != 0 && s.size > 0)
        {
            if s.addr + s.size > MAILBOX {
                return Err(Error::BadBinary(format!("{} overlaps the mailbox", s.name)));
            }
            if s.kind == 8 {
                noc.write(x, y, s.addr, &vec![0; s.size as usize])?;
            } else {
                noc.write(x, y, s.addr, s.data)?;
            }
        }
        noc.write(x, y, MAILBOX, &[0; 16])?;
        noc.write32(x, y, SOFT_RESET, RUN_BRISC)?;

        let (a, b, c) = card.driver;
        let info = Info {
            features: FeatureSet {
                name: format!("Tenstorrent Blackhole ({}, core {x}-{y})", card.pci),
                class: DeviceClass::Accel,
                driver: format!("tenstorrent {a}.{b}.{c} (raw tt-kmd)"),
                engines: vec![(Engine::Matrix, Access::Raw), (Engine::Copy, Access::Raw)],
                tiers: vec![Tier::Emulated, Tier::Tt(TtTier::Blackhole)],
            },
            timelines: 1,
            compute: 0,
            copies: Copies::HostIo,
            pci: card.pci.parse().ok(),
        };
        let driver = TtDriver {
            info,
            core,
            dram: Mutex::new(Ranges::new(DRAM_BASE, DRAM_END - DRAM_BASE, ALIGN)),
            completed: AtomicU64::new(0),
            _card: card,
        };
        Ok((
            driver,
            TtQueues {
                noc,
                seq: 0,
                next: 0,
            },
        ))
    }

    /// Runs one launch to completion on the core.
    fn launch(&self, q: &mut TtQueues, item: &Item) -> Result<()> {
        let symbol = item.symbol;
        let kernel = SYMBOLS
            .iter()
            .position(|&k| k == symbol)
            .ok_or_else(|| Error::BadBinary(format!("missing kernel {symbol}")))?;
        if item.words.len() > MAX_ARGS {
            return Err(Error::InvalidArgument(format!(
                "{symbol}: too many arguments"
            )));
        }
        // Stage every distinct buffer argument in L1.
        let mut bufs: Vec<(u64, u64, u64)> = Vec::new(); // (l1, dram, bytes)
        let mut words = [0u32; MAX_ARGS];
        let mut at = STAGING;
        for (i, w) in item.words.iter().enumerate() {
            words[i] = match *w {
                Word::Buf { addr, bytes } => {
                    if let Some(&(l1, _, _)) = bufs.iter().find(|e| e.1 == addr) {
                        l1 as u32
                    } else {
                        let l1 = at;
                        at = (at + bytes).next_multiple_of(ALIGN);
                        if at > L1_SIZE || bufs.len() == MAX_BUFS {
                            return Err(Error::Unsupported(format!(
                                "{symbol}: buffers exceed the {} KiB L1 staging area",
                                (L1_SIZE - STAGING) >> 10
                            )));
                        }
                        bufs.push((l1, addr, bytes));
                        l1 as u32
                    }
                }
                Word::B32(v) => v,
            };
        }
        let mut mb: Vec<u32> = vec![kernel as u32, item.items, item.words.len() as u32];
        mb.extend_from_slice(&words);
        mb.push(bufs.len() as u32);
        let dram = xy(DRAM_XY.0, DRAM_XY.1);
        for &(l1, addr, bytes) in &bufs {
            // Writes back every staged buffer (inputs come back unchanged).
            mb.extend_from_slice(&[
                l1 as u32,
                addr as u32,
                (addr >> 32) as u32,
                bytes as u32,
                dram,
                1,
            ]);
        }
        let bytes: Vec<u8> = mb.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (x, y) = self.core;
        q.noc.write(x, y, MAILBOX + MB_KERNEL, &bytes)?;
        q.seq = q.seq.wrapping_add(1);
        q.noc.write32(x, y, MAILBOX + MB_SEQ, q.seq)?;
        let t0 = Instant::now();
        loop {
            let done = q.noc.read32(x, y, MAILBOX + MB_DONE)?;
            if done == q.seq {
                break;
            }
            // All ones: the card stopped answering. Every further MMIO read
            // would stall a CPU core for the PCIe completion timeout.
            if done == u32::MAX {
                return Err(Error::DeviceLost);
            }
            if t0.elapsed() > LAUNCH_TIMEOUT {
                return Err(Error::Timeout(LAUNCH_TIMEOUT));
            }
            std::thread::yield_now();
        }
        match q.noc.read32(x, y, MAILBOX + MB_STATUS)? {
            0 => Ok(()),
            e => Err(Error::BadBinary(format!("{symbol}: runtime status {e}"))),
        }
    }
}

impl Driver for TtDriver {
    type Mem = Dram;
    type Queues = TtQueues;

    fn info(&self) -> &Info {
        &self.info
    }

    fn alloc(&self, bytes: u64, _: MemKind) -> Result<Dram> {
        let addr = self
            .dram
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .alloc(bytes)
            .ok_or(Error::OutOfMemory {
                requested: usize::try_from(bytes).unwrap_or(usize::MAX),
            })?;
        Ok(Dram { addr, size: bytes })
    }

    fn free(&self, mem: Dram) {
        self.dram
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .release(mem.addr, mem.size);
    }

    fn addr(&self, mem: &Dram) -> u64 {
        mem.addr
    }

    fn size(&self, mem: &Dram) -> u64 {
        mem.size
    }

    fn cpu(&self, _: &Dram) -> Option<View> {
        None
    }

    fn has_kernel(&self, symbol: &str) -> bool {
        SYMBOLS.contains(&symbol)
    }

    fn submit(&self, q: &mut TtQueues, _: u8, work: Work<'_>, _: &[Point]) -> Result<u64> {
        match work {
            Work::Nop => {}
            Work::Launch(items) => {
                for item in items {
                    self.launch(q, item)?;
                }
            }
            Work::Copy(_) => {
                return Err(Error::Unsupported(
                    "device-side copies on Tenstorrent".into(),
                ));
            }
        }
        q.next += 1;
        self.completed.store(q.next, Ordering::Release);
        Ok(q.next)
    }

    fn host_io(&self, q: &mut TtQueues, mem: &Dram, offset: u64, io: HostIo<'_>) -> Result<()> {
        let at = mem.addr + offset;
        match io {
            HostIo::Write(src) => {
                if !offset.is_multiple_of(4) {
                    return Err(Error::InvalidArgument(
                        "upload offset must be 4-byte aligned".into(),
                    ));
                }
                // Whole words: the tail word is read-modify-written.
                let mut data = src.to_vec();
                let tail = data.len() % 4;
                if tail != 0 {
                    let end = at + (data.len() - tail) as u64;
                    let mut w = [0u8; 4];
                    q.noc.read(DRAM_XY.0, DRAM_XY.1, end, &mut w)?;
                    data.extend_from_slice(&w[tail..]);
                }
                q.noc.write(DRAM_XY.0, DRAM_XY.1, at, &data)
            }
            HostIo::Read(dst) => q.noc.read(DRAM_XY.0, DRAM_XY.1, at, dst),
        }
    }

    fn done(&self, p: Point) -> bool {
        p.value <= self.completed.load(Ordering::Acquire)
    }

    fn wait(&self, p: Point, _: Duration) -> Result<()> {
        // Every submission completed before it returned.
        if self.done(p) {
            Ok(())
        } else {
            Err(Error::InvalidArgument("not a fence of this device".into()))
        }
    }

    fn elapsed(&self, _: Point) -> Option<Duration> {
        None
    }

    fn close(&self, mut q: TtQueues) {
        let (x, y) = self.core;
        let _ = q.noc.write32(x, y, SOFT_RESET, RESET_ALL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dram_is_handed_out_aligned_and_merged_back() {
        let mut d = Ranges::new(DRAM_BASE, DRAM_END - DRAM_BASE, ALIGN);
        let a = d.alloc(1).unwrap();
        let b = d.alloc(100).unwrap();
        assert_eq!((a, b), (DRAM_BASE, DRAM_BASE + 64));
        d.release(a, 1);
        d.release(b, 100);
        assert_eq!(d, Ranges::new(DRAM_BASE, DRAM_END - DRAM_BASE, ALIGN));
    }
}
