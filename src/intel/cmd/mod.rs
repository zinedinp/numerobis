//! Intel GPU commands, written by hand from Intel's public Programmer's
//! Reference Manuals (PRMs). Each command is a struct with `pack()` into
//! its dwords and `unpack()` back; next to each one stand the PRM volume
//! and pages it was read from.
//!
//! The PRMs used (graphics-for-linux developer reference on intel.com):
//!
//! - "TGL": Intel Iris Xe and UHD Graphics Open Source PRM for the
//!   "Tiger Lake" platform, Revision 2.0 (October 2023), document
//!   IHD-OS-TGL-Vol *-12.21 (Vol 2a `cdrdv2.intel.com/v1/dl/getcontent/703042`,
//!   Vol 2d `703050`, Vol 4 `703057`, Vol 6 `703060`, Vol 8 `703062`,
//!   Vol 9 `703063`).
//! - "ACM": Intel Arc A-Series and Data Center GPU Flex Series Open Source
//!   PRM ("Alchemist/Arctic Sound-M", DG2), document IHD-OS-ACM-Vol *-3.23
//!   (Vol 2a `774473`, Vol 2b `774480`, Vol 2c `774482`, Vol 2d `774485`,
//!   Vol 4 `774496`, Vol 6 `774502`, Vol 8 `774516`, Vol 9 `774517`).
//!
//! The DG1 PRM (IHD-OS-DG1-Vol *-2.21) has the same layouts as TGL for
//! every command here, but no MOCS/PAT table, so DG1 stays refused. No
//! public PRM exists for Xe-LPG (Meteor/Arrow Lake), Xe2 (Lunar Lake,
//! Battlemage) or Xe3 (Panther Lake); see [`gen20`]. `docs/intel-prm-sources.md`
//! lists every document and what remains open.
//!
//! Page numbers are the ones printed in the PDFs' footers.

pub(crate) mod gen12;
pub(crate) mod gen125;
pub(crate) mod gen20;

/// `v` placed at bits `hi:lo`; `v` must fit.
pub(crate) const fn put(v: u32, hi: u32, lo: u32) -> u32 {
    let mask = mask(hi, lo);
    debug_assert!(v <= mask, "field value too wide");
    (v & mask) << lo
}

/// Bits `hi:lo` of `dw`.
pub(crate) const fn get(dw: u32, hi: u32, lo: u32) -> u32 {
    (dw >> lo) & mask(hi, lo)
}

/// Bit `bit` of `dw`.
pub(crate) const fn bit(dw: u32, bit: u32) -> bool {
    (dw >> bit) & 1 == 1
}

/// `1 << bit` if `on`.
pub(crate) const fn flag(on: bool, bit: u32) -> u32 {
    (on as u32) << bit
}

const fn mask(hi: u32, lo: u32) -> u32 {
    if hi - lo == 31 {
        u32::MAX
    } else {
        (1 << (hi - lo + 1)) - 1
    }
}

/// The low dword of a 64-bit value.
#[allow(clippy::cast_possible_truncation, reason = "the low half, by intent")]
pub(crate) const fn lo(v: u64) -> u32 {
    v as u32
}

/// The high dword of a 64-bit value.
pub(crate) const fn hi(v: u64) -> u32 {
    lo(v >> 32)
}

/// Two dwords back into a 64-bit value.
pub(crate) const fn qword(lo: u32, hi: u32) -> u64 {
    ((hi as u64) << 32) | lo as u64
}

/// The first dword of `dws` if it carries `header` in the bits of `mask`
/// and `dws` holds at least `len` dwords.
fn header(dws: &[u32], len: usize, header: u32, mask: u32) -> Option<u32> {
    let dw0 = *dws.first()?;
    (dws.len() >= len && dw0 & mask == header).then_some(dw0)
}

/// `MI_NOOP` (TGL Vol 2a p. 1026, ACM Vol 2a p. 1053; the render-engine form).
///
/// DW0: 31:29 Command Type = 0 (`MI_COMMAND`), 28:23 Opcode = 0, 22
/// Identification Number Register Write Enable, 21:0 Identification Number.
/// Used here only as padding, with both fields 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MiNoop;

impl MiNoop {
    #[allow(clippy::unused_self, reason = "every command packs from a value")]
    pub(crate) const fn pack(self) -> [u32; 1] {
        [0]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 1, 0, u32::MAX).map(|_| Self)
    }
}

/// `MI_BATCH_BUFFER_END` (TGL Vol 2a p. 965, ACM Vol 2a p. 996).
///
/// DW0: 31:29 = 0 (`MI_COMMAND`), 28:23 Opcode = 0Ah; the low bits are
/// End Context (bit 0, TGL) and Predicate Enable (bit 15, ACM), both 0
/// here. `0x0A << 23 = 0x0500_0000`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MiBatchBufferEnd;

impl MiBatchBufferEnd {
    #[allow(clippy::unused_self, reason = "every command packs from a value")]
    pub(crate) const fn pack(self) -> [u32; 1] {
        [0x0A << 23]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 1, 0x0A << 23, u32::MAX).map(|_| Self)
    }
}

/// `MI_STORE_DATA_IMM` with one dword (TGL Vol 2a pp. 1051-1052, ACM Vol 2a
/// pp. 1082-1083).
///
/// DW0: 31:29 = 0, 28:23 Opcode = 20h, 22 Use Global GTT (0: PPGTT), 21
/// Store Qword, 9:0 dword length = 2 (Store Dword). DW1..2 bits 63:2 the
/// address (dword aligned; bit 0 is Core Mode Enable, 0 here). DW3 the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MiStoreDataImm {
    /// PPGTT address, 4-byte aligned.
    pub(crate) address: u64,
    pub(crate) data: u32,
}

const MI_STORE_DATA_IMM: u32 = 0x20 << 23;

impl MiStoreDataImm {
    pub(crate) const fn pack(self) -> [u32; 4] {
        debug_assert!(self.address.is_multiple_of(4));
        [
            MI_STORE_DATA_IMM | 2,
            lo(self.address) & !3,
            hi(self.address),
            self.data,
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 4, MI_STORE_DATA_IMM | 2, u32::MAX)?;
        Some(Self {
            address: qword(dws[1] & !3, dws[2]),
            data: dws[3],
        })
    }
}

/// `MI_STORE_DATA_IMM` with a qword: bit 21 Store Qword set, dword length
/// = 3, the address 8-byte aligned (same pages as [`MiStoreDataImm`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MiStoreDataImmQword {
    /// PPGTT address, 8-byte aligned.
    pub(crate) address: u64,
    pub(crate) data: u64,
}

impl MiStoreDataImmQword {
    pub(crate) const fn pack(self) -> [u32; 5] {
        debug_assert!(self.address.is_multiple_of(8));
        [
            MI_STORE_DATA_IMM | 1 << 21 | 3,
            lo(self.address) & !3,
            hi(self.address),
            lo(self.data),
            hi(self.data),
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 5, MI_STORE_DATA_IMM | 1 << 21 | 3, u32::MAX)?;
        Some(Self {
            address: qword(dws[1] & !3, dws[2]),
            data: qword(dws[3], dws[4]),
        })
    }
}

/// What a `PIPE_CONTROL` writes once its synchronisation completes
/// (DW1 15:14 Post Sync Operation; TGL Vol 2a p. 1126, ACM p. 1161).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PostSync {
    /// 0h No Write.
    None,
    /// 1h Write Immediate Data: the qword to the (8-byte aligned) address.
    Immediate(u64),
    /// 3h Write Timestamp: the 64-bit `TIMESTAMP` register to the
    /// (8-byte aligned) address.
    Timestamp,
}

/// `PIPE_CONTROL` (TGL Vol 2a pp. 1120-1130, ACM Vol 2a pp. 1155-1165).
///
/// The two generations share the header, DW1 and the address/data dwords;
/// they differ in DW0 15:8 and in three DW1 bits, so those are given as
/// raw bits from the generation's constants ([`gen12::pc`],
/// [`gen125::pc`]).
///
/// - DW0: 31:29 Command Type = 3 (GFXPIPE), 28:27 sub-type = 3 (`GFXPIPE_3D`),
///   26:24 Opcode = 2, 23:16 Sub Opcode = 0, 15:8 flags, 7:0 dword
///   length = 4. `3 << 29 | 3 << 27 | 2 << 24 | 4 = 0x7A00_0004`.
/// - DW1: flags, 15:14 Post Sync Operation.
/// - DW2: 31:2 Address (31:3 for qword writes), DW3: Address High.
/// - DW4..5: Immediate Data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PipeControl {
    /// DW0 bits 15:8 only.
    pub(crate) dw0: u32,
    /// DW1 without bits 15:14.
    pub(crate) dw1: u32,
    pub(crate) post_sync: PostSync,
    /// Where the post-sync write goes (PPGTT); 0 with [`PostSync::None`].
    pub(crate) address: u64,
}

const PIPE_CONTROL: u32 = 0x7A00_0004;

impl PipeControl {
    /// A `PIPE_CONTROL` with these flags and no post-sync write.
    pub(crate) const fn flags(dw0: u32, dw1: u32) -> Self {
        Self {
            dw0,
            dw1,
            post_sync: PostSync::None,
            address: 0,
        }
    }

    pub(crate) const fn pack(self) -> [u32; 6] {
        debug_assert!(self.dw0 & !0xFF00 == 0 && self.dw1 & 0xC000 == 0);
        let (op, data) = match self.post_sync {
            PostSync::None => (0, 0),
            PostSync::Immediate(data) => (1, data),
            PostSync::Timestamp => (3, 0),
        };
        [
            PIPE_CONTROL | self.dw0,
            self.dw1 | put(op, 15, 14),
            lo(self.address),
            hi(self.address),
            lo(data),
            hi(data),
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        let dw0 = header(dws, 6, PIPE_CONTROL, 0xFFFF_00FF)?;
        let data = qword(dws[4], dws[5]);
        let post_sync = match get(dws[1], 15, 14) {
            0 => PostSync::None,
            1 => PostSync::Immediate(data),
            3 => PostSync::Timestamp,
            _ => return None,
        };
        Some(Self {
            dw0: dw0 & 0xFF00,
            dw1: dws[1] & !0xC000,
            post_sync,
            address: qword(dws[2], dws[3]),
        })
    }
}

/// One base address of `STATE_BASE_ADDRESS` (TGL Vol 2a pp. 1256-1263,
/// ACM Vol 2a pp. 1294-1301): bits 63:12 the 4 KiB aligned address, 10:4
/// the `MEMORY_OBJECT_CONTROL_STATE` (bits 6:1 of which are the MOCS index;
/// TGL Vol 2d p. 674, ACM Vol 2d p. 745), bit 0 Modify Enable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Base {
    /// 4 KiB aligned.
    pub(crate) address: u64,
    /// The MOCS table index (0..=63); the field holds `index << 1`.
    pub(crate) mocs: u8,
    pub(crate) modify: bool,
}

impl Base {
    pub(crate) const fn pack(self) -> [u32; 2] {
        debug_assert!(self.address.is_multiple_of(4096) && self.mocs < 64);
        [
            lo(self.address) | put(mocs_field(self.mocs), 10, 4) | flag(self.modify, 0),
            hi(self.address),
        ]
    }

    pub(crate) const fn unpack(dws: [u32; 2]) -> Self {
        Self {
            address: qword(dws[0] & !0xFFF, dws[1]),
            mocs: mocs_index(get(dws[0], 10, 4)),
            modify: bit(dws[0], 0),
        }
    }
}

/// `MEMORY_OBJECT_CONTROL_STATE` for a MOCS index: 6:1 the index, 0
/// reserved (TGL Vol 2d p. 674, ACM Vol 2d p. 745).
pub(crate) const fn mocs_field(index: u8) -> u32 {
    (index as u32) << 1
}

/// The MOCS index of a `MEMORY_OBJECT_CONTROL_STATE`.
#[allow(clippy::cast_possible_truncation, reason = "6 bits")]
pub(crate) const fn mocs_index(field: u32) -> u8 {
    ((field >> 1) & 0x3F) as u8
}

/// A buffer size dword of `STATE_BASE_ADDRESS` (DW12..15): 31:12 the size
/// in 4 KiB pages (U20), 0 Modify Enable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Size {
    /// In 4 KiB pages, below `1 << 20`.
    pub(crate) pages: u32,
    pub(crate) modify: bool,
}

impl Size {
    /// The largest size: `0xFFFFF` pages, 4 GiB minus 4 KiB.
    pub(crate) const MAX: Self = Self {
        pages: 0xF_FFFF,
        modify: true,
    };

    pub(crate) const fn pack(self) -> u32 {
        put(self.pages, 31, 12) | flag(self.modify, 0)
    }

    pub(crate) const fn unpack(dw: u32) -> Self {
        Self {
            pages: get(dw, 31, 12),
            modify: bit(dw, 0),
        }
    }
}

#[cfg(test)]
mod tests;
