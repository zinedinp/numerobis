//! Xe-LP (graphics IP 12.0, Tiger Lake): the GPGPU pipe of the render
//! engine, from the TGL PRM (Revision 2.0, IHD-OS-TGL-Vol *-12.21).
//!
//! A dispatch is `MEDIA_VFE_STATE` once, then per kernel
//! `MEDIA_INTERFACE_DESCRIPTOR_LOAD` (an [`InterfaceDescriptorData`] in
//! dynamic state), optionally `MEDIA_CURBE_LOAD`, and `GPGPU_WALKER`.

use super::{Base, Size, bit, flag, get, header, hi, lo, mocs_field, mocs_index, put, qword};

/// `PIPE_CONTROL` flag bits of Xe-LP (TGL Vol 2a pp. 1120-1129).
pub(crate) mod pc {
    /// DW0 bit 9: HDC (and LSC) pipeline flushed, writes coherent in L3.
    pub(crate) const HDC_PIPELINE_FLUSH: u32 = 1 << 9;

    /// DW1 bit 20: the sync waits for all previous flushes (required on
    /// the compute command streamer, p. 1120).
    pub(crate) const CS_STALL: u32 = 1 << 20;
    /// DW1 bit 16.
    pub(crate) const GENERIC_MEDIA_STATE_CLEAR: u32 = 1 << 16;
    /// DW1 bit 12.
    pub(crate) const RENDER_TARGET_CACHE_FLUSH: u32 = 1 << 12;
    /// DW1 bit 7: wait for earlier `PIPE_CONTROL` post-sync writes.
    pub(crate) const PIPE_CONTROL_FLUSH: u32 = 1 << 7;
    /// DW1 bit 5: flush the L3 portion that caches data port writes.
    pub(crate) const DC_FLUSH: u32 = 1 << 5;
    /// DW1 bit 3.
    pub(crate) const CONSTANT_CACHE_INVALIDATE: u32 = 1 << 3;
    /// DW1 bit 2.
    pub(crate) const STATE_CACHE_INVALIDATE: u32 = 1 << 2;
    /// DW1 bit 0.
    pub(crate) const DEPTH_CACHE_FLUSH: u32 = 1 << 0;
}

/// GFXPIPE header: 31:29 Command Type = 3, 28:27 sub-type/Pipeline, 26:24
/// Opcode, 23:16 Sub Opcode.
const fn gfx(sub_type: u32, opcode: u32, sub_opcode: u32) -> u32 {
    3 << 29 | sub_type << 27 | opcode << 24 | sub_opcode << 16
}

/// The pipelines of `PIPELINE_SELECT` 1:0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pipeline {
    ThreeD = 0,
    Media = 1,
    Gpgpu = 2,
}

/// `PIPELINE_SELECT` (TGL Vol 2a pp. 1131-1132).
///
/// DW0: GFXPIPE, sub-type 1 (`GFXPIPE_SINGLE_DW`), Opcode 1
/// (`GFXPIPE_NONPIPELINED`), Sub Opcode 04h: `0x6904_0000`; 15:8 Mask Bits
/// (a bit must be set for the matching bit of 7:0 to change), 1:0
/// Pipeline Selection. Only the selection is modelled; the power-gating
/// bits 6:2 stay masked off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PipelineSelect {
    pub(crate) pipeline: Pipeline,
}

const PIPELINE_SELECT: u32 = gfx(1, 1, 4);

impl PipelineSelect {
    pub(crate) const fn pack(self) -> [u32; 1] {
        [PIPELINE_SELECT | put(0b11, 15, 8) | self.pipeline as u32]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        let dw0 = header(dws, 1, PIPELINE_SELECT | 0b11 << 8, 0xFFFF_FFFC)?;
        Some(Self {
            pipeline: match get(dw0, 1, 0) {
                0 => Pipeline::ThreeD,
                1 => Pipeline::Media,
                2 => Pipeline::Gpgpu,
                _ => return None,
            },
        })
    }
}

/// `STATE_BASE_ADDRESS` of Xe-LP (TGL Vol 2a pp. 1256-1263), 22 dwords.
///
/// - DW0: GFXPIPE, sub-type 0 (`GFXPIPE_COMMON`), Opcode 1, Sub Opcode 01h,
///   7:0 dword length = 14h: `0x6101_0014`.
/// - DW1..2 General, DW4..5 Surface, DW6..7 Dynamic, DW8..9 Indirect
///   Object, DW10..11 Instruction, DW16..17 Bindless Surface, DW19..20
///   Bindless Sampler: each a [`Base`].
/// - DW3: 22:16 Stateless Data Port Access MOCS (no modify bit on Xe-LP).
/// - DW12..15: General, Dynamic, Indirect Object, Instruction Buffer Size
///   ([`Size`]).
/// - DW18: 31:12 Bindless Surface State Size (size-1 in 64-byte units).
/// - DW21: 31:12 Bindless Sampler State Buffer Size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StateBaseAddress {
    pub(crate) general: Base,
    /// MOCS index for stateless data port accesses.
    pub(crate) stateless_mocs: u8,
    pub(crate) surface: Base,
    pub(crate) dynamic: Base,
    pub(crate) indirect: Base,
    pub(crate) instruction: Base,
    pub(crate) general_size: Size,
    pub(crate) dynamic_size: Size,
    pub(crate) indirect_size: Size,
    pub(crate) instruction_size: Size,
    pub(crate) bindless_surface: Base,
    pub(crate) bindless_surface_size: u32,
    pub(crate) bindless_sampler: Base,
    pub(crate) bindless_sampler_size: u32,
}

const STATE_BASE_ADDRESS: u32 = gfx(0, 1, 1) | 0x14;

/// Writes `base` at `dws[at..at + 2]`.
pub(crate) fn put_base(dws: &mut [u32], at: usize, base: Base) {
    dws[at..at + 2].copy_from_slice(&base.pack());
}

/// The [`Base`] at `dws[at..at + 2]`.
pub(crate) const fn get_base(dws: &[u32], at: usize) -> Base {
    Base::unpack([dws[at], dws[at + 1]])
}

impl StateBaseAddress {
    pub(crate) fn pack(self) -> [u32; 22] {
        let mut dws = [0; 22];
        dws[0] = STATE_BASE_ADDRESS;
        put_base(&mut dws, 1, self.general);
        dws[3] = put(mocs_field(self.stateless_mocs), 22, 16);
        put_base(&mut dws, 4, self.surface);
        put_base(&mut dws, 6, self.dynamic);
        put_base(&mut dws, 8, self.indirect);
        put_base(&mut dws, 10, self.instruction);
        dws[12] = self.general_size.pack();
        dws[13] = self.dynamic_size.pack();
        dws[14] = self.indirect_size.pack();
        dws[15] = self.instruction_size.pack();
        put_base(&mut dws, 16, self.bindless_surface);
        dws[18] = put(self.bindless_surface_size, 31, 12);
        put_base(&mut dws, 19, self.bindless_sampler);
        dws[21] = put(self.bindless_sampler_size, 31, 12);
        dws
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 22, STATE_BASE_ADDRESS, u32::MAX)?;
        Some(Self {
            general: get_base(dws, 1),
            stateless_mocs: mocs_index(get(dws[3], 22, 16)),
            surface: get_base(dws, 4),
            dynamic: get_base(dws, 6),
            indirect: get_base(dws, 8),
            instruction: get_base(dws, 10),
            general_size: Size::unpack(dws[12]),
            dynamic_size: Size::unpack(dws[13]),
            indirect_size: Size::unpack(dws[14]),
            instruction_size: Size::unpack(dws[15]),
            bindless_surface: get_base(dws, 16),
            bindless_surface_size: get(dws[18], 31, 12),
            bindless_sampler: get_base(dws, 19),
            bindless_sampler_size: get(dws[21], 31, 12),
        })
    }
}

/// Media pipe header: GFXPIPE, Pipeline 2 (Media), then opcode and sub
/// opcode, 15:0 dword length.
const fn media(opcode: u32, sub_opcode: u32, length: u32) -> u32 {
    gfx(2, opcode, sub_opcode) | length
}

/// `MEDIA_VFE_STATE` (TGL Vol 2a pp. 695-699), 9 dwords.
///
/// - DW0: Media Command Opcode 0, sub-opcode 0, dword length 7:
///   `0x7000_0007`.
/// - DW1: 31:10 Scratch Space Base Pointer, 7:4 Stack Size, 3:0 Per Thread
///   Scratch Space. DW2: 15:0 Scratch Space Base Pointer High.
/// - DW3: 31:16 Maximum Number of Threads (value + 1 threads), 15:8
///   Number of URB Entries (1..=128), 6 Fused EU Dispatch (0 fused, 1
///   legacy), 2 Dispatch Load Balance.
/// - DW4: 7:0 Maximum Number of Dual-Subslices (0: all).
/// - DW5: 31:16 URB Entry Allocation Size, 15:0 CURBE Allocation Size,
///   both in 32-byte registers.
/// - DW6..8 reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MediaVfeState {
    /// 1 KiB aligned offset from the General State Base; 0 without scratch.
    pub(crate) scratch_pointer: u64,
    pub(crate) stack_size: u32,
    pub(crate) per_thread_scratch: u32,
    /// The thread count itself, 1..=65536 (the field holds it minus one).
    pub(crate) max_threads: u32,
    pub(crate) urb_entries: u32,
    /// Fused EU Dispatch = 1: legacy, threads not fused.
    pub(crate) legacy_dispatch: bool,
    pub(crate) dispatch_load_balance: bool,
    pub(crate) max_dual_subslices: u32,
    /// URB entry size in 32-byte registers.
    pub(crate) urb_entry_size: u32,
    /// CURBE allocation in 32-byte registers.
    pub(crate) curbe_size: u32,
}

const MEDIA_VFE_STATE: u32 = media(0, 0, 7);

impl MediaVfeState {
    pub(crate) const fn pack(self) -> [u32; 9] {
        debug_assert!(self.max_threads >= 1 && self.scratch_pointer.is_multiple_of(1024));
        [
            MEDIA_VFE_STATE,
            lo(self.scratch_pointer)
                | put(self.stack_size, 7, 4)
                | put(self.per_thread_scratch, 3, 0),
            put(hi(self.scratch_pointer), 15, 0),
            put(self.max_threads - 1, 31, 16)
                | put(self.urb_entries, 15, 8)
                | flag(self.legacy_dispatch, 6)
                | flag(self.dispatch_load_balance, 2),
            put(self.max_dual_subslices, 7, 0),
            put(self.urb_entry_size, 31, 16) | put(self.curbe_size, 15, 0),
            0,
            0,
            0,
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 9, MEDIA_VFE_STATE, u32::MAX)?;
        Some(Self {
            scratch_pointer: qword(dws[1] & !0x3FF, get(dws[2], 15, 0)),
            stack_size: get(dws[1], 7, 4),
            per_thread_scratch: get(dws[1], 3, 0),
            max_threads: get(dws[3], 31, 16) + 1,
            urb_entries: get(dws[3], 15, 8),
            legacy_dispatch: bit(dws[3], 6),
            dispatch_load_balance: bit(dws[3], 2),
            max_dual_subslices: get(dws[4], 7, 0),
            urb_entry_size: get(dws[5], 31, 16),
            curbe_size: get(dws[5], 15, 0),
        })
    }
}

/// `MEDIA_CURBE_LOAD` (TGL Vol 2a pp. 675-676), 4 dwords.
///
/// DW0: Media Command Opcode 0, sub-opcode 1, dword length 2:
/// `0x7001_0002`. DW1 reserved. DW2: 16:0 CURBE Total Data Length (bytes,
/// 64-byte multiple). DW3: CURBE Data Start Address, 64-byte aligned
/// offset from the Dynamic State Base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MediaCurbeLoad {
    pub(crate) length: u32,
    pub(crate) offset: u32,
}

const MEDIA_CURBE_LOAD: u32 = media(0, 1, 2);

impl MediaCurbeLoad {
    pub(crate) const fn pack(self) -> [u32; 4] {
        debug_assert!(self.length.is_multiple_of(64) && self.offset.is_multiple_of(64));
        [MEDIA_CURBE_LOAD, 0, put(self.length, 16, 0), self.offset]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 4, MEDIA_CURBE_LOAD, u32::MAX)?;
        Some(Self {
            length: get(dws[2], 16, 0),
            offset: dws[3],
        })
    }
}

/// `MEDIA_INTERFACE_DESCRIPTOR_LOAD` (TGL Vol 2a pp. 677-678), 4 dwords.
///
/// DW0: Media Command Opcode 0, sub-opcode 2, dword length 2:
/// `0x7002_0002`. DW1 reserved. DW2: 16:0 Interface Descriptor Total
/// Length (bytes, 32-byte multiple, 32..=2048). DW3: Interface Descriptor
/// Data Start Address, 64-byte aligned offset from the Dynamic State Base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MediaInterfaceDescriptorLoad {
    pub(crate) length: u32,
    pub(crate) offset: u32,
}

const MEDIA_INTERFACE_DESCRIPTOR_LOAD: u32 = media(0, 2, 2);

impl MediaInterfaceDescriptorLoad {
    pub(crate) const fn pack(self) -> [u32; 4] {
        debug_assert!(self.length.is_multiple_of(32) && self.offset.is_multiple_of(64));
        [
            MEDIA_INTERFACE_DESCRIPTOR_LOAD,
            0,
            put(self.length, 16, 0),
            self.offset,
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 4, MEDIA_INTERFACE_DESCRIPTOR_LOAD, u32::MAX)?;
        Some(Self {
            length: get(dws[2], 16, 0),
            offset: dws[3],
        })
    }
}

/// `MEDIA_STATE_FLUSH` (TGL Vol 2a pp. 693-694), 2 dwords.
///
/// DW0: Media Command Opcode 0, sub-opcode 4, dword length 0:
/// `0x7004_0000`. DW1: 7 Flush to GO, 5:0 Interface Descriptor Offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MediaStateFlush {
    pub(crate) flush_to_go: bool,
    pub(crate) interface_descriptor: u32,
}

const MEDIA_STATE_FLUSH: u32 = media(0, 4, 0);

impl MediaStateFlush {
    pub(crate) const fn pack(self) -> [u32; 2] {
        [
            MEDIA_STATE_FLUSH,
            flag(self.flush_to_go, 7) | put(self.interface_descriptor, 5, 0),
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 2, MEDIA_STATE_FLUSH, u32::MAX)?;
        Some(Self {
            flush_to_go: bit(dws[1], 7),
            interface_descriptor: get(dws[1], 5, 0),
        })
    }
}

/// `SIMD Size` of the walkers (TGL Vol 2a p. 467, ACM Vol 2a p. 488).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Simd {
    Simd8 = 0,
    Simd16 = 1,
    Simd32 = 2,
}

impl Simd {
    pub(crate) const fn of(lanes: u32) -> Option<Self> {
        match lanes {
            8 => Some(Self::Simd8),
            16 => Some(Self::Simd16),
            32 => Some(Self::Simd32),
            _ => None,
        }
    }

    pub(crate) const fn lanes(self) -> u32 {
        8 << self as u32
    }

    pub(crate) const fn from_field(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Simd8),
            1 => Some(Self::Simd16),
            2 => Some(Self::Simd32),
            _ => None,
        }
    }
}

/// `GPGPU_WALKER` (TGL Vol 2a pp. 465-468), 15 dwords.
///
/// - DW0: Pipeline 2 (Media), Media Command Opcode 1, sub-opcode 05h,
///   10 Indirect Parameter Enable, 8 Predicate Enable, 7:0 dword length =
///   0Dh: `0x7105_000D`.
/// - DW1: 5:0 Interface Descriptor Offset.
/// - DW2: 16:0 Indirect Data Length (bytes, 32-byte multiple; 0: none).
/// - DW3: 31:6 Indirect Data Start Address (64-byte aligned offset from
///   the Indirect Object Base).
/// - DW4: 31:30 SIMD Size, 21:16 Thread Depth, 13:8 Thread Height, 5:0
///   Thread Width Counter Maximum (each the count minus one).
/// - DW5 TG ID Starting X, DW7 X Dimension, DW8 Starting Y, DW10 Y
///   Dimension, DW11 Starting Z, DW12 Z Dimension; DW6, DW9 reserved.
/// - DW13 Right, DW14 Bottom Execution Mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpgpuWalker {
    pub(crate) interface_descriptor: u32,
    pub(crate) indirect_length: u32,
    pub(crate) indirect_offset: u32,
    pub(crate) simd: Simd,
    /// Threads per group as width × height × depth (the counts themselves).
    pub(crate) threads: [u32; 3],
    pub(crate) start: [u32; 3],
    pub(crate) groups: [u32; 3],
    pub(crate) right_mask: u32,
    pub(crate) bottom_mask: u32,
}

const GPGPU_WALKER: u32 = media(1, 5, 0x0D);

impl GpgpuWalker {
    pub(crate) const fn pack(self) -> [u32; 15] {
        debug_assert!(self.indirect_offset.is_multiple_of(64));
        let [w, h, d] = self.threads;
        [
            GPGPU_WALKER,
            put(self.interface_descriptor, 5, 0),
            put(self.indirect_length, 16, 0),
            self.indirect_offset,
            put(self.simd as u32, 31, 30)
                | put(d - 1, 21, 16)
                | put(h - 1, 13, 8)
                | put(w - 1, 5, 0),
            self.start[0],
            0,
            self.groups[0],
            self.start[1],
            0,
            self.groups[1],
            self.start[2],
            self.groups[2],
            self.right_mask,
            self.bottom_mask,
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 15, GPGPU_WALKER, u32::MAX)?;
        Some(Self {
            interface_descriptor: get(dws[1], 5, 0),
            indirect_length: get(dws[2], 16, 0),
            indirect_offset: dws[3] & !0x3F,
            simd: Simd::from_field(get(dws[4], 31, 30))?,
            threads: [
                get(dws[4], 5, 0) + 1,
                get(dws[4], 13, 8) + 1,
                get(dws[4], 21, 16) + 1,
            ],
            start: [dws[5], dws[8], dws[11]],
            groups: [dws[7], dws[10], dws[12]],
            right_mask: dws[13],
            bottom_mask: dws[14],
        })
    }
}

/// `Rounding Mode` of the interface descriptors (TGL Vol 2d p. 651, ACM
/// Vol 2d p. 717).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rounding {
    /// Round to nearest even.
    Rtne = 0,
    /// Toward +infinity.
    Ru = 1,
    /// Toward -infinity.
    Rd = 2,
    /// Toward zero.
    Rtz = 3,
}

impl Rounding {
    pub(crate) const fn from_field(v: u32) -> Self {
        match v & 3 {
            0 => Self::Rtne,
            1 => Self::Ru,
            2 => Self::Rd,
            _ => Self::Rtz,
        }
    }
}

/// `INTERFACE_DESCRIPTOR_DATA` of Xe-LP (TGL Vol 2d pp. 647-652), 8 dwords.
///
/// - DW0: 31:6 Kernel Start Pointer (64-byte aligned offset from the
///   Instruction Base). DW1: 15:0 Kernel Start Pointer High.
/// - DW2: 20 Thread Preemption disable, 19 Denorm Mode (0 flush to zero,
///   1 set by kernel), 18 Single Program Flow, 17 Thread Priority, 16
///   Floating Point Mode (0 IEEE-754, 1 alternate), 13 Illegal Opcode, 11
///   Mask Stack, 7 Software Exception Enable.
/// - DW3: 31:5 Sampler State Pointer, 4:2 Sampler Count.
/// - DW4: 15:5 Binding Table Pointer, 4:0 Binding Table Entry Count.
/// - DW5: 31:16 Constant/Indirect URB Entry Read Length (per thread, in
///   32-byte registers), 15:0 Constant URB Entry Read Offset.
/// - DW6: 23:22 Rounding Mode, 21 Barrier Enable, 20:16 Shared Local Memory
///   Size (0: none, n: `2^(n-1)` KiB up to 7 = 64 KiB), 14:13 Over Dispatch
///   Control, 9:0 Number of Threads in GPGPU Thread Group.
/// - DW7: 7:0 Cross-Thread Constant Data Read Length (32-byte registers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools, reason = "the descriptor's flag bits")]
pub(crate) struct InterfaceDescriptorData {
    pub(crate) kernel_start: u64,
    pub(crate) preemption_disable: bool,
    pub(crate) denorms_by_kernel: bool,
    pub(crate) single_program_flow: bool,
    pub(crate) high_priority: bool,
    pub(crate) alternate_float: bool,
    pub(crate) sampler_pointer: u32,
    pub(crate) sampler_count: u32,
    pub(crate) binding_table_pointer: u32,
    pub(crate) binding_table_count: u32,
    pub(crate) per_thread_registers: u32,
    pub(crate) constant_offset: u32,
    pub(crate) rounding: Rounding,
    pub(crate) barrier: bool,
    /// The `Shared Local Memory Size` encoding, 0..=7.
    pub(crate) slm: u32,
    pub(crate) over_dispatch: u32,
    pub(crate) threads: u32,
    pub(crate) cross_thread_registers: u32,
}

impl InterfaceDescriptorData {
    pub(crate) const fn pack(self) -> [u32; 8] {
        debug_assert!(
            self.kernel_start.is_multiple_of(64) && self.sampler_pointer.is_multiple_of(32)
        );
        [
            lo(self.kernel_start),
            put(hi(self.kernel_start), 15, 0),
            flag(self.preemption_disable, 20)
                | flag(self.denorms_by_kernel, 19)
                | flag(self.single_program_flow, 18)
                | flag(self.high_priority, 17)
                | flag(self.alternate_float, 16),
            self.sampler_pointer | put(self.sampler_count, 4, 2),
            put(self.binding_table_pointer >> 5, 15, 5) | put(self.binding_table_count, 4, 0),
            put(self.per_thread_registers, 31, 16) | put(self.constant_offset, 15, 0),
            put(self.rounding as u32, 23, 22)
                | flag(self.barrier, 21)
                | put(self.slm, 20, 16)
                | put(self.over_dispatch, 14, 13)
                | put(self.threads, 9, 0),
            put(self.cross_thread_registers, 7, 0),
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        let dws: &[u32; 8] = dws.get(..8)?.try_into().ok()?;
        Some(Self {
            kernel_start: qword(dws[0] & !0x3F, get(dws[1], 15, 0)),
            preemption_disable: bit(dws[2], 20),
            denorms_by_kernel: bit(dws[2], 19),
            single_program_flow: bit(dws[2], 18),
            high_priority: bit(dws[2], 17),
            alternate_float: bit(dws[2], 16),
            sampler_pointer: dws[3] & !0x1F,
            sampler_count: get(dws[3], 4, 2),
            binding_table_pointer: get(dws[4], 15, 5) << 5,
            binding_table_count: get(dws[4], 4, 0),
            per_thread_registers: get(dws[5], 31, 16),
            constant_offset: get(dws[5], 15, 0),
            rounding: Rounding::from_field(get(dws[6], 23, 22)),
            barrier: bit(dws[6], 21),
            slm: get(dws[6], 20, 16),
            over_dispatch: get(dws[6], 14, 13),
            threads: get(dws[6], 9, 0),
            cross_thread_registers: get(dws[7], 7, 0),
        })
    }
}

/// The `Shared Local Memory Size` encoding for `bytes` (TGL Vol 2d pp.
/// 651-652, ACM Vol 2b p. 108): 0 for none, else 1 KiB..=64 KiB in powers
/// of two as 1..=7. `None` for other sizes.
pub(crate) const fn slm_encoding(bytes: u32) -> Option<u32> {
    match bytes {
        0 => Some(0),
        1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 => Some(bytes.trailing_zeros() - 9),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
