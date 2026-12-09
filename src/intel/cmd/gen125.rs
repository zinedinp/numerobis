//! Xe-HPG (graphics IP 12.55, DG2 / Arc A-series): the compute pipe of the
//! compute engine (CCS), from the ACM PRM (IHD-OS-ACM-Vol *-3.23).
//!
//! A dispatch is `STATE_COMPUTE_MODE` and `CFE_STATE` once, then one
//! `COMPUTE_WALKER` per kernel launch, which carries its
//! [`InterfaceDescriptorData`] and [`PostsyncData`] inline.
//!
//! The ACM PRM covers DG2 only. Meteor Lake and Arrow Lake (Xe-LPG,
//! 12.70..12.74) use the same command family, but no public PRM confirms
//! their layouts; `platform` refuses them.

use super::gen12::{Pipeline, Rounding, Simd, get_base, put_base};
use super::{Base, Size, bit, flag, get, header, hi, lo, mocs_field, mocs_index, put, qword};

/// `PIPE_CONTROL` flag bits of Xe-HPG that Xe-LP does not have (ACM Vol 2a
/// pp. 1155-1156); the others are the same as [`super::gen12::pc`].
pub(crate) mod pc {
    /// DW0 bit 13: flush the engine's entries of the compression cache.
    pub(crate) const CCS_FLUSH: u32 = 1 << 13;
    /// DW0 bit 11: flush the untyped (LSC) L1 data cache; needs
    /// `HDC_PIPELINE_FLUSH` and the GPGPU pipeline.
    pub(crate) const UNTYPED_DATAPORT_FLUSH: u32 = 1 << 11;
    /// DW0 bit 10: invalidate the L3 read-only cache.
    pub(crate) const L3_READ_ONLY_INVALIDATE: u32 = 1 << 10;
}

/// `PIPELINE_SELECT` of Xe-HPG (ACM Vol 2a pp. 1166-1168): as on Xe-LP
/// (`0x6904_0000`, 15:8 Mask Bits, 1:0 Pipeline Selection), plus bit 7
/// Systolic Mode Enable (required before `COMPUTE_WALKER`s that run
/// systolic, DPAS, instructions). Mask bits 9:8 and 15 are set for the
/// two fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PipelineSelect {
    pub(crate) pipeline: Pipeline,
    pub(crate) systolic: bool,
}

const PIPELINE_SELECT: u32 = 0x6904_0000 | 0b1000_0011 << 8;

impl PipelineSelect {
    pub(crate) const fn pack(self) -> [u32; 1] {
        [PIPELINE_SELECT | flag(self.systolic, 7) | self.pipeline as u32]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        let dw0 = header(dws, 1, PIPELINE_SELECT, 0xFFFF_FF7C)?;
        Some(Self {
            pipeline: match get(dw0, 1, 0) {
                0 => Pipeline::ThreeD,
                2 => Pipeline::Gpgpu,
                _ => return None,
            },
            systolic: bit(dw0, 7),
        })
    }
}

/// `STATE_COMPUTE_MODE` (ACM Vol 2a pp. 1303-1306), 2 dwords.
///
/// - DW0: GFXPIPE, sub-type 0, Opcode 1, Sub Opcode 05h, dword length 0:
///   `0x6105_0000`.
/// - DW1: 31:16 Mask (bit n+16 enables writing bit n), 15 Large GRF Mode,
///   13 Disable L1 Invalidate for non-L1-cacheable Writes, 11 Disable
///   Atomic on Clear Data, 9:7 Pixel Async Compute Thread Limit, 6 Disable
///   SLM Read Merge Optimization, 5 Fast Clear Disabled on Compressed
///   Surface, 4:3 Force Non-Coherent, 2:0 Z Pass Async Compute Thread
///   Limit.
///
/// Only Large GRF Mode and Force Non-Coherent are modelled; [`pack`]
/// sets the mask bits of both.
///
/// [`pack`]: Self::pack
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateComputeMode {
    /// 256 registers per thread; takes effect only in Run Alone mode
    /// (p. 1304).
    pub(crate) large_grf: bool,
    /// 0 normal, 1 forced non-coherent with the CPU, 2 forced non-coherent
    /// with the CPU and other GPUs.
    pub(crate) force_non_coherent: u32,
}

const STATE_COMPUTE_MODE: u32 = 0x6105_0000;
/// Mask bits for bit 15 and bits 4:3.
const STATE_COMPUTE_MODE_MASK: u32 = (1 << 15 | 0b11 << 3) << 16;

impl StateComputeMode {
    pub(crate) const fn pack(self) -> [u32; 2] {
        [
            STATE_COMPUTE_MODE,
            STATE_COMPUTE_MODE_MASK | flag(self.large_grf, 15) | put(self.force_non_coherent, 4, 3),
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 2, STATE_COMPUTE_MODE, u32::MAX)?;
        (dws[1] & 0xFFFF_0000 == STATE_COMPUTE_MODE_MASK).then(|| Self {
            large_grf: bit(dws[1], 15),
            force_non_coherent: get(dws[1], 4, 3),
        })
    }
}

/// Compute pipe header: GFXPIPE, Pipeline 2 (Compute), Opcode 2 (New CFE
/// Command), 23:18 CFE sub-opcode, 17:16 Variant 0 (Standard), 7:0 dword
/// length.
const fn cfe(sub_opcode: u32, length: u32) -> u32 {
    3 << 29 | 2 << 27 | 2 << 24 | sub_opcode << 18 | length
}

/// `CFE_STATE` (ACM Vol 2a pp. 471-474), 6 dwords.
///
/// - DW0: CFE sub-opcode 0, dword length 4: `0x7200_0004`.
/// - DW1..2: 31:10 Scratch Space Buffer (surface state index; 0 here, no
///   scratch), 63:32 reserved.
/// - DW3: 31:16 Maximum Number of Threads (the count itself, 64 or more),
///   15:14 Over Dispatch Control (0 none, 1 low, 2 normal, 3 high), 13
///   Single Slice Dispatch CCS Mode, 11 Compute Overdispatch Disable, 9
///   Local ID Tile Y optimization, 6 Fused EU Dispatch, 5:3 Number of
///   Walkers (ignored).
/// - DW4..5 reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CfeState {
    pub(crate) scratch_surface: u32,
    pub(crate) max_threads: u32,
    pub(crate) over_dispatch: u32,
    pub(crate) single_slice: bool,
    pub(crate) over_dispatch_disable: bool,
    pub(crate) fused_dispatch: bool,
}

const CFE_STATE: u32 = cfe(0, 4);

impl CfeState {
    pub(crate) const fn pack(self) -> [u32; 6] {
        [
            CFE_STATE,
            put(self.scratch_surface, 31, 10),
            0,
            put(self.max_threads, 31, 16)
                | put(self.over_dispatch, 15, 14)
                | flag(self.single_slice, 13)
                | flag(self.over_dispatch_disable, 11)
                | flag(self.fused_dispatch, 6),
            0,
            0,
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 6, CFE_STATE, u32::MAX)?;
        Some(Self {
            scratch_surface: get(dws[1], 31, 10),
            max_threads: get(dws[3], 31, 16),
            over_dispatch: get(dws[3], 15, 14),
            single_slice: bit(dws[3], 13),
            over_dispatch_disable: bit(dws[3], 11),
            fused_dispatch: bit(dws[3], 6),
        })
    }
}

/// `L1_CACHE_CONTROL` (ACM Vol 2d p. 729): the untyped L1 policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum L1Cache {
    /// Reads cached, writes bypass.
    WriteBypass = 0,
    Uncached = 1,
    WriteBack = 2,
    WriteThrough = 3,
    WriteStreaming = 4,
}

impl L1Cache {
    const fn from_field(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::WriteBypass,
            1 => Self::Uncached,
            2 => Self::WriteBack,
            3 => Self::WriteThrough,
            4 => Self::WriteStreaming,
            _ => return None,
        })
    }
}

/// `STATE_BASE_ADDRESS` of Xe-HPG (ACM Vol 2a pp. 1294-1302), 22 dwords.
///
/// Laid out as on Xe-LP (`0x6101_0014`, the [`Base`]s and [`Size`]s at the
/// same dwords) except:
///
/// - DW3: 25:23 L1 Cache Control ([`L1Cache`]), 22:16 Stateless Data Port
///   Access MOCS, 13 Enable memory compression for All Stateless
///   Accesses, 0 Coherency Setting Modify Enable (the dword is only
///   written when set).
/// - DW18: 31:0 Bindless Surface State Size (size-1 in 64-byte units).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateBaseAddress {
    pub(crate) general: Base,
    pub(crate) l1_cache: L1Cache,
    pub(crate) stateless_mocs: u8,
    pub(crate) stateless_compression: bool,
    pub(crate) stateless_modify: bool,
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

const STATE_BASE_ADDRESS: u32 = 0x6101_0014;

impl StateBaseAddress {
    pub(crate) fn pack(self) -> [u32; 22] {
        let mut dws = [0; 22];
        dws[0] = STATE_BASE_ADDRESS;
        put_base(&mut dws, 1, self.general);
        dws[3] = put(self.l1_cache as u32, 25, 23)
            | put(mocs_field(self.stateless_mocs), 22, 16)
            | flag(self.stateless_compression, 13)
            | flag(self.stateless_modify, 0);
        put_base(&mut dws, 4, self.surface);
        put_base(&mut dws, 6, self.dynamic);
        put_base(&mut dws, 8, self.indirect);
        put_base(&mut dws, 10, self.instruction);
        dws[12] = self.general_size.pack();
        dws[13] = self.dynamic_size.pack();
        dws[14] = self.indirect_size.pack();
        dws[15] = self.instruction_size.pack();
        put_base(&mut dws, 16, self.bindless_surface);
        dws[18] = self.bindless_surface_size;
        put_base(&mut dws, 19, self.bindless_sampler);
        dws[21] = put(self.bindless_sampler_size, 31, 12);
        dws
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        header(dws, 22, STATE_BASE_ADDRESS, u32::MAX)?;
        Some(Self {
            general: get_base(dws, 1),
            l1_cache: L1Cache::from_field(get(dws[3], 25, 23))?,
            stateless_mocs: mocs_index(get(dws[3], 22, 16)),
            stateless_compression: bit(dws[3], 13),
            stateless_modify: bit(dws[3], 0),
            surface: get_base(dws, 4),
            dynamic: get_base(dws, 6),
            indirect: get_base(dws, 8),
            instruction: get_base(dws, 10),
            general_size: Size::unpack(dws[12]),
            dynamic_size: Size::unpack(dws[13]),
            indirect_size: Size::unpack(dws[14]),
            instruction_size: Size::unpack(dws[15]),
            bindless_surface: get_base(dws, 16),
            bindless_surface_size: dws[18],
            bindless_sampler: get_base(dws, 19),
            bindless_sampler_size: get(dws[21], 31, 12),
        })
    }
}

/// `INTERFACE_DESCRIPTOR_DATA` of Xe-HPG (ACM Vol 2d pp. 714-719), 8
/// dwords, carried in `COMPUTE_WALKER` DW18..25.
///
/// - DW0: 31:6 Kernel Start Pointer (64-byte aligned offset from the
///   Instruction Base); DW1 reserved.
/// - DW2: 20 Thread Preemption disable, 19 Denorm Mode (1: set by kernel),
///   18 Single Program Flow, 16 Floating Point Mode (0: IEEE-754), 13, 11,
///   7 exception enables.
/// - DW3: 31:5 Sampler State Pointer, 4:2 Sampler Count.
/// - DW4: 20:5 Binding Table Pointer, 4:0 Binding Table Entry Count.
/// - DW5: 31 BTD mode, 30:28 Number of Barriers (0 or 1, ACM Vol 2b
///   p. 13), 27:26 Thread Group Dispatch Size, 23:22 Rounding Mode, 20:16
///   Shared Local Memory Size (ACM Vol 2b p. 108), 9:0 Number of Threads in
///   GPGPU Thread Group.
/// - DW6: 3:0 Preferred SLM Allocation Size (ACM Vol 2b p. 92).
/// - DW7 reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools, reason = "the descriptor's flag bits")]
pub(crate) struct InterfaceDescriptorData {
    /// Offset from the Instruction Base, below 4 GiB.
    pub(crate) kernel_start: u32,
    pub(crate) preemption_disable: bool,
    pub(crate) denorms_by_kernel: bool,
    pub(crate) single_program_flow: bool,
    pub(crate) alternate_float: bool,
    pub(crate) sampler_pointer: u32,
    pub(crate) sampler_count: u32,
    pub(crate) binding_table_pointer: u32,
    pub(crate) binding_table_count: u32,
    pub(crate) btd: bool,
    pub(crate) barriers: u32,
    pub(crate) dispatch_size: u32,
    pub(crate) rounding: Rounding,
    pub(crate) slm: u32,
    pub(crate) threads: u32,
    pub(crate) preferred_slm: u32,
}

impl InterfaceDescriptorData {
    pub(crate) const fn pack(self) -> [u32; 8] {
        debug_assert!(
            self.kernel_start.is_multiple_of(64) && self.sampler_pointer.is_multiple_of(32)
        );
        [
            self.kernel_start,
            0,
            flag(self.preemption_disable, 20)
                | flag(self.denorms_by_kernel, 19)
                | flag(self.single_program_flow, 18)
                | flag(self.alternate_float, 16),
            self.sampler_pointer | put(self.sampler_count, 4, 2),
            put(self.binding_table_pointer >> 5, 20, 5) | put(self.binding_table_count, 4, 0),
            flag(self.btd, 31)
                | put(self.barriers, 30, 28)
                | put(self.dispatch_size, 27, 26)
                | put(self.rounding as u32, 23, 22)
                | put(self.slm, 20, 16)
                | put(self.threads, 9, 0),
            put(self.preferred_slm, 3, 0),
            0,
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        let dws: &[u32; 8] = dws.get(..8)?.try_into().ok()?;
        Some(Self {
            kernel_start: dws[0] & !0x3F,
            preemption_disable: bit(dws[2], 20),
            denorms_by_kernel: bit(dws[2], 19),
            single_program_flow: bit(dws[2], 18),
            alternate_float: bit(dws[2], 16),
            sampler_pointer: dws[3] & !0x1F,
            sampler_count: get(dws[3], 4, 2),
            binding_table_pointer: get(dws[4], 20, 5) << 5,
            binding_table_count: get(dws[4], 4, 0),
            btd: bit(dws[5], 31),
            barriers: get(dws[5], 30, 28),
            dispatch_size: get(dws[5], 27, 26),
            rounding: Rounding::from_field(get(dws[5], 23, 22)),
            slm: get(dws[5], 20, 16),
            threads: get(dws[5], 9, 0),
            preferred_slm: get(dws[6], 3, 0),
        })
    }
}

/// The walker's post-sync operation (`POSTSYNC_DATA` 1:0, ACM Vol 2d
/// pp. 833-834).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WalkerPostSync {
    None = 0,
    /// 8 bytes of Immediate Data to the 8-byte aligned address.
    Immediate = 1,
    /// 16 bytes: context and global timestamps at start and end, to the
    /// 16-byte aligned address.
    Timestamp = 3,
}

/// `POSTSYNC_DATA` (ACM Vol 2d pp. 833-834), 5 dwords, carried in
/// `COMPUTE_WALKER` DW26..30.
///
/// - DW0: 12 Dataport Subslice Cache Flush (needs bit 2), 10:4 MOCS, 2
///   Dataport Pipeline Flush, 1:0 Operation.
/// - DW1..2: Destination Address (PPGTT). DW3..4: Immediate Data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PostsyncData {
    pub(crate) subslice_cache_flush: bool,
    pub(crate) mocs: u8,
    pub(crate) pipeline_flush: bool,
    pub(crate) operation: WalkerPostSync,
    pub(crate) address: u64,
    pub(crate) data: u64,
}

impl PostsyncData {
    /// No write.
    pub(crate) const NONE: Self = Self {
        subslice_cache_flush: false,
        mocs: 0,
        pipeline_flush: false,
        operation: WalkerPostSync::None,
        address: 0,
        data: 0,
    };

    pub(crate) const fn pack(self) -> [u32; 5] {
        [
            flag(self.subslice_cache_flush, 12)
                | put(mocs_field(self.mocs), 10, 4)
                | flag(self.pipeline_flush, 2)
                | self.operation as u32,
            lo(self.address),
            hi(self.address),
            lo(self.data),
            hi(self.data),
        ]
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        let dws: &[u32; 5] = dws.get(..5)?.try_into().ok()?;
        Some(Self {
            subslice_cache_flush: bit(dws[0], 12),
            mocs: mocs_index(get(dws[0], 10, 4)),
            pipeline_flush: bit(dws[0], 2),
            operation: match get(dws[0], 1, 0) {
                0 => WalkerPostSync::None,
                1 => WalkerPostSync::Immediate,
                3 => WalkerPostSync::Timestamp,
                _ => return None,
            },
            address: qword(dws[1], dws[2]),
            data: qword(dws[3], dws[4]),
        })
    }
}

/// `COMPUTE_WALKER` (ACM Vol 2a pp. 485-494), 39 dwords.
///
/// - DW0: CFE sub-opcode 2, 14 Systolic Mode Enable (overwritten by the
///   hardware from `PIPELINE_SELECT`), 10 Indirect Parameter Enable, 9
///   Workload Partition Enable, 8 Predicate Enable, 7:0 dword length = 37
///   (25h): `0x7208_0025`.
/// - DW1 reserved.
/// - DW2: 31:30 Partition Type, 17 L3 prefetch disable, 16:0 Indirect
///   Data Length (bytes, 64-byte multiple; 0: none).
/// - DW3: 31:6 Indirect Data Start Address (64-byte aligned offset from
///   the *General State* Base).
/// - DW4: 31:30 SIMD Size, 29 Generate Local ID, 28:26 Emit Local (bit per
///   X/Y/Z), 25 Emit Inline Parameter, 24:22 Walk Order, 21:19 Tile
///   Layout, 18:17 Message SIMD.
/// - DW5: Execution Mask of the last thread of a group.
/// - DW6: 29:20 Local Z, 19:10 Local Y, 9:0 Local X Maximum (size - 1).
/// - DW7..9: Thread Group ID X/Y/Z Dimension; DW10..12: Starting X/Y/Z.
/// - DW13: Partition ID, DW14: Partition Size; DW15..17: Preempt X/Y/Z
///   (0 for a fresh walker).
/// - DW18..25: [`InterfaceDescriptorData`]; DW26..30: [`PostsyncData`];
///   DW31..38: Inline Data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ComputeWalker {
    pub(crate) systolic: bool,
    pub(crate) indirect_length: u32,
    pub(crate) indirect_offset: u32,
    pub(crate) simd: Simd,
    pub(crate) generate_local_id: bool,
    /// Bit 0 X, 1 Y, 2 Z.
    pub(crate) emit_local: u32,
    pub(crate) emit_inline: bool,
    pub(crate) walk_order: u32,
    pub(crate) message_simd: Simd,
    pub(crate) execution_mask: u32,
    /// The local size (each 1..=1024; the fields hold it minus one).
    pub(crate) local: [u32; 3],
    pub(crate) groups: [u32; 3],
    pub(crate) start: [u32; 3],
    pub(crate) descriptor: InterfaceDescriptorData,
    pub(crate) post_sync: PostsyncData,
    pub(crate) inline: [u32; 8],
}

const COMPUTE_WALKER: u32 = cfe(2, 0x25);

impl ComputeWalker {
    pub(crate) fn pack(self) -> [u32; 39] {
        debug_assert!(
            self.indirect_offset.is_multiple_of(64) && self.indirect_length.is_multiple_of(64)
        );
        let [x, y, z] = self.local;
        let mut dws = [0; 39];
        dws[0] = COMPUTE_WALKER | flag(self.systolic, 14);
        dws[2] = put(self.indirect_length, 16, 0);
        dws[3] = self.indirect_offset;
        dws[4] = put(self.simd as u32, 31, 30)
            | flag(self.generate_local_id, 29)
            | put(self.emit_local, 28, 26)
            | flag(self.emit_inline, 25)
            | put(self.walk_order, 24, 22)
            | put(self.message_simd as u32, 18, 17);
        dws[5] = self.execution_mask;
        dws[6] = put(z - 1, 29, 20) | put(y - 1, 19, 10) | put(x - 1, 9, 0);
        dws[7..10].copy_from_slice(&self.groups);
        dws[10..13].copy_from_slice(&self.start);
        dws[18..26].copy_from_slice(&self.descriptor.pack());
        dws[26..31].copy_from_slice(&self.post_sync.pack());
        dws[31..39].copy_from_slice(&self.inline);
        dws
    }

    pub(crate) fn unpack(dws: &[u32]) -> Option<Self> {
        let dw0 = header(dws, 39, COMPUTE_WALKER, !(1 << 14))?;
        let mut inline = [0; 8];
        inline.copy_from_slice(&dws[31..39]);
        Some(Self {
            systolic: bit(dw0, 14),
            indirect_length: get(dws[2], 16, 0),
            indirect_offset: dws[3] & !0x3F,
            simd: Simd::from_field(get(dws[4], 31, 30))?,
            generate_local_id: bit(dws[4], 29),
            emit_local: get(dws[4], 28, 26),
            emit_inline: bit(dws[4], 25),
            walk_order: get(dws[4], 24, 22),
            message_simd: Simd::from_field(get(dws[4], 18, 17))?,
            execution_mask: dws[5],
            local: [
                get(dws[6], 9, 0) + 1,
                get(dws[6], 19, 10) + 1,
                get(dws[6], 29, 20) + 1,
            ],
            groups: [dws[7], dws[8], dws[9]],
            start: [dws[10], dws[11], dws[12]],
            descriptor: InterfaceDescriptorData::unpack(&dws[18..26])?,
            post_sync: PostsyncData::unpack(&dws[26..31])?,
            inline,
        })
    }
}

#[cfg(test)]
mod tests;
