//! Xe-HPG commands: round trips and words worked out by hand from the ACM
//! PRM tables.

use super::*;

#[test]
fn pipeline_select_systolic() {
    // 0x6904_0000 as on Xe-LP; mask bits 15 and 9:8 (0x8300), Systolic
    // Mode Enable bit 7 (0x80), GPGPU 2: 0x6904_8382.
    let cmd = PipelineSelect {
        pipeline: Pipeline::Gpgpu,
        systolic: true,
    };
    assert_eq!(cmd.pack(), [0x6904_8382]);
    assert_eq!(PipelineSelect::unpack(&[0x6904_8382]), Some(cmd));
    let plain = PipelineSelect {
        systolic: false,
        ..cmd
    };
    assert_eq!(plain.pack(), [0x6904_8302]);
    assert_eq!(PipelineSelect::unpack(&plain.pack()), Some(plain));
}

#[test]
fn state_compute_mode() {
    let cmd = StateComputeMode {
        large_grf: false,
        force_non_coherent: 2,
    };
    // DW0: 3 << 29 | SubType 0 | Opcode 1 << 24 | Sub Opcode 5 << 16 |
    // Length 0 = 0x6105_0000.
    // DW1: mask bits for bit 15 and bits 4:3 = (0x8000 | 0x18) << 16 =
    // 0x8018_0000; Force Non-Coherent 2 in 4:3 = 0x10.
    assert_eq!(cmd.pack(), [0x6105_0000, 0x8018_0010]);
    assert_eq!(
        StateComputeMode::unpack(&[0x6105_0000, 0x8018_0010]),
        Some(cmd)
    );
    // Other mask bits: not what this struct writes.
    assert_eq!(StateComputeMode::unpack(&[0x6105_0000, 0xFFFF_0010]), None);
}

#[test]
fn cfe_state() {
    let cmd = CfeState {
        scratch_surface: 0,
        max_threads: 4096,
        over_dispatch: 2,
        single_slice: false,
        over_dispatch_disable: false,
        fused_dispatch: false,
    };
    // DW0: 3 << 29 | Pipeline 2 << 27 (0x1000_0000) | Opcode 2 << 24
    // (0x0200_0000) | CFE SubOpcode 0 | Length 4 = 0x7200_0004.
    // DW3: 4096 = 0x1000 in 31:16 = 0x1000_0000; Over Dispatch 2 in 15:14 =
    // 0x8000.
    let words = [0x7200_0004, 0, 0, 0x1000_8000, 0, 0];
    assert_eq!(cmd.pack(), words);
    assert_eq!(CfeState::unpack(&words), Some(cmd));
    let other = CfeState {
        scratch_surface: 0x3F_FFFF,
        single_slice: true,
        over_dispatch_disable: true,
        fused_dispatch: true,
        ..cmd
    };
    assert_eq!(CfeState::unpack(&other.pack()), Some(other));
}

#[test]
fn state_base_address_dw3() {
    let base = Base {
        address: 0x2_0000_0000,
        mocs: 1,
        modify: true,
    };
    let cmd = StateBaseAddress {
        general: base,
        l1_cache: L1Cache::WriteBack,
        stateless_mocs: 1,
        stateless_compression: false,
        stateless_modify: true,
        surface: base,
        dynamic: base,
        indirect: base,
        instruction: base,
        general_size: Size::MAX,
        dynamic_size: Size::MAX,
        indirect_size: Size::MAX,
        instruction_size: Size::MAX,
        bindless_surface: Base::default(),
        bindless_surface_size: 0x1FF,
        bindless_sampler: Base::default(),
        bindless_sampler_size: 0,
    };
    let words = cmd.pack();
    // Header as on Xe-LP: 0x6101_0014.
    assert_eq!(words[0], 0x6101_0014);
    // Base: MOCS 1 → field 2 → 2 << 4 = 0x20, Modify 1: 0x21; high 2.
    assert_eq!(words[1..3], [0x0000_0021, 0x0000_0002]);
    // DW3: L1 WB (2) in 25:23 = 0x0100_0000; MOCS field 2 in 22:16 =
    // 0x0002_0000; Coherency Setting Modify Enable bit 0.
    assert_eq!(words[3], 0x0102_0001);
    // DW18: the whole dword is the bindless size (511 surface states).
    assert_eq!(words[18], 0x1FF);
    assert_eq!(StateBaseAddress::unpack(&words), Some(cmd));
    // L1 Cache Control 5..=7 is reserved.
    let mut bad = words;
    bad[3] |= 7 << 23;
    assert_eq!(StateBaseAddress::unpack(&bad), None);
}

fn descriptor() -> InterfaceDescriptorData {
    InterfaceDescriptorData {
        kernel_start: 0x40,
        preemption_disable: false,
        denorms_by_kernel: true,
        single_program_flow: false,
        alternate_float: false,
        sampler_pointer: 0,
        sampler_count: 0,
        binding_table_pointer: 0,
        binding_table_count: 0,
        btd: false,
        barriers: 1,
        dispatch_size: 0,
        rounding: Rounding::Rtne,
        slm: 0,
        threads: 2,
        preferred_slm: 0,
    }
}

#[test]
fn interface_descriptor() {
    let idd = descriptor();
    // DW0: 0x40. DW2: Denorm Mode bit 19 = 0x0008_0000.
    // DW5: Number of Barriers 1 in 30:28 = 0x1000_0000; RTNE; SLM 0; 2
    // threads in 9:0.
    let words = [0x40, 0, 0x0008_0000, 0, 0, 0x1000_0002, 0, 0];
    assert_eq!(idd.pack(), words);
    assert_eq!(InterfaceDescriptorData::unpack(&words), Some(idd));
    let other = InterfaceDescriptorData {
        kernel_start: 0xFFFF_FFC0,
        preemption_disable: true,
        alternate_float: true,
        sampler_pointer: 0x40,
        sampler_count: 1,
        binding_table_pointer: 0x1F_FFE0,
        binding_table_count: 3,
        btd: true,
        dispatch_size: 3,
        rounding: Rounding::Rd,
        slm: 7,
        threads: 64,
        preferred_slm: 0xD,
        ..idd
    };
    assert_eq!(InterfaceDescriptorData::unpack(&other.pack()), Some(other));
}

#[test]
fn postsync_data() {
    let data = PostsyncData {
        subslice_cache_flush: false,
        mocs: 1,
        pipeline_flush: true,
        operation: WalkerPostSync::Timestamp,
        address: 0x1_0000_0010,
        data: 0,
    };
    // DW0: MOCS field 2 in 10:4 = 0x20, Dataport Pipeline Flush bit 2 = 4,
    // Operation 3 (timestamp): 0x27. DW1..2 address, DW3..4 data.
    let words = [0x27, 0x10, 1, 0, 0];
    assert_eq!(data.pack(), words);
    assert_eq!(PostsyncData::unpack(&words), Some(data));
    assert_eq!(PostsyncData::NONE.pack(), [0; 5]);
    // Operation 2 is reserved.
    assert_eq!(PostsyncData::unpack(&[2, 0, 0, 0, 0]), None);
}

#[test]
fn compute_walker() {
    let cmd = ComputeWalker {
        systolic: false,
        indirect_length: 0x40,
        indirect_offset: 0x3000,
        simd: Simd::Simd16,
        generate_local_id: true,
        emit_local: 1,
        emit_inline: true,
        walk_order: 0,
        message_simd: Simd::Simd16,
        execution_mask: 0xFFFF,
        local: [64, 1, 1],
        groups: [16, 1, 1],
        start: [0; 3],
        descriptor: descriptor(),
        post_sync: PostsyncData::NONE,
        inline: [1, 2, 3, 4, 5, 6, 7, 8],
    };
    let words = cmd.pack();
    // DW0: 3 << 29 | Pipeline 2 << 27 | Opcode 2 << 24 = 0x7200_0000; CFE
    // SubOpcode 2 in 23:18 = 0x0008_0000; Length 37 = 0x25: 0x7208_0025.
    assert_eq!(words[0], 0x7208_0025);
    assert_eq!(words[1..4], [0, 0x40, 0x3000]);
    // DW4: SIMD16 1 in 31:30 (0x4000_0000), Generate Local ID bit 29
    // (0x2000_0000), Emit Local X bit 26 (0x0400_0000), Emit Inline bit 25
    // (0x0200_0000), Message SIMD16 1 in 18:17 (0x0002_0000): 0x6602_0000.
    assert_eq!(words[4], 0x6602_0000);
    // DW5 mask; DW6 Local X Maximum 63 = 0x3F, Y and Z 0.
    assert_eq!(words[5..7], [0xFFFF, 0x3F]);
    assert_eq!(words[7..13], [16, 1, 1, 0, 0, 0]);
    assert_eq!(words[13..18], [0; 5]);
    assert_eq!(words[18..26], descriptor().pack());
    assert_eq!(words[26..31], [0; 5]);
    assert_eq!(words[31..39], [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(ComputeWalker::unpack(&words), Some(cmd));

    let other = ComputeWalker {
        systolic: true,
        simd: Simd::Simd32,
        emit_local: 7,
        walk_order: 2,
        message_simd: Simd::Simd8,
        local: [8, 4, 2],
        start: [3, 2, 1],
        ..cmd
    };
    assert_eq!(ComputeWalker::unpack(&other.pack()), Some(other));
    assert_eq!(ComputeWalker::unpack(&words[..38]), None);
}
