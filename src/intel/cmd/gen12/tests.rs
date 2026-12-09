//! Xe-LP commands: round trips and words worked out by hand from the TGL
//! PRM tables.

use super::*;

#[test]
fn pipeline_select_gpgpu() {
    // 3 << 29 = 0x6000_0000, SubType 1 << 27 = 0x0800_0000, Opcode 1 << 24
    // = 0x0100_0000, Sub Opcode 4 << 16 = 0x0004_0000: 0x6904_0000. Mask
    // bits 9:8 for the selection (0x0300), Pipeline Selection 2.
    let cmd = PipelineSelect {
        pipeline: Pipeline::Gpgpu,
    };
    assert_eq!(cmd.pack(), [0x6904_0302]);
    assert_eq!(PipelineSelect::unpack(&[0x6904_0302]), Some(cmd));
    // Without the mask bits the selection would not change: not ours.
    assert_eq!(PipelineSelect::unpack(&[0x6904_0002]), None);
}

#[test]
fn state_base_address_in_one_window() {
    let base = Base {
        address: 0x1_0000_0000,
        mocs: 3,
        modify: true,
    };
    let cmd = StateBaseAddress {
        general: base,
        stateless_mocs: 3,
        surface: base,
        dynamic: base,
        indirect: base,
        instruction: base,
        general_size: Size::MAX,
        dynamic_size: Size::MAX,
        indirect_size: Size::MAX,
        instruction_size: Size::MAX,
        ..StateBaseAddress::default()
    };
    // DW0: 3 << 29 | SubType 0 | Opcode 1 << 24 | Sub Opcode 1 << 16 |
    // Length 14h = 0x6101_0014. Each base: 0x61 (MOCS 3 → field 6 → 0x60,
    // Modify 1) and high dword 1. DW3: MOCS field 6 in 22:16 = 0x0006_0000.
    // DW12..15: 0xFFFFF pages | Modify = 0xFFFF_F001. Bindless all zero.
    let words: [u32; 22] = [
        0x6101_0014,
        0x0000_0061,
        0x0000_0001,
        0x0006_0000,
        0x0000_0061,
        0x0000_0001,
        0x0000_0061,
        0x0000_0001,
        0x0000_0061,
        0x0000_0001,
        0x0000_0061,
        0x0000_0001,
        0xFFFF_F001,
        0xFFFF_F001,
        0xFFFF_F001,
        0xFFFF_F001,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    assert_eq!(cmd.pack(), words);
    assert_eq!(StateBaseAddress::unpack(&words), Some(cmd));
    assert_eq!(StateBaseAddress::unpack(&words[..21]), None);
}

#[test]
fn media_vfe_state() {
    let cmd = MediaVfeState {
        max_threads: 672,
        urb_entries: 64,
        urb_entry_size: 4,
        ..MediaVfeState::default()
    };
    // DW0: 3 << 29 | Pipeline 2 << 27 (0x1000_0000) | Opcode 0 | Sub 0 |
    // Length 7 = 0x7000_0007.
    // DW3: 672 threads → field 671 = 0x29F in 31:16 = 0x029F_0000; 64 URB
    // entries in 15:8 = 0x4000; fused dispatch (bit 6 = 0).
    // DW5: URB Entry Allocation Size 4 in 31:16 = 0x0004_0000, CURBE 0.
    let words = [0x7000_0007, 0, 0, 0x029F_4000, 0, 0x0004_0000, 0, 0, 0];
    assert_eq!(cmd.pack(), words);
    assert_eq!(MediaVfeState::unpack(&words), Some(cmd));

    let scratch = MediaVfeState {
        scratch_pointer: 0x2_0000_0400,
        per_thread_scratch: 2,
        legacy_dispatch: true,
        max_threads: 64,
        urb_entries: 1,
        ..MediaVfeState::default()
    };
    assert_eq!(MediaVfeState::unpack(&scratch.pack()), Some(scratch));
}

#[test]
fn media_loads_and_flush() {
    // MEDIA_CURBE_LOAD: 0x7000_0000 | Sub Opcode 1 << 16 | Length 2.
    let curbe = MediaCurbeLoad {
        length: 0x80,
        offset: 0x1000,
    };
    let words = [0x7001_0002, 0, 0x80, 0x1000];
    assert_eq!(curbe.pack(), words);
    assert_eq!(MediaCurbeLoad::unpack(&words), Some(curbe));

    // MEDIA_INTERFACE_DESCRIPTOR_LOAD: Sub Opcode 2, Length 2.
    let load = MediaInterfaceDescriptorLoad {
        length: 32,
        offset: 0x1040,
    };
    let words = [0x7002_0002, 0, 0x20, 0x1040];
    assert_eq!(load.pack(), words);
    assert_eq!(MediaInterfaceDescriptorLoad::unpack(&words), Some(load));
    assert_eq!(MediaCurbeLoad::unpack(&words), None);

    // MEDIA_STATE_FLUSH: Sub Opcode 4, Length 0; DW1 Flush to GO bit 7
    // (0x80) | Interface Descriptor Offset 5.
    let flush = MediaStateFlush {
        flush_to_go: true,
        interface_descriptor: 5,
    };
    assert_eq!(flush.pack(), [0x7004_0000, 0x85]);
    assert_eq!(MediaStateFlush::unpack(&[0x7004_0000, 0x85]), Some(flush));
}

#[test]
fn gpgpu_walker() {
    let cmd = GpgpuWalker {
        interface_descriptor: 0,
        indirect_length: 0x60,
        indirect_offset: 0x2000,
        simd: Simd::Simd16,
        threads: [4, 1, 1],
        start: [0; 3],
        groups: [10, 2, 1],
        right_mask: 0x00FF,
        bottom_mask: 0xFFFF,
    };
    // DW0: 3 << 29 | Pipeline 2 << 27 | Media Opcode 1 << 24 (0x0100_0000)
    // | SubOpcode 5 << 16 (0x0005_0000) | Length 0Dh = 0x7105_000D.
    // DW4: SIMD16 = 1 in 31:30 = 0x4000_0000; width 4 → max 3 in 5:0;
    // height and depth 1 → 0.
    // DW5 start X, DW6 reserved, DW7 X groups, DW8 start Y, DW9 reserved,
    // DW10 Y groups, DW11 start Z, DW12 Z groups, DW13/14 the masks.
    let words = [
        0x7105_000D,
        0,
        0x60,
        0x2000,
        0x4000_0003,
        0,
        0,
        10,
        0,
        0,
        2,
        0,
        1,
        0x00FF,
        0xFFFF,
    ];
    assert_eq!(cmd.pack(), words);
    assert_eq!(GpgpuWalker::unpack(&words), Some(cmd));

    let shaped = GpgpuWalker {
        simd: Simd::Simd32,
        threads: [8, 2, 3],
        start: [1, 2, 3],
        ..cmd
    };
    assert_eq!(GpgpuWalker::unpack(&shaped.pack()), Some(shaped));
}

#[test]
fn interface_descriptor() {
    let idd = InterfaceDescriptorData {
        kernel_start: 0x1_2340,
        preemption_disable: false,
        denorms_by_kernel: true,
        single_program_flow: false,
        high_priority: false,
        alternate_float: false,
        sampler_pointer: 0,
        sampler_count: 0,
        binding_table_pointer: 0,
        binding_table_count: 0,
        per_thread_registers: 3,
        constant_offset: 0,
        rounding: Rounding::Rtne,
        barrier: true,
        slm: slm_encoding(4096).unwrap(),
        over_dispatch: 0,
        threads: 4,
        cross_thread_registers: 2,
    };
    // DW0: 0x1_2340 (64-byte aligned, 5:0 zero). DW1: high 0.
    // DW2: Denorm Mode bit 19 = 0x0008_0000; IEEE (bit 16 = 0).
    // DW5: 3 registers per thread in 31:16 = 0x0003_0000.
    // DW6: RTNE 0 in 23:22; Barrier bit 21 = 0x0020_0000; SLM 4 KiB encodes
    // as 3 in 20:16 = 0x0003_0000; 4 threads: 0x0023_0004.
    // DW7: 2 cross-thread registers.
    let words = [
        0x0001_2340,
        0,
        0x0008_0000,
        0,
        0,
        0x0003_0000,
        0x0023_0004,
        2,
    ];
    assert_eq!(idd.pack(), words);
    assert_eq!(InterfaceDescriptorData::unpack(&words), Some(idd));

    let other = InterfaceDescriptorData {
        kernel_start: 0x3_0000_0040,
        preemption_disable: true,
        single_program_flow: true,
        high_priority: true,
        alternate_float: true,
        sampler_pointer: 0x1E0,
        sampler_count: 4,
        binding_table_pointer: 0x7FE0,
        binding_table_count: 31,
        constant_offset: 1983,
        rounding: Rounding::Rtz,
        over_dispatch: 3,
        ..idd
    };
    assert_eq!(InterfaceDescriptorData::unpack(&other.pack()), Some(other));
}

#[test]
fn slm_sizes() {
    // TGL Vol 2d pp. 651-652: 0, 1K, 2K, 4K, 8K, 16K, 32K, 64K → 0..=7.
    let sizes = [0, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
    for (code, bytes) in (0..).zip(sizes) {
        assert_eq!(slm_encoding(bytes), Some(code));
    }
    assert_eq!(slm_encoding(3000), None);
    assert_eq!(slm_encoding(128 * 1024), None);
}
