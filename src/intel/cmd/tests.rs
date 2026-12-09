//! The commands both generations share. Each expected word is worked out
//! by hand from the PRM tables quoted in the comments.

use super::*;

#[test]
fn mi_noop_and_batch_buffer_end() {
    // MI_NOOP: Command Type 0, Opcode 0, no ID write: all zero.
    assert_eq!(MiNoop.pack(), [0x0000_0000]);
    // MI_BATCH_BUFFER_END: Opcode 0Ah in 28:23. 0x0A = 0b1010, shifted by
    // 23: bits 24 and 26 = 0x0100_0000 + 0x0400_0000 = 0x0500_0000.
    assert_eq!(MiBatchBufferEnd.pack(), [0x0500_0000]);
    assert_eq!(MiNoop::unpack(&[0]), Some(MiNoop));
    assert_eq!(
        MiBatchBufferEnd::unpack(&[0x0500_0000]),
        Some(MiBatchBufferEnd)
    );
    assert_eq!(MiBatchBufferEnd::unpack(&[0x0500_0001]), None);
    assert_eq!(MiNoop::unpack(&[]), None);
}

#[test]
fn mi_store_data_imm() {
    let dword = MiStoreDataImm {
        address: 0x0000_1234_5678_9ABC,
        data: 0xDEAD_BEEF,
    };
    // DW0: Opcode 20h in 28:23 = bit 28 = 0x1000_0000; DWord Length 2.
    // DW1: address bits 31:2 with 1:0 zero (0x...BC ends in 0b00).
    // DW2: address bits 63:32. DW3: the data.
    let words = [0x1000_0002, 0x5678_9ABC, 0x0000_1234, 0xDEAD_BEEF];
    assert_eq!(dword.pack(), words);
    assert_eq!(MiStoreDataImm::unpack(&words), Some(dword));

    let qword = MiStoreDataImmQword {
        address: 0x1_0000_0008,
        data: 0x1122_3344_5566_7788,
    };
    // DW0: 0x1000_0000 | Store Qword (bit 21, 0x0020_0000) | Length 3.
    let words = [
        0x1020_0003,
        0x0000_0008,
        0x0000_0001,
        0x5566_7788,
        0x1122_3344,
    ];
    assert_eq!(qword.pack(), words);
    assert_eq!(MiStoreDataImmQword::unpack(&words), Some(qword));
    // The dword form is not the qword form.
    assert_eq!(MiStoreDataImm::unpack(&words), None);
}

#[test]
fn pipe_control_timestamp_and_immediate() {
    let timestamp = PipeControl {
        dw0: gen12::pc::HDC_PIPELINE_FLUSH,
        dw1: gen12::pc::CS_STALL | gen12::pc::DC_FLUSH,
        post_sync: PostSync::Timestamp,
        address: 0x1_0000_1000,
    };
    // DW0: 3 << 29 = 0x6000_0000, 3 << 27 = 0x1800_0000, 2 << 24 =
    // 0x0200_0000, Length 4: 0x7A00_0004; HDC Pipeline Flush bit 9 = 0x200.
    // DW1: CS Stall bit 20 = 0x0010_0000, DC Flush bit 5 = 0x20, Post Sync
    // Operation 3 in 15:14 = 0xC000: 0x0010_C020.
    let words = [0x7A00_0204, 0x0010_C020, 0x0000_1000, 0x0000_0001, 0, 0];
    assert_eq!(timestamp.pack(), words);
    assert_eq!(PipeControl::unpack(&words), Some(timestamp));

    let seqno = PipeControl {
        dw0: 0,
        dw1: gen12::pc::CS_STALL | gen12::pc::PIPE_CONTROL_FLUSH,
        post_sync: PostSync::Immediate(42),
        address: 0x2000_0008,
    };
    // DW1: 0x0010_0000 | Pipe Control Flush bit 7 (0x80) | Post Sync 1 in
    // 15:14 (0x4000) = 0x0010_4080. DW4..5 the immediate qword.
    let words = [0x7A00_0004, 0x0010_4080, 0x2000_0008, 0, 42, 0];
    assert_eq!(seqno.pack(), words);
    assert_eq!(PipeControl::unpack(&words), Some(seqno));

    // Post Sync 2 (PS depth count) is not modelled.
    assert_eq!(
        PipeControl::unpack(&[0x7A00_0004, 0x8000, 0, 0, 0, 0]),
        None
    );
    // Wrong length.
    assert_eq!(PipeControl::unpack(&[0x7A00_0005, 0, 0, 0, 0, 0, 0]), None);
}

#[test]
fn bases_and_sizes() {
    let base = Base {
        address: 0x1_0000_0000,
        mocs: 3,
        modify: true,
    };
    // Bits 63:12 the address (low dword 0), 10:4 MOCS = index << 1 = 6, so
    // 6 << 4 = 0x60, bit 0 Modify Enable: 0x61; high dword 1.
    assert_eq!(base.pack(), [0x0000_0061, 0x0000_0001]);
    assert_eq!(Base::unpack(base.pack()), base);
    // 0xFFFFF pages in 31:12 and Modify Enable: 0xFFFF_F001.
    assert_eq!(Size::MAX.pack(), 0xFFFF_F001);
    assert_eq!(Size::unpack(0xFFFF_F001), Size::MAX);
}

#[test]
fn field_helpers() {
    assert_eq!(put(0b101, 6, 4), 0b101_0000);
    assert_eq!(get(0b101_0000, 6, 4), 0b101);
    assert_eq!(put(u32::MAX, 31, 0), u32::MAX);
    assert_eq!(get(0xF000_0000, 31, 28), 0xF);
    assert!(bit(1 << 7, 7));
    assert_eq!(flag(true, 3), 8);
    assert_eq!(
        qword(lo(0x1234_5678_9ABC_DEF0), hi(0x1234_5678_9ABC_DEF0)),
        0x1234_5678_9ABC_DEF0
    );
    assert_eq!(mocs_index(mocs_field(63)), 63);
}
