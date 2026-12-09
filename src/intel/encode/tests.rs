//! Snapshot tests: a fixed kernel and launch give a fixed batch and state,
//! and the batch decodes, command by command, with the `unpack`s.

use super::*;
use crate::intel::cmd::gen12::{
    self as g12, GpgpuWalker, MediaCurbeLoad, MediaInterfaceDescriptorLoad, MediaStateFlush,
    MediaVfeState,
};
use crate::intel::cmd::gen125::{self as g125, CfeState, ComputeWalker, StateComputeMode};
use crate::intel::cmd::{MiBatchBufferEnd, MiNoop, PipeControl, PostSync};
use crate::intel::transport::Ip;

const W: u64 = 0x1_0000_0000;

fn ip(major: u16, minor: u16) -> Ip {
    Ip {
        major,
        minor,
        revision: 0,
    }
}

fn xe_lp() -> Platform {
    Platform::for_ip(ip(12, 0)).unwrap()
}

/// Xe-HPG with a MOCS index filled in for the test only: the PRM leaves it
/// open, so this is not a hardware fact.
fn xe_hpg_with_test_mocs() -> Platform {
    Platform {
        mocs_uncached: Some(1),
        ..Platform::for_ip(ip(12, 55)).unwrap()
    }
}

const FENCE: Fence = Fence {
    start: W + 0x2000,
    end: W + 0x2008,
    seqno_va: W + 0x2010,
    seqno: 7,
};

fn cross_thread() -> Vec<u8> {
    (0..40).collect()
}

fn kernel(simd: u32, inline_bytes: u32, order: PayloadOrder) -> Kernel {
    Kernel {
        isa_offset: 0x40,
        simd,
        grf_count: 128,
        per_thread: PerThread::LocalIds { dims: 1 },
        cross_thread_bytes: 40,
        inline_bytes,
        order,
        barrier: false,
        slm_bytes: 0,
        systolic: false,
    }
}

/// One decoded command.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Cmd {
    Noop,
    End,
    PipeControl(PipeControl),
    Select12(g12::PipelineSelect),
    Select125(g125::PipelineSelect),
    Sba12(g12::StateBaseAddress),
    Sba125(g125::StateBaseAddress),
    Vfe(MediaVfeState),
    Curbe(MediaCurbeLoad),
    Idl(MediaInterfaceDescriptorLoad),
    Flush(MediaStateFlush),
    Gpgpu(GpgpuWalker),
    ComputeMode(StateComputeMode),
    Cfe(CfeState),
    Compute(Box<ComputeWalker>),
}

/// Decodes a batch with the `unpack`s of `generation`; panics on anything
/// it does not know.
pub(crate) fn decode(dws: &[u32], generation: Gen) -> Vec<Cmd> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < dws.len() {
        let rest = &dws[at..];
        let (cmd, len) = match (rest[0], generation) {
            (0, _) => (MiNoop::unpack(rest).map(|_| Cmd::Noop), 1),
            (0x0500_0000, _) => (MiBatchBufferEnd::unpack(rest).map(|_| Cmd::End), 1),
            (dw, _) if dw & 0xFFFF_00FF == 0x7A00_0004 => {
                (PipeControl::unpack(rest).map(Cmd::PipeControl), 6)
            }
            (dw, Gen::Gen12) if dw >> 16 == 0x6904 => {
                (g12::PipelineSelect::unpack(rest).map(Cmd::Select12), 1)
            }
            (dw, Gen::Gen125) if dw >> 16 == 0x6904 => {
                (g125::PipelineSelect::unpack(rest).map(Cmd::Select125), 1)
            }
            (0x6101_0014, Gen::Gen12) => (g12::StateBaseAddress::unpack(rest).map(Cmd::Sba12), 22),
            (0x6101_0014, Gen::Gen125) => {
                (g125::StateBaseAddress::unpack(rest).map(Cmd::Sba125), 22)
            }
            (0x7000_0007, _) => (MediaVfeState::unpack(rest).map(Cmd::Vfe), 9),
            (0x7001_0002, _) => (MediaCurbeLoad::unpack(rest).map(Cmd::Curbe), 4),
            (0x7002_0002, _) => (MediaInterfaceDescriptorLoad::unpack(rest).map(Cmd::Idl), 4),
            (0x7004_0000, _) => (MediaStateFlush::unpack(rest).map(Cmd::Flush), 2),
            (0x7105_000D, _) => (GpgpuWalker::unpack(rest).map(Cmd::Gpgpu), 15),
            (0x6105_0000, _) => (StateComputeMode::unpack(rest).map(Cmd::ComputeMode), 2),
            (0x7200_0004, _) => (CfeState::unpack(rest).map(Cmd::Cfe), 6),
            (dw, _) if dw & !(1 << 14) == 0x7208_0025 => (
                ComputeWalker::unpack(rest).map(|w| Cmd::Compute(Box::new(w))),
                39,
            ),
            (dw, _) => panic!("unknown command {dw:#010x} at dword {at}"),
        };
        out.push(cmd.unwrap_or_else(|| panic!("bad command at dword {at}")));
        at += len;
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// Xe-LP, one SIMD16 launch of 4 groups × 24 items with local IDs in X and
/// 40 bytes of cross-thread data, per-thread data first (indirect).
#[rustfmt::skip]
const XE_LP_BATCH: &[u32] = &[
    // PIPE_CONTROL: HDC flush; CS stall, render target and depth flush.
    0x7A00_0204, 0x0010_1001, 0, 0, 0, 0,
    // PIPELINE_SELECT GPGPU.
    0x6904_0302,
    // PIPE_CONTROL: HDC flush; CS stall, render target flush.
    0x7A00_0204, 0x0010_1000, 0, 0, 0, 0,
    // STATE_BASE_ADDRESS: every base W with MOCS 3, sizes 4 GiB - 4 KiB.
    0x6101_0014, 0x61, 1, 0x0006_0000, 0x61, 1, 0x61, 1, 0x61, 1, 0x61, 1,
    0xFFFF_F001, 0xFFFF_F001, 0xFFFF_F001, 0xFFFF_F001, 0, 0, 0, 0, 0, 0,
    // PIPE_CONTROL: CS stall.
    0x7A00_0004, 0x0010_0000, 0, 0, 0, 0,
    // MEDIA_VFE_STATE: 672 threads, 128 URB entries of 4 registers.
    0x7000_0007, 0, 0, 0x029F_8000, 0, 0x0004_0000, 0, 0, 0,
    // PIPE_CONTROL: CS stall, start timestamp to W + 0x2000.
    0x7A00_0004, 0x0010_C000, 0x2000, 1, 0, 0,
    // MEDIA_STATE_FLUSH, MEDIA_INTERFACE_DESCRIPTOR_LOAD from W + 0x10_0000.
    0x7004_0000, 0,
    0x7002_0002, 0, 0x20, 0x0010_0000,
    // GPGPU_WALKER: 128 bytes of indirect data at W + 0x10_0040, SIMD16,
    // 2 threads, 4 × 1 × 1 groups, last thread 8 lanes.
    0x7105_000D, 0, 0x80, 0x0010_0040, 0x4000_0001, 0, 0, 4, 0, 0, 1, 0, 1, 0xFF, 0xFFFF,
    // MEDIA_STATE_FLUSH.
    0x7004_0000, 0,
    // PIPE_CONTROL: HDC flush; CS stall, DC flush, end timestamp.
    0x7A00_0204, 0x0010_C020, 0x2008, 1, 0, 0,
    // PIPE_CONTROL: CS stall, Pipe Control Flush, seqno 7 to W + 0x2010.
    0x7A00_0004, 0x0010_4080, 0x2010, 1, 7, 0,
    // MI_BATCH_BUFFER_END; 92 dwords, already a whole qword.
    0x0500_0000,
];

/// The state of [`XE_LP_BATCH`]: the interface descriptor (64 bytes), then
/// the cross-thread data padded to 2 registers, then each thread's X IDs.
const XE_LP_STATE: &str = concat!(
    // INTERFACE_DESCRIPTOR_DATA: kernel 0x40; denorms by kernel; 1 per-thread
    // register; 2 threads; 2 cross-thread registers. Padding to 64.
    "40000000",
    "00000000",
    "00000800",
    "00000000",
    "00000000",
    "00000100",
    "02000000",
    "02000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
    // Cross-thread data 0..40, zero-padded to 64 bytes.
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
    "2021222324252627000000000000000000000000000000000000000000000000",
    // Thread 0: X = 0..16; thread 1: X = 16..24, then zero lanes.
    "00000100020003000400050006000700080009000a000b000c000d000e000f00",
    "1000110012001300140015001600170000000000000000000000000000000000",
);

#[test]
fn xe_lp_snapshot() {
    let k = kernel(16, 0, PayloadOrder::PerThreadFirst);
    let data = cross_thread();
    let launch = Launch {
        kernel: &k,
        groups: [4, 1, 1],
        local: [24, 1, 1],
        cross_thread: &data,
        after_previous: false,
    };
    let target = Target {
        window: W,
        state_va: W + 0x10_0000,
        max_threads: 672,
        render: true,
    };
    let batch = encode(&xe_lp(), &target, &[launch], &FENCE).unwrap();
    assert_eq!(batch.commands, XE_LP_BATCH);
    assert_eq!(hex(&batch.state), XE_LP_STATE);
    assert_eq!(batch.command_bytes().len(), XE_LP_BATCH.len() * 4);

    let cmds = decode(&batch.commands, Gen::Gen12);
    let Cmd::Gpgpu(walker) = &cmds[9] else {
        panic!("{:?}", cmds[9]);
    };
    assert_eq!(walker.threads, [2, 1, 1]);
    assert_eq!(walker.indirect_offset, 0x10_0040);
    let Cmd::Idl(load) = &cmds[8] else { panic!() };
    let at = (load.offset - 0x10_0000) as usize;
    let words: Vec<u32> = batch.state[at..at + 32]
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let idd = g12::InterfaceDescriptorData::unpack(&words).unwrap();
    assert_eq!((idd.kernel_start, idd.threads), (0x40, 2));
    assert_eq!(
        (idd.per_thread_registers, idd.cross_thread_registers),
        (1, 2)
    );
    assert!(idd.denorms_by_kernel && !idd.alternate_float);
    assert_eq!(idd.rounding, g12::Rounding::Rtne);
    assert_eq!(cmds.last(), Some(&Cmd::End));
}

/// Xe-HPG, one SIMD16 launch of 16 groups × 64 items with generated X IDs
/// and 40 bytes of cross-thread data, 32 of them inline.
#[rustfmt::skip]
const XE_HPG_BATCH: &[u32] = &[
    // PIPELINE_SELECT GPGPU, no systolic.
    0x6904_8302,
    // PIPE_CONTROL: HDC and untyped L1 flush; CS stall, DC flush.
    0x7A00_0A04, 0x0010_0020, 0, 0, 0, 0,
    // STATE_COMPUTE_MODE: force non-coherent.
    0x6105_0000, 0x8018_0010,
    // STATE_BASE_ADDRESS: bases W with the test MOCS 1; L1 write-bypass.
    0x6101_0014, 0x21, 1, 0x0002_0001, 0x21, 1, 0x21, 1, 0x21, 1, 0x21, 1,
    0xFFFF_F001, 0xFFFF_F001, 0xFFFF_F001, 0xFFFF_F001, 0, 0, 0, 0, 0, 0,
    // CFE_STATE: 4096 threads, normal over-dispatch.
    0x7200_0004, 0, 0, 0x1000_8000, 0, 0,
    // PIPE_CONTROL: start timestamp.
    0x7A00_0004, 0x0010_C000, 0x2000, 1, 0, 0,
    // COMPUTE_WALKER: 64 bytes indirect at W + 0x10_0000; SIMD16, generate
    // and emit X, inline; local 64 × 1 × 1; 16 × 1 × 1 groups.
    0x7208_0025, 0, 0x40, 0x0010_0000, 0x6602_0000, 0xFFFF, 0x3F, 16, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 0,
    // its INTERFACE_DESCRIPTOR_DATA: kernel 0x40, denorms by kernel, 4
    // threads.
    0x40, 0, 0x0008_0000, 0, 0, 4, 0, 0,
    // its POSTSYNC_DATA: none.
    0, 0, 0, 0, 0,
    // its inline data: cross-thread bytes 0..32.
    0x0302_0100, 0x0706_0504, 0x0B0A_0908, 0x0F0E_0D0C,
    0x1312_1110, 0x1716_1514, 0x1B1A_1918, 0x1F1E_1D1C,
    // PIPE_CONTROL: HDC and untyped flush; CS stall, DC flush, end
    // timestamp.
    0x7A00_0A04, 0x0010_C020, 0x2008, 1, 0, 0,
    // PIPE_CONTROL: seqno.
    0x7A00_0004, 0x0010_4080, 0x2010, 1, 7, 0,
    0x0500_0000, 0,
];

/// The state of [`XE_HPG_BATCH`]: cross-thread bytes 32..40, padded to 64.
const XE_HPG_STATE: &str = concat!(
    "2021222324252627000000000000000000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000000",
);

#[test]
fn xe_hpg_snapshot() {
    let k = kernel(16, 32, PayloadOrder::PerThreadFirst);
    let data = cross_thread();
    let launch = Launch {
        kernel: &k,
        groups: [16, 1, 1],
        local: [64, 1, 1],
        cross_thread: &data,
        after_previous: false,
    };
    let target = Target {
        window: W,
        state_va: W + 0x10_0000,
        max_threads: 4096,
        render: false,
    };
    let batch = encode(&xe_hpg_with_test_mocs(), &target, &[launch], &FENCE).unwrap();
    assert_eq!(batch.commands, XE_HPG_BATCH);
    assert_eq!(hex(&batch.state), XE_HPG_STATE);

    let cmds = decode(&batch.commands, Gen::Gen125);
    let Cmd::Compute(walker) = &cmds[6] else {
        panic!("{:?}", cmds[6]);
    };
    assert!(walker.generate_local_id && walker.emit_inline);
    assert_eq!(walker.emit_local, 1);
    assert_eq!(walker.descriptor.threads, 4);
    assert_eq!(walker.descriptor.rounding, g12::Rounding::Rtne);
    assert!(walker.descriptor.denorms_by_kernel);
    let Cmd::PipeControl(end) = &cmds[7] else {
        panic!()
    };
    assert_eq!(
        (end.post_sync, end.address),
        (PostSync::Timestamp, FENCE.end)
    );
}

fn target(render: bool) -> Target {
    Target {
        window: W,
        state_va: W + 0x10_0000,
        max_threads: 672,
        render,
    }
}

#[test]
fn xe_lp_curbe_launches_with_a_barrier() {
    let k = kernel(8, 0, PayloadOrder::CrossThreadFirst);
    let data = cross_thread();
    let first = Launch {
        kernel: &k,
        groups: [2, 3, 1],
        local: [16, 1, 1],
        cross_thread: &data,
        after_previous: false,
    };
    let second = Launch {
        after_previous: true,
        ..first
    };
    let batch = encode(&xe_lp(), &target(false), &[first, second], &FENCE).unwrap();
    let cmds = decode(&batch.commands, Gen::Gen12);

    // On a compute engine: no render target or depth flush anywhere.
    for cmd in &cmds {
        if let Cmd::PipeControl(pc) = cmd {
            assert_eq!(
                pc.dw1 & (g12::pc::RENDER_TARGET_CACHE_FLUSH | g12::pc::DEPTH_CACHE_FLUSH),
                0
            );
            assert_ne!(pc.dw1 & g12::pc::CS_STALL, 0);
        }
    }
    // CURBE: cross-thread 2 registers + 2 threads × 1 register = 128 bytes.
    let curbes: Vec<_> = cmds
        .iter()
        .filter_map(|c| {
            if let Cmd::Curbe(c) = c {
                Some(*c)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(curbes.len(), 2);
    assert_eq!(curbes[0].length, 128);
    let Some(Cmd::Vfe(vfe)) = cmds.iter().find(|c| matches!(c, Cmd::Vfe(_))) else {
        panic!()
    };
    assert_eq!(vfe.curbe_size, 4);
    // The walkers take no indirect data; groups 2 × 3 × 1.
    let walkers: Vec<_> = cmds
        .iter()
        .filter_map(|c| {
            if let Cmd::Gpgpu(w) = c {
                Some(*w)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(walkers.len(), 2);
    assert_eq!(
        (walkers[0].indirect_length, walkers[0].groups),
        (0, [2, 3, 1])
    );
    assert_eq!(
        (walkers[0].right_mask, walkers[0].bottom_mask),
        (0xFF, 0xFF)
    );
    // Between the walkers: a stalling PIPE_CONTROL with the HDC flush.
    let second_at = cmds
        .iter()
        .rposition(|c| matches!(c, Cmd::Gpgpu(_)))
        .unwrap();
    let barrier = cmds[..second_at]
        .iter()
        .rev()
        .find_map(|c| {
            if let Cmd::PipeControl(pc) = c {
                Some(*pc)
            } else {
                None
            }
        })
        .unwrap();
    assert_eq!(barrier.dw0, g12::pc::HDC_PIPELINE_FLUSH);
    assert_eq!(barrier.post_sync, PostSync::None);
    // The CURBE data: cross-thread then thread 0 and 1 X IDs.
    let at = (curbes[1].offset - 0x10_0000) as usize;
    assert_eq!(batch.state[at..at + 40], data[..]);
    assert_eq!(batch.state[at + 64..at + 66], [0, 0]);
    assert_eq!(batch.state[at + 96..at + 98], [8, 0]);
}

#[test]
fn xe_hpg_systolic_and_barrier() {
    let mut k = kernel(32, 0, PayloadOrder::PerThreadFirst);
    k.systolic = true;
    k.barrier = true;
    k.slm_bytes = 8192;
    k.per_thread = PerThread::LocalIds { dims: 3 };
    let data = cross_thread();
    let first = Launch {
        kernel: &k,
        groups: [1, 1, 1],
        local: [16, 4, 3],
        cross_thread: &data,
        after_previous: false,
    };
    let second = Launch {
        after_previous: true,
        ..first
    };
    let batch = encode(
        &xe_hpg_with_test_mocs(),
        &target(false),
        &[first, second],
        &FENCE,
    )
    .unwrap();
    let cmds = decode(&batch.commands, Gen::Gen125);
    assert_eq!(
        cmds[0],
        Cmd::Select125(g125::PipelineSelect {
            pipeline: g12::Pipeline::Gpgpu,
            systolic: true
        })
    );
    let walkers: Vec<_> = cmds
        .iter()
        .filter_map(|c| {
            if let Cmd::Compute(w) = c {
                Some(w)
            } else {
                None
            }
        })
        .collect();
    let w = walkers[0];
    // 192 items in SIMD32: 6 threads, the last one full.
    assert_eq!((w.descriptor.threads, w.execution_mask), (6, u32::MAX));
    assert_eq!((w.descriptor.barriers, w.descriptor.slm), (1, 4));
    // All 40 bytes indirect, no inline data.
    assert!(!w.emit_inline);
    assert_eq!(w.indirect_length, 64);
    assert_eq!(w.local, [16, 4, 3]);
    assert!(w.systolic);
    let barrier_at = cmds
        .iter()
        .rposition(|c| matches!(c, Cmd::Compute(_)))
        .unwrap()
        - 1;
    let Cmd::PipeControl(barrier) = &cmds[barrier_at] else {
        panic!("{:?}", cmds[barrier_at]);
    };
    assert_eq!(
        barrier.dw0,
        g12::pc::HDC_PIPELINE_FLUSH | g125::pc::UNTYPED_DATAPORT_FLUSH
    );
}

fn one(platform: &Platform, k: &Kernel, local: [u32; 3], target: &Target) -> Result<Batch> {
    let data = vec![0; k.cross_thread_bytes as usize];
    let launch = Launch {
        kernel: k,
        groups: [1, 1, 1],
        local,
        cross_thread: &data,
        after_previous: false,
    };
    encode(platform, target, &[launch], &FENCE)
}

#[test]
fn open_facts_are_refused() {
    let k = kernel(16, 32, PayloadOrder::PerThreadFirst);
    // The real 12.55 platform: MOCS open.
    let dg2 = Platform::for_ip(ip(12, 55)).unwrap();
    let err = one(&dg2, &k, [64, 1, 1], &target(false)).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref s) if s.contains("MOCS")),
        "{err:?}"
    );
    // A generation without a public PRM.
    let xe2 = Platform {
        generation: Gen::Gen20,
        name: "Xe2",
        ..xe_hpg_with_test_mocs()
    };
    assert!(matches!(
        one(&xe2, &k, [64, 1, 1], &target(false)),
        Err(Error::Unsupported(_))
    ));
    // Walker-generated local IDs need power-of-two X and Y.
    let hpg = xe_hpg_with_test_mocs();
    assert!(matches!(
        one(&hpg, &k, [24, 1, 1], &target(false)),
        Err(Error::Unsupported(_))
    ));
    assert!(one(&hpg, &k, [8, 2, 3], &target(false)).is_err());
    let k3 = Kernel {
        per_thread: PerThread::LocalIds { dims: 3 },
        ..k
    };
    assert!(one(&hpg, &k3, [8, 2, 3], &target(false)).is_ok());
    // Large GRF.
    let big = Kernel {
        grf_count: 256,
        ..k
    };
    assert!(matches!(
        one(&hpg, &big, [64, 1, 1], &target(false)),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn bad_inputs_are_rejected() {
    let lp = xe_lp();
    let k = kernel(16, 0, PayloadOrder::PerThreadFirst);
    let invalid = |r: Result<Batch>| matches!(r, Err(Error::InvalidArgument(_)));
    let mut t = target(true);
    t.window = W + 0x1000;
    assert!(invalid(one(&lp, &k, [16, 1, 1], &t)));
    let mut t = target(true);
    t.state_va = W + 0x10;
    assert!(invalid(one(&lp, &k, [16, 1, 1], &t)));
    let mut t = target(true);
    t.max_threads = 8;
    assert!(invalid(one(&lp, &k, [16, 1, 1], &t)));
    // Too many work-items, a misaligned kernel, an unknown SIMD width.
    assert!(invalid(one(&lp, &k, [1025, 1, 1], &target(true))));
    assert!(invalid(one(
        &lp,
        &Kernel {
            isa_offset: 0x44,
            ..k
        },
        [16, 1, 1],
        &target(true)
    )));
    assert!(invalid(one(
        &lp,
        &Kernel { simd: 4, ..k },
        [16, 1, 1],
        &target(true)
    )));
    // Local IDs in X only, but a Y size.
    assert!(invalid(one(&lp, &k, [8, 2, 1], &target(true))));
    // Indirect cross-thread data without per-thread data.
    let bare = Kernel {
        per_thread: PerThread::None,
        ..k
    };
    assert!(invalid(one(&lp, &bare, [16, 1, 1], &target(true))));
    // ...is fine through CURBE.
    let curbe = Kernel {
        order: PayloadOrder::CrossThreadFirst,
        ..bare
    };
    assert!(one(&lp, &curbe, [16, 1, 1], &target(true)).is_ok());
    // Xe-LP indirect data must start below 512 MiB.
    let mut far = target(true);
    far.state_va = W + (1 << 29);
    assert!(invalid(one(&lp, &k, [16, 1, 1], &far)));
    // Xe-LP has no inline data.
    assert!(invalid(one(
        &lp,
        &Kernel {
            inline_bytes: 32,
            ..k
        },
        [16, 1, 1],
        &target(true)
    )));
    // More than 64 threads per group.
    assert!(matches!(
        one(&lp, &Kernel { simd: 8, ..k }, [1024, 1, 1], &target(true)),
        Err(Error::Unsupported(_))
    ));
    // Wrong cross-thread size, misaligned fence, no launches.
    let data = [0u8; 8];
    let launch = Launch {
        kernel: &k,
        groups: [1, 1, 1],
        local: [16, 1, 1],
        cross_thread: &data,
        after_previous: false,
    };
    assert!(invalid(encode(&lp, &target(true), &[launch], &FENCE)));
    assert!(invalid(encode(&lp, &target(true), &[], &FENCE)));
    let data = cross_thread();
    let launch = Launch {
        cross_thread: &data,
        ..launch
    };
    assert!(encode(&lp, &target(true), &[launch], &FENCE).is_ok());
    let fence = Fence {
        end: W + 4,
        ..FENCE
    };
    assert!(invalid(encode(&lp, &target(true), &[launch], &fence)));
}

#[test]
fn local_ids_fill_lanes_in_x_then_y_then_z() {
    // 4 × 2 × 2 items, SIMD8: thread 1 holds items 8..16.
    let ids = local_ids([4, 2, 2], 3, 8, 1, 32);
    let lane =
        |d: usize, l: usize| u16::from_le_bytes([ids[d * 32 + l * 2], ids[d * 32 + l * 2 + 1]]);
    let xs: Vec<_> = (0..8).map(|l| lane(0, l)).collect();
    let ys: Vec<_> = (0..8).map(|l| lane(1, l)).collect();
    let zs: Vec<_> = (0..8).map(|l| lane(2, l)).collect();
    assert_eq!(xs, [0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(ys, [0, 0, 0, 0, 1, 1, 1, 1]);
    assert_eq!(zs, [1; 8]);
    // SIMD32: two registers per dimension.
    assert_eq!(local_ids([32, 1, 1], 1, 32, 0, 32).len(), 64);
}

#[test]
fn a_fence_only_batch_writes_both_timestamps_then_the_seqno() {
    let batch = fence_only(&xe_lp(), &target(true), &FENCE).unwrap();
    assert_eq!(batch.state, []);
    let cmds = decode(&batch.commands, Gen::Gen12);
    let writes: Vec<_> = cmds
        .iter()
        .filter_map(|c| match c {
            Cmd::PipeControl(p) => Some((p.post_sync, p.address)),
            _ => None,
        })
        .collect();
    assert_eq!(
        writes,
        [
            (PostSync::Timestamp, FENCE.start),
            (PostSync::Timestamp, FENCE.end),
            (PostSync::Immediate(7), FENCE.seqno_va),
        ]
    );
    assert_eq!(cmds[3..], [Cmd::End, Cmd::Noop]);
    assert!(batch.commands.len().is_multiple_of(2));
    let xe2 = Platform {
        generation: Gen::Gen20,
        ..xe_lp()
    };
    assert!(matches!(
        fence_only(&xe2, &target(false), &FENCE),
        Err(Error::Unsupported(_))
    ));
}
