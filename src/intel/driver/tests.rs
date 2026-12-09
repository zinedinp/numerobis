//! The driver over the fake transport, on a hand-built Xe-LP zebin (ZE
//! Info written from the spec's tables, made-up ISA bytes: nothing runs).

#![allow(
    clippy::many_single_char_names,
    reason = "driver d, queues q, buffers x, y, z, value v, kernel k, backend b in short tests"
)]

use std::sync::atomic::Ordering;
use std::time::Duration;

use super::fake::{ALIGN, Fake, Submission, TICKS, VA_START, dwords};
use super::*;
use crate::elem::Format;
use crate::intel::cmd::gen12::{InterfaceDescriptorData, pc};
use crate::intel::cmd::{PipeControl, PostSync};
use crate::intel::encode::tests::Cmd;
use crate::intel::program::tests::{SHT_ZEINFO, ZEBIN, elf, note, sec};
use crate::intel::transport::Ip;
use crate::loader::elf::{SHT_NOTE, SHT_PROGBITS};
use crate::runtime::Backend;
use crate::runtime::backend::{Arg, KernelKey, OpSig};
use crate::runtime::raw::RawBackend;

const XE_LP: Ip = Ip {
    major: 12,
    minor: 0,
    revision: 0,
};
const LONG: Duration = Duration::from_secs(10);

/// Two kernels shaped like the shared ones: `nb_convert(src, dst, len,
/// saturate, from, to, group)` at SIMD16 with x, y, z local ids, and
/// `nb_int_convert(src, dst, len, from, to, group)` at SIMD8 with x ids.
/// Offsets are made up; names, types and meanings are ZE Info's.
const ZE_INFO: &str = "\
---
version:         '1.77'
kernels:
  - name:            nb_convert
    execution_env:
      grf_count:       128
      has_4gb_buffers: true
      simd_size:       16
    payload_arguments:
      - arg_type:        local_size
        offset:          0
        size:            12
      - arg_type:        group_count
        offset:          12
        size:            12
      - arg_type:        arg_bypointer
        offset:          24
        size:            8
        arg_index:       0
        addrmode:        stateless
        addrspace:       global
        access_type:     readonly
      - arg_type:        arg_bypointer
        offset:          32
        size:            8
        arg_index:       1
        addrmode:        stateless
        addrspace:       global
        access_type:     readwrite
      - arg_type:        arg_byvalue
        offset:          40
        size:            4
        arg_index:       2
      - arg_type:        arg_byvalue
        offset:          44
        size:            4
        arg_index:       3
      - arg_type:        arg_byvalue
        offset:          48
        size:            4
        arg_index:       4
      - arg_type:        arg_byvalue
        offset:          52
        size:            4
        arg_index:       5
      - arg_type:        arg_byvalue
        offset:          56
        size:            4
        arg_index:       6
      - arg_type:        global_size
        offset:          60
        size:            12
    per_thread_payload_arguments:
      - arg_type:        local_id
        offset:          0
        size:            96
  - name:            nb_int_convert
    execution_env:
      barrier_count:   1
      grf_count:       128
      has_4gb_buffers: true
      simd_size:       8
    payload_arguments:
      - arg_type:        arg_bypointer
        offset:          0
        size:            8
        arg_index:       0
        addrmode:        stateless
        addrspace:       global
        access_type:     readonly
      - arg_type:        arg_bypointer
        offset:          8
        size:            8
        arg_index:       1
        addrmode:        stateless
        addrspace:       global
        access_type:     readwrite
      - arg_type:        arg_byvalue
        offset:          16
        size:            4
        arg_index:       2
      - arg_type:        enqueued_local_size
        offset:          20
        size:            4
    per_thread_payload_arguments:
      - arg_type:        local_id
        offset:          0
        size:            32
...
";

/// Made-up ISA: 200 and 72 bytes, so the second kernel needs aligning.
fn isa(seed: u8, len: u8) -> Vec<u8> {
    (0..len).map(|i| seed ^ i).collect()
}

/// The zebin, with a product-config note for `gmd` (a `GFX_GMD_ID`) if given.
fn zebin(gmd: Option<u32>) -> Vec<u8> {
    let mut notes = note("INTELGT", 4, b"1.77\0");
    if let Some(g) = gmd {
        notes.extend(note("INTELGT", 6, &g.to_le_bytes()));
    }
    elf(
        ZEBIN,
        &[
            sec(".text", SHT_PROGBITS, []),
            sec(".text.nb_convert", SHT_PROGBITS, isa(0xa0, 200)),
            sec(".text.nb_int_convert", SHT_PROGBITS, isa(0x50, 72)),
            sec(".ze_info", SHT_ZEINFO, ZE_INFO),
            sec(".note.intelgt.compat", SHT_NOTE, notes),
        ],
    )
}

const ORDER: Options = Options {
    order: Some(PayloadOrder::PerThreadFirst),
};

fn open_with(fake: Fake, options: Options) -> Result<(IntelDriver<Fake>, IntelQueues)> {
    IntelDriver::open(fake, Platform::for_ip(XE_LP)?, &zebin(None), options)
}

fn open(fake: Fake) -> (IntelDriver<Fake>, IntelQueues) {
    open_with(fake, ORDER).unwrap()
}

fn backend() -> RawBackend<IntelDriver<Fake>> {
    let (d, q) = open(Fake::new(XE_LP));
    RawBackend::new(d, q).unwrap()
}

fn last(d: &IntelDriver<Fake>) -> (u64, u64, Vec<Cmd>) {
    d.transport().submissions(|s: &[Submission]| {
        let s = s.last().expect("a submission");
        (s.value, s.batch_va, s.cmds.clone())
    })
}

fn violations(d: &IntelDriver<Fake>) {
    let v = d.transport().violations();
    assert!(v.is_empty(), "{v:#?}");
}

fn convert_args(src: u64, dst: u64, n: u32) -> Vec<Word> {
    vec![
        Word::Buf {
            addr: src,
            bytes: 4096,
        },
        Word::Buf {
            addr: dst,
            bytes: 4096,
        },
        Word::B32(n),
        Word::B32(1),
        Word::B32(0x11),
        Word::B32(0x22),
        Word::B32(1),
    ]
}

fn item(words: Vec<Word>, items: u32) -> Item {
    Item {
        symbol: "nb_convert",
        words,
        items,
    }
}

#[test]
fn opens_and_passes_the_self_test() {
    let b = backend();
    let d = b.driver();
    violations(d);
    let info = d.info();
    assert_eq!((info.timelines, info.compute), (1, 0));
    assert_eq!(info.copies, Copies::Cpu);
    assert_eq!(info.features.tiers, [Tier::Emulated]);
    assert!(
        info.features.name.contains("Xe-LP"),
        "{}",
        info.features.name
    );
    assert!(d.has_kernel("nb_convert") && d.has_kernel("nb_int_convert"));
    assert!(!d.has_kernel("nb_gemm_f"));
    // The self-test's Nop: two timestamps and the seqno, nothing else.
    let (value, batch, cmds) = last(d);
    assert_eq!(value, 1);
    let writes: Vec<_> = cmds
        .iter()
        .filter_map(|c| match c {
            Cmd::PipeControl(p) => Some(p.post_sync),
            _ => None,
        })
        .collect();
    assert_eq!(
        writes,
        [
            PostSync::Timestamp,
            PostSync::Timestamp,
            PostSync::Immediate(1)
        ]
    );
    assert!((VA_START..VA_START + (1 << 32)).contains(&batch));
    let p = Point {
        timeline: 0,
        value: 1,
    };
    assert!(d.done(p));
    assert_eq!(d.elapsed(p), Some(Duration::from_micros(100)));
}

#[test]
fn the_isa_is_uploaded_aligned_and_padded() {
    let (d, _q) = open(Fake::new(XE_LP));
    let platform = Platform::for_ip(XE_LP).unwrap();
    let starts: Vec<u32> = d.kernels.iter().map(|k| k.kernel.isa_offset).collect();
    assert_eq!(starts, [0, 256]);
    let fake = d.transport();
    assert_eq!(fake.read(VA_START, 200).unwrap(), isa(0xa0, 200));
    assert_eq!(fake.read(VA_START + 256, 72).unwrap(), isa(0x50, 72));
    let pad = u64::from(platform.isa_padding);
    assert!(
        fake.read(VA_START + 328, pad)
            .unwrap()
            .iter()
            .all(|&b| b == 0)
    );
    // User buffers come after the arenas, on the transport's alignment.
    let m = d.alloc(1, MemKind::Device).unwrap();
    assert!(d.addr(&m) >= d.ring_va + SLOTS as u64 * SLOT_BYTES);
    assert_eq!((d.addr(&m) % ALIGN, d.size(&m)), (0, ALIGN));
    let va = d.addr(&m);
    d.free(m);
    let again = d.alloc(ALIGN, MemKind::Staging).unwrap();
    assert_eq!(d.addr(&again), va);
    d.free(again);
}

#[test]
fn a_launch_carries_its_kernel_and_its_payload() {
    let (d, mut q) = open(Fake::new(XE_LP));
    let (x, y) = (
        d.alloc(4096, MemKind::Device).unwrap(),
        d.alloc(4096, MemKind::Device).unwrap(),
    );
    let words = convert_args(d.addr(&x), d.addr(&y), 1000);
    let v = d
        .submit(&mut q, 0, Work::Launch(&[item(words.clone(), 1000)]), &[])
        .unwrap();
    violations(&d);
    let (value, _, cmds) = last(&d);
    assert_eq!(value, v);

    // The descriptor's kernel start is the uploaded nb_convert.
    let fake = d.transport();
    let Some(Cmd::Idl(load)) = cmds.iter().find(|c| matches!(c, Cmd::Idl(_))) else {
        panic!("no MEDIA_INTERFACE_DESCRIPTOR_LOAD");
    };
    let raw = fake.read(VA_START + u64::from(load.offset), 32).unwrap();
    let dws = dwords(&raw);
    let idd = InterfaceDescriptorData::unpack(&dws).unwrap();
    assert_eq!(idd.kernel_start, 0);
    assert_eq!(
        fake.read(VA_START + idd.kernel_start, 200).unwrap(),
        isa(0xa0, 200)
    );
    // 128 items per group at SIMD16: 8 threads, 1000 items: 8 groups.
    let Some(Cmd::Gpgpu(walker)) = cmds.iter().find(|c| matches!(c, Cmd::Gpgpu(_))) else {
        panic!("no GPGPU_WALKER");
    };
    assert_eq!(walker.groups, [8, 1, 1]);
    assert_eq!(walker.threads, [8, 1, 1]);
    assert_eq!(idd.threads, 8);

    // The indirect data starts with exactly what the program's payload is.
    let program = Program::parse(&zebin(None)).unwrap();
    let k = program.kernel("nb_convert").unwrap();
    let pw: Vec<program::Word> = words
        .iter()
        .map(|w| match *w {
            Word::Buf { addr, .. } => program::Word::Ptr(addr),
            Word::B32(v) => program::Word::B32(v),
        })
        .collect();
    let dispatch = Dispatch {
        groups: [8, 1, 1],
        group: [128, 1, 1],
        dims: 1,
    };
    let expected = k.payload(&pw, &dispatch).unwrap();
    assert_eq!(expected.len(), 72);
    let got = fake
        .read(VA_START + u64::from(walker.indirect_offset), 72)
        .unwrap();
    assert_eq!(got, expected);
    assert_eq!(&got[24..32], &d.addr(&x).to_le_bytes());
    assert_eq!(&got[40..44], &1000u32.to_le_bytes());

    // Fence writes land in v's timestamp record; the seqno is v.
    let record = d.stamps_va + v % STAMPS * STAMP_BYTES;
    let writes: Vec<(PostSync, u64)> = cmds
        .iter()
        .filter_map(|c| match c {
            Cmd::PipeControl(PipeControl {
                post_sync, address, ..
            }) if *post_sync != PostSync::None => Some((*post_sync, *address)),
            _ => None,
        })
        .collect();
    assert_eq!(
        writes,
        [
            (PostSync::Timestamp, record),
            (PostSync::Timestamp, record + 8),
            (PostSync::Immediate(v), record + 16),
        ]
    );
    assert_eq!(
        d.elapsed(Point {
            timeline: 0,
            value: v
        }),
        Some(Duration::from_nanos(
            TICKS * 1_000_000_000 / super::fake::HZ
        ))
    );
    d.free(x);
    d.free(y);
}

#[test]
fn a_dispatch_batch_is_one_submission_with_barriers() {
    let b = backend();
    let sig = OpSig::Convert {
        from: Format::F32,
        to: Format::F32,
    };
    let k = b
        .load_kernel(&KernelKey {
            name: sig.name(false),
            sig,
            tier: Tier::Emulated,
        })
        .unwrap();
    let (x, y, z) = (
        b.alloc(4096).unwrap(),
        b.alloc(4096).unwrap(),
        b.alloc(4096).unwrap(),
    );
    let first = [Arg::Buf(x), Arg::Buf(y), Arg::U32(1024), Arg::U32(0)];
    let second = [Arg::Buf(y), Arg::Buf(z), Arg::U32(1024), Arg::U32(0)];
    let before = b.driver().transport().submissions(<[Submission]>::len);
    let f = b
        .dispatch_batch(&[(k, &first[..]), (k, &second[..])])
        .unwrap();
    b.wait(f, LONG).unwrap();
    let d = b.driver();
    violations(d);
    assert_eq!(d.transport().submissions(<[Submission]>::len), before + 1);
    let (_, _, cmds) = last(d);
    let walkers: Vec<usize> = (0..cmds.len())
        .filter(|&i| matches!(cmds[i], Cmd::Gpgpu(_)))
        .collect();
    assert_eq!(walkers.len(), 2);
    // Between the two: a stalling data port flush without a write.
    let barrier = cmds[walkers[0]..walkers[1]].iter().any(|c| {
        matches!(c, Cmd::PipeControl(p)
            if p.post_sync == PostSync::None
                && p.dw0 & pc::HDC_PIPELINE_FLUSH != 0
                && p.dw1 & pc::CS_STALL != 0)
    });
    assert!(barrier, "{cmds:?}");
    assert!(b.elapsed(f).is_some());
    for id in [x, y, z] {
        b.free(id);
    }
}

#[test]
fn ring_slots_are_reused_only_after_completion() {
    let fake = Fake::new(XE_LP);
    // Nothing completes unless waited for.
    fake.in_flight.store(usize::MAX, Ordering::Relaxed);
    let (d, mut q) = open(fake);
    let m = d.alloc(4096, MemKind::Device).unwrap();
    let a = d.addr(&m);
    let mut v = 0;
    for i in 0..600u32 {
        let next = d
            .submit(
                &mut q,
                0,
                Work::Launch(&[item(convert_args(a, a, i + 1), i + 1)]),
                &[],
            )
            .unwrap();
        assert_eq!(next, v + 1);
        v = next;
    }
    // Each submission past the first ring's worth waited for its slot.
    let waits = d.transport().waits.load(Ordering::Relaxed);
    assert_eq!(waits, 600 - SLOTS);
    d.wait(
        Point {
            timeline: 0,
            value: v,
        },
        LONG,
    )
    .unwrap();
    violations(&d);
    d.free(m);
}

#[test]
fn launches_too_large_for_a_slot_are_split() {
    let (d, mut q) = open(Fake::new(XE_LP));
    let m = d.alloc(4096, MemKind::Device).unwrap();
    let a = d.addr(&m);
    let items: Vec<Item> = (0..400)
        .map(|_| item(convert_args(a, a, 1000), 1000))
        .collect();
    let v = d.submit(&mut q, 0, Work::Launch(&items), &[]).unwrap();
    violations(&d);
    let walkers = d.transport().submissions(|s| {
        assert!(s.len() > 2, "{} submissions", s.len());
        s.iter()
            .flat_map(|s| &s.cmds)
            .filter(|c| matches!(c, Cmd::Gpgpu(_)))
            .count()
    });
    assert_eq!(walkers, 400);
    // The time spans every part.
    let t = d
        .elapsed(Point {
            timeline: 0,
            value: v,
        })
        .unwrap();
    assert!(t > Duration::from_micros(100), "{t:?}");
    d.free(m);
}

#[test]
fn launches_refuse_while_the_payload_order_is_open() {
    let (d, mut q) = open_with(Fake::new(XE_LP), Options { order: None }).unwrap();
    assert!(d.submit(&mut q, 0, Work::Nop, &[]).is_ok());
    let r = d.submit(
        &mut q,
        0,
        Work::Launch(&[item(convert_args(0, 0, 1), 1)]),
        &[],
    );
    assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
    let r = d.submit(&mut q, 0, Work::Copy(&[]), &[]);
    assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
    let other = Point {
        timeline: 1,
        value: 1,
    };
    assert!(d.submit(&mut q, 0, Work::Nop, &[other]).is_err());
}

#[test]
fn unsupported_platforms_and_programs_refuse_at_open() {
    let unsupported = |r: Result<(IntelDriver<Fake>, IntelQueues)>| match r {
        Err(Error::Unsupported(text)) => text,
        Err(e) => panic!("{e:?}"),
        Ok(_) => panic!("opened"),
    };
    // Xe-HPG: no public PRM names the uncached MOCS index.
    let hpg = Ip {
        major: 12,
        minor: 55,
        revision: 0,
    };
    let text = unsupported(IntelDriver::open(
        Fake::new(hpg),
        Platform::for_ip(hpg).unwrap(),
        &zebin(None),
        ORDER,
    ));
    assert!(text.contains("MOCS"), "{text}");
    // Kernels for Battlemage (GMD ID 20.1.4) on an Xe-LP device.
    let bmg = (20 << 22) | (1 << 14) | 4;
    let text = unsupported(IntelDriver::open(
        Fake::new(XE_LP),
        Platform::for_ip(XE_LP).unwrap(),
        &zebin(Some(bmg)),
        ORDER,
    ));
    assert!(text.contains("20.01"), "{text}");
    // No EU count, no window.
    let text = unsupported(open_with(Fake::with_info(XE_LP, |i| i.eus = 0), ORDER));
    assert!(text.contains("EU"), "{text}");
    let text = unsupported(open_with(
        Fake::with_info(XE_LP, |i| i.va = VA_START + ALIGN..1 << 40),
        ORDER,
    ));
    assert!(text.contains("window"), "{text}");
    // Not a zebin at all.
    assert!(matches!(
        IntelDriver::open(
            Fake::new(XE_LP),
            Platform::for_ip(XE_LP).unwrap(),
            b"\x7fELF",
            ORDER
        ),
        Err(Error::BadBinary(_))
    ));
}
