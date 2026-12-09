//! `Program` on hand-built zebins: the layout of a good kernel, and every
//! rejection.

use super::*;
use crate::intel::program::{
    Dispatch, Implicit, L1CachePolicy, PerThread, Placement, Program, Slot, ThreadScheduling, Word,
};
use crate::intel::transport::Ip;

/// A kernel shaped like `nb_act(src, dst, len, act, p0, p1, fs, fd)` with
/// argument 5 unused (no slot). Written by hand from the ZE Info tables, not
/// taken from ocloc output: the offsets are made up, the attribute names,
/// types and meanings are the spec's.
const GOOD: &str = "\
---
version:         '1.77'
kernels:
  - name:            nb_test
    execution_env:
      barrier_count:   1
      grf_count:       128
      has_4gb_buffers: true
      has_no_stateless_write: false
      inline_data_payload_size: 32
      offset_to_skip_per_thread_data_load: 192
      simd_size:       16
      work_group_walk_order_dimensions: [ 0, 1, 2 ]   # xyz
    payload_arguments:
      - arg_type:        global_id_offset
        offset:          0
        size:            12
      - arg_type:        local_size
        offset:          12
        size:            12
      - arg_type:        arg_bypointer
        offset:          32
        size:            8
        arg_index:       0
        addrmode:        stateless
        addrspace:       global
        access_type:     readonly
      - arg_type:        arg_bypointer
        offset:          40
        size:            8
        arg_index:       1
        addrmode:        stateless
        addrspace:       global
        access_type:     readwrite
      - arg_type:        arg_byvalue
        offset:          48
        size:            4
        arg_index:       2
      - arg_type:        arg_byvalue
        offset:          52
        size:            4
        arg_index:       3
      - arg_type:        arg_byvalue
        offset:          56
        size:            4
        arg_index:       4
        source_offset:   -1
      - arg_type:        arg_byvalue
        offset:          60
        size:            4
        arg_index:       6
      - arg_type:        arg_byvalue
        offset:          64
        size:            4
        arg_index:       7
      - arg_type:        enqueued_local_size
        offset:          68
        size:            4
      - arg_type:        group_count
        offset:          72
        size:            12
      - arg_type:        global_size
        offset:          84
        size:            8
      - arg_type:        work_dimensions
        offset:          92
        size:            4
    per_thread_payload_arguments:
      - arg_type:        local_id
        offset:          0
        size:            96
    per_thread_memory_buffers: []
kernels_misc_info:
  - name:            nb_test
    args_info:
      - index:           0
        name:            src
        address_qualifier: __global
        access_qualifier: NONE
        type_name:       'uchar*;8'
        type_qualifiers: const
...
";

fn good() -> Program {
    Program::parse(&zebin(&["nb_test"], GOOD)).unwrap()
}

#[test]
fn good_kernel_has_the_documented_layout() {
    let p = good();
    assert_eq!(p.version(), (1, 77));
    assert_eq!(p.l1_cache_policy(), None);
    assert!(p.has_kernel("nb_test") && !p.has_kernel("nb_convert"));
    assert_eq!(p.kernels().len(), 1);
    let k = p.kernel("nb_test").unwrap();
    assert_eq!(k.name(), "nb_test");
    assert_eq!(k.isa(), isa(0));
    assert_eq!((k.simd(), k.grf_count()), (16, 128));
    let env = k.env();
    assert_eq!(env.barrier_count, 1);
    assert_eq!(env.inline_data_size, 32);
    assert_eq!(env.offset_to_skip_per_thread_data_load, 192);
    assert_eq!(env.walk_order, [0, 1, 2]);
    assert!(env.has_4gb_buffers && !env.has_dpas && !env.generate_local_id);
    assert_eq!(env.required_work_group_size, None);
    let at = |offset, size, slot| Placement { offset, size, slot };
    let value = |index| Slot::Value {
        index,
        source_offset: 0,
    };
    assert_eq!(
        k.placements(),
        [
            at(0, 12, Slot::Implicit(Implicit::GlobalIdOffset)),
            at(12, 12, Slot::Implicit(Implicit::LocalSize)),
            at(32, 8, Slot::Pointer { index: 0 }),
            at(40, 8, Slot::Pointer { index: 1 }),
            at(48, 4, value(2)),
            at(52, 4, value(3)),
            at(56, 4, value(4)),
            at(60, 4, value(6)),
            at(64, 4, value(7)),
            at(68, 4, Slot::Implicit(Implicit::EnqueuedLocalSize)),
            at(72, 12, Slot::Implicit(Implicit::GroupCount)),
            at(84, 8, Slot::Implicit(Implicit::GlobalSize)),
            at(92, 4, Slot::Implicit(Implicit::WorkDimensions)),
        ]
    );
    assert_eq!(k.payload_size(), 96);
    assert_eq!(
        k.per_thread(),
        PerThread::LocalIds {
            offset: 0,
            size: 96
        }
    );
    assert_eq!(k.per_thread_size(), 96);
}

#[test]
fn local_id_layout_follows_the_grf_size() {
    let p = good();
    let k = p.kernel("nb_test").unwrap();
    // SIMD16: 32 bytes of ids per dimension. 32-byte GRFs: x, y, z back to back.
    let l = k.local_ids(32).unwrap().unwrap();
    assert_eq!((l.offset, l.dims, l.stride, l.row), (0, 3, 32, 32));
    // 64-byte GRFs: each dimension GRF aligned, the last one unpadded.
    let l = k.local_ids(64).unwrap().unwrap();
    assert_eq!((l.dims, l.stride, l.row), (2, 64, 32));
    assert!(is_bad(k.local_ids(0)));
    // A size that fits no reading.
    let odd = GOOD.replace("size:            96", "size:            160");
    let p = Program::parse(&zebin(&["nb_test"], &odd)).unwrap();
    let k = p.kernel("nb_test").unwrap();
    assert!(is_bad(k.local_ids(32)));
    assert_eq!(k.local_ids(64).unwrap().unwrap().dims, 3);
}

#[test]
fn payload_fills_explicit_and_implicit_slots() {
    let p = good();
    let k = p.kernel("nb_test").unwrap();
    let args = [
        Word::Ptr(0x1122_3344_5566_7788),
        Word::Ptr(0x0000_0001_0000_0000),
        Word::B32(1000),
        Word::B32(3),
        Word::B32(0x3f80_0000),
        Word::B32(99), // unused: no slot
        Word::B32(7),
        Word::B32(8),
    ];
    let d = Dispatch {
        groups: [5, 1, 1],
        group: [64, 1, 1],
        dims: 1,
    };
    let b = k.payload(&args, &d).unwrap();
    assert_eq!(b.len(), 96);
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    assert_eq!([u32_at(0), u32_at(4), u32_at(8)], [0, 0, 0]);
    assert_eq!([u32_at(12), u32_at(16), u32_at(20)], [64, 1, 1]);
    assert_eq!(u64_at(32), 0x1122_3344_5566_7788);
    assert_eq!(u64_at(40), 0x1_0000_0000);
    assert_eq!(
        [u32_at(48), u32_at(52), u32_at(56), u32_at(60), u32_at(64)],
        [1000, 3, 0x3f80_0000, 7, 8]
    );
    assert_eq!(u32_at(68), 64);
    assert_eq!([u32_at(72), u32_at(76), u32_at(80)], [5, 1, 1]);
    // global_size has size 8: only .x and .y.
    assert_eq!([u32_at(84), u32_at(88)], [320, 1]);
    assert_eq!(u32_at(92), 1);
    // Bytes no slot covers stay zero.
    assert_eq!(b[24..32], [0; 8]);

    let invalid = |r| matches!(r, Err(Error::InvalidArgument(_)));
    assert!(invalid(k.payload(&args[..7], &d)), "argument 7 missing");
    let mut swapped = args;
    swapped.swap(0, 2);
    assert!(invalid(k.payload(&swapped, &d)), "kinds swapped");
    for bad in [
        Dispatch { dims: 0, ..d },
        Dispatch { dims: 4, ..d },
        Dispatch {
            groups: [0, 1, 1],
            ..d
        },
        Dispatch {
            group: [64, 2, 1],
            ..d
        },
        Dispatch {
            groups: [u32::MAX, 1, 1],
            ..d
        },
    ] {
        assert!(invalid(k.payload(&args, &bad)), "{bad:?}");
    }
}

#[test]
fn required_group_size_and_aggregates() {
    let text = GOOD
        .replace(
            "      simd_size:       16\n",
            "      simd_size:       16\n      required_work_group_size: [64, 1, 1]\n",
        )
        .replace(
            "arg_index:       4\n        source_offset:   -1",
            "arg_index:       4\n        source_offset:   2",
        )
        .replace(
            "offset:          56\n        size:            4",
            "offset:          56\n        size:            2",
        );
    let p = Program::parse(&zebin(&["nb_test"], &text)).unwrap();
    let k = p.kernel("nb_test").unwrap();
    assert_eq!(k.env().required_work_group_size, Some([64, 1, 1]));
    let mut args = [Word::B32(0); 8];
    args[0] = Word::Ptr(0);
    args[1] = Word::Ptr(0);
    args[4] = Word::B32(0xaabb_ccdd);
    let d = Dispatch {
        groups: [1, 1, 1],
        group: [64, 1, 1],
        dims: 1,
    };
    let b = k.payload(&args, &d).unwrap();
    assert_eq!(b[56..60], [0xbb, 0xaa, 0, 0]);
    let d = Dispatch {
        group: [32, 1, 1],
        ..d
    };
    assert!(matches!(
        k.payload(&args, &d),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn notes_give_the_target() {
    let p = good();
    let t = p.target();
    assert_eq!(t.zebin_version.as_deref(), Some("1.77"));
    assert_eq!((t.product_family, t.gfxcore_family), (None, None));
    assert_eq!(
        t.ip(),
        Some(Ip {
            major: 20,
            minor: 1,
            revision: 4
        })
    );
}

#[test]
fn packed_local_ids_at_simd1() {
    let text = GOOD.replace("simd_size:       16", "simd_size:       1").replace(
        "arg_type:        local_id\n        offset:          0\n        size:            96",
        "arg_type:        packed_local_ids\n        offset:          0\n        size:            6",
    );
    let p = Program::parse(&zebin(&["nb_test"], &text)).unwrap();
    let k = p.kernel("nb_test").unwrap();
    assert_eq!(
        k.per_thread(),
        PerThread::PackedLocalIds { offset: 0, size: 6 }
    );
    assert_eq!(k.local_ids(32).unwrap(), None);
}

#[test]
fn rejects_elf_level_problems() {
    let good = || sections(&["nb_test"], GOOD);
    assert!(Program::parse(&elf(ZEBIN, &good())).is_ok());
    for head in [
        Head {
            machine: 62,
            ..ZEBIN
        },
        Head {
            class64: false,
            ..ZEBIN
        },
        Head {
            abi_version: 2,
            ..ZEBIN
        },
    ] {
        assert!(is_bad(Program::parse(&elf(head, &good()))));
    }
    let extra = [
        sec(".data.const", SHT_PROGBITS, [1, 2, 3, 4]),
        sec(".data.global", SHT_PROGBITS, [0; 8]),
        sec(".bss.global", 8, []),
        sec(".rel.nb_test", SHT_REL, [0; 16]),
        sec(".rela.nb_test", 4, [0; 24]),
        sec(".text.helper", SHT_PROGBITS, isa(9)),
        sec(".text.empty", SHT_PROGBITS, []),
        sec(".text.nb_test", SHT_PROGBITS, isa(9)),
        sec(".ze_info", SHT_ZEINFO, GOOD),
        sec(".note.other", SHT_NOTE, []),
        sec(".unknown", SHT_PROGBITS, [0]),
        sec(".ze_info", SHT_PROGBITS, GOOD),
    ];
    for e in extra {
        let name = e.name.clone();
        let mut s = good();
        s.push(e);
        assert!(is_bad(Program::parse(&elf(ZEBIN, &s))), "{name}");
    }
    // External functions in `.text`.
    let mut s = good();
    s[0].data = isa(3);
    assert!(is_bad(Program::parse(&elf(ZEBIN, &s))));
    // No `.ze_info`.
    let s: Vec<Sec> = good()
        .into_iter()
        .filter(|s| s.name != ".ze_info")
        .collect();
    assert!(is_bad(Program::parse(&elf(ZEBIN, &s))));
    // A kernel in `.ze_info` without text.
    assert!(is_bad(Program::parse(&zebin(&[], GOOD))));
    // A note of the wrong size.
    let mut s = good();
    s.last_mut().unwrap().data = note("INTELGT", 6, &[1, 2]);
    assert!(is_bad(Program::parse(&elf(ZEBIN, &s))));
    assert!(is_bad(Program::parse(b"\x7fELF")));
}

/// Each edit of `GOOD` must fail with `BadBinary`.
#[test]
fn rejects_what_the_driver_cannot_run() {
    let env = "      simd_size:       16\n";
    let ptr0 = "        addrmode:        stateless\n        addrspace:       global\n        access_type:     readonly\n";
    let first_arg = "      - arg_type:        global_id_offset\n        offset:          0\n        size:            12\n";
    let arg = |kind: &str, extra: &str| {
        format!(
            "      - arg_type:        {kind}\n        offset:          100\n        size:            8\n{extra}"
        )
    };
    let cases: Vec<(&str, String)> = vec![
        ("version 2", GOOD.replace("'1.77'", "'2.0'")),
        ("bad version", GOOD.replace("'1.77'", "'one'")),
        ("private", GOOD.replace(env, &format!("{env}      private_size: 64\n"))),
        ("spill", GOOD.replace(env, &format!("{env}      spill_size: 128\n"))),
        ("slm", GOOD.replace(env, &format!("{env}      slm_size: 1024\n"))),
        ("printf", GOOD.replace(env, &format!("{env}      has_printf_calls: true\n"))),
        ("stack calls", GOOD.replace(env, &format!("{env}      has_stack_calls: true\n"))),
        ("iab", GOOD.replace(env, &format!("{env}      require_iab: true\n"))),
        ("assert", GOOD.replace(env, &format!("{env}      require_assert_buffer: true\n"))),
        ("quantum", GOOD.replace(env, &format!("{env}      quantum_size: 4\n"))),
        ("rounding", GOOD.replace(env, &format!("{env}      rounding_mode: rz\n"))),
        ("unknown env key", GOOD.replace(env, &format!("{env}      has_magic: true\n"))),
        ("env bool as int", GOOD.replace("has_4gb_buffers: true", "has_4gb_buffers: 1")),
        ("simd 7", GOOD.replace("simd_size:       16", "simd_size:       7")),
        ("no simd", GOOD.replace(env, "")),
        ("no grf", GOOD.replace("      grf_count:       128\n", "")),
        ("walk order", GOOD.replace("[ 0, 1, 2 ]", "[ 1, 2, 0 ]")),
        ("stateful", GOOD.replacen("addrmode:        stateless", "addrmode:        stateful", 1)),
        ("bindless", GOOD.replacen("addrmode:        stateless", "addrmode:        bindless", 1)),
        ("slm pointer", GOOD.replacen(ptr0, "        addrmode:        slm\n        addrspace:       local\n", 1)),
        ("image", GOOD.replacen("addrspace:       global", "addrspace:       image", 1)),
        ("32-bit pointer", GOOD.replacen("offset:          32\n        size:            8", "offset:          32\n        size:            4", 1)),
        ("pointer without index", GOOD.replacen("        arg_index:       0\n", "", 1)),
        ("pipe", GOOD.replacen(ptr0, &format!("{ptr0}        is_pipe:         true\n"), 1)),
        ("printf buffer", GOOD.replace(first_arg, &format!("{first_arg}{}", arg("printf_buffer", "")))),
        ("implicit arg buffer", GOOD.replace(first_arg, &format!("{first_arg}{}", arg("implicit_arg_buffer", "")))),
        ("private base", GOOD.replace(first_arg, &format!("{first_arg}{}", arg("private_base_stateless", "")))),
        ("buffer offset", GOOD.replace(first_arg, &format!("{first_arg}{}", arg("buffer_offset", "")))),
        ("const base", GOOD.replace(first_arg, &format!("{first_arg}{}", arg("const_base", "")))),
        ("unknown payload type", GOOD.replace(first_arg, &format!("{first_arg}{}", arg("magic_value", "")))),
        ("stray attribute", GOOD.replacen("        size:            12\n", "        size:            12\n        arg_index:       0\n", 1)),
        ("implicit size 6", GOOD.replacen("offset:          12\n        size:            12", "offset:          12\n        size:            6", 1)),
        ("overlap", GOOD.replace("offset:          12\n", "offset:          8\n")),
        ("huge offset", GOOD.replace("offset:          92\n", "offset:          2147483000\n")),
        ("scratch buffer", GOOD.replace("    per_thread_memory_buffers: []\n", "    per_thread_memory_buffers:\n      - type: scratch\n        usage: spill_fill_space\n        size: 64\n")),
        ("binding table", GOOD.replace("    per_thread_memory_buffers: []\n", "    binding_table_indices:\n      - bti_value: 0\n        arg_index: 0\n")),
        ("inline sampler", GOOD.replace("    per_thread_memory_buffers: []\n", "    inline_samplers:\n      - sampler_index: 0\n        addrmode: none\n        filtermode: nearest\n")),
        ("invalid kernel", GOOD.replace("    per_thread_memory_buffers: []\n", "    user_attributes:\n      invalid_kernel: 'uses doubles'\n")),
        ("unknown kernel key", GOOD.replace("    per_thread_memory_buffers: []\n", "    magic: 1\n")),
        ("functions", format!("{}functions:\n  - name: helper\n    execution_env:\n      grf_count: 128\n      simd_size: 16\n", GOOD.replace("...\n", ""))),
        ("unknown top key", GOOD.replace("kernels_misc_info:", "kernels_magic:")),
        ("local id size", GOOD.replace("size:            96", "size:            90")),
        ("two per-thread args", GOOD.replace("    per_thread_memory_buffers: []\n", "      - arg_type: local_id\n        offset: 96\n        size: 32\n")),
        ("per-thread unknown", GOOD.replace("arg_type:        local_id", "arg_type:        local_size")),
        ("packed at simd16", GOOD.replace("arg_type:        local_id", "arg_type:        packed_local_ids")),
        ("kernel twice", GOOD.replace("kernels_misc_info:\n", &format!("{}kernels_misc_info:\n", GOOD.split("kernels:\n").nth(1).unwrap().split("kernels_misc_info:").next().unwrap()))),
        ("no kernels", "version: '1.77'\n".into()),
        ("l1 policy", GOOD.replace("kernels_misc_info:", "l1_cache_policy: magic\nkernels_misc_info:")),
    ];
    for (what, text) in cases {
        assert_ne!(text, GOOD, "{what}: the edit did not apply");
        let r = Program::parse(&zebin(&["nb_test"], &text));
        assert!(is_bad(r), "{what}");
    }
}

#[test]
fn accepts_documented_optional_attributes() {
    let env = "      simd_size:       16\n";
    let text = GOOD
        .replace(
            env,
            &format!(
                "{env}      thread_scheduling_mode: round_robin\n      rounding_mode: re\n      eu_thread_count: 8\n      slm_alloc_mode: 0\n      has_dpas: True\n"
            ),
        )
        .replace("kernels_misc_info:", "l1_cache_policy: wb\nigca_target: 'x'\nkernels_misc_info:");
    let p = Program::parse(&zebin(&["nb_test"], &text)).unwrap();
    let k = p.kernel("nb_test").unwrap();
    assert_eq!(
        k.env().thread_scheduling,
        Some(ThreadScheduling::RoundRobin)
    );
    assert_eq!(k.env().eu_thread_count, 8);
    assert!(k.env().has_dpas);
    assert_eq!(p.l1_cache_policy(), Some(L1CachePolicy::WriteBack));
}

/// Every checked-in Intel binary is a zebin with all shared kernels.
#[test]
fn checked_in_binaries_have_every_symbol() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/bin/intel");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!(
            "note: {} is absent (ocloc not run yet); skipping",
            dir.display()
        );
        return;
    };
    let mut seen = 0;
    for e in entries {
        let path = e.unwrap().path();
        if path.extension().is_none_or(|x| x != "bin") {
            continue;
        }
        let p = Program::parse(&std::fs::read(&path).unwrap())
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for s in crate::runtime::abi::SYMBOLS {
            let k = p
                .kernel(s)
                .unwrap_or_else(|| panic!("{}: no {s}", path.display()));
            assert!(!k.isa().is_empty(), "{}: {s}", path.display());
        }
        seen += 1;
    }
    assert!(seen > 0, "{}: no .bin files", dir.display());
}
