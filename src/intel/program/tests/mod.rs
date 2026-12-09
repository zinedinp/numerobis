//! Tests of the zebin loader on hand-built zebins (`ocloc` is not needed):
//! a small ELF64 writer here, `.ze_info` texts written from the ZE Info
//! spec's tables.

mod program;
mod yaml;

use crate::loader::elf::{SHT_NOTE, SHT_PROGBITS, SHT_REL, SHT_STRTAB};
use crate::runtime::error::Error;

/// `EM_INTELGT` (elf.md).
pub(crate) const EM_INTELGT: u16 = 205;
/// `SHT_ZEBIN_ZEINFO` (elf.md).
pub(crate) const SHT_ZEINFO: u32 = 0xff00_0011;

/// One section of a test ELF.
pub(crate) struct Sec {
    name: String,
    kind: u32,
    data: Vec<u8>,
}

pub(crate) fn sec(name: &str, kind: u32, data: impl Into<Vec<u8>>) -> Sec {
    Sec {
        name: name.into(),
        kind,
        data: data.into(),
    }
}

/// The ELF header fields a test varies.
#[derive(Clone, Copy)]
pub(crate) struct Head {
    machine: u16,
    class64: bool,
    abi_version: u8,
}

pub(crate) const ZEBIN: Head = Head {
    machine: EM_INTELGT,
    class64: true,
    abi_version: 1,
};

/// A little-endian ELF64 (or, with `!class64`, an ELF32 header the reader
/// rejects before the sections matter) with `secs` after the null section
/// and a `.shstrtab` last (System V gABI, chapter 4).
pub(crate) fn elf(head: Head, secs: &[Sec]) -> Vec<u8> {
    let mut names = vec![0u8];
    let mut name_at = Vec::new();
    for s in secs.iter().map(|s| s.name.as_str()).chain([".shstrtab"]) {
        name_at.push(u32::try_from(names.len()).unwrap());
        names.extend_from_slice(s.as_bytes());
        names.push(0);
    }
    let mut out = vec![0u8; 64];
    let mut headers = vec![[0u8; 64]];
    let all = secs
        .iter()
        .map(|s| (s.kind, s.data.as_slice()))
        .chain([(SHT_STRTAB, names.as_slice())]);
    for (i, (kind, data)) in all.enumerate() {
        out.resize(out.len().next_multiple_of(8), 0);
        let mut h = [0u8; 64];
        h[0..4].copy_from_slice(&name_at[i].to_le_bytes());
        h[4..8].copy_from_slice(&kind.to_le_bytes());
        h[24..32].copy_from_slice(&(out.len() as u64).to_le_bytes());
        h[32..40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        h[48..56].copy_from_slice(&8u64.to_le_bytes());
        headers.push(h);
        out.extend_from_slice(data);
    }
    out.resize(out.len().next_multiple_of(8), 0);
    let shoff = out.len() as u64;
    for h in &headers {
        out.extend_from_slice(h);
    }
    out[..4].copy_from_slice(b"\x7fELF");
    out[4] = if head.class64 { 2 } else { 1 };
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[8] = head.abi_version;
    out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    out[18..20].copy_from_slice(&head.machine.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    let shnum = u16::try_from(headers.len()).unwrap();
    out[60..62].copy_from_slice(&shnum.to_le_bytes());
    out[62..64].copy_from_slice(&(shnum - 1).to_le_bytes());
    out
}

/// One ELF note (gABI: namesz, descsz, type, name and desc padded to 4).
pub(crate) fn note(owner: &str, ty: u32, desc: &[u8]) -> Vec<u8> {
    let mut n = Vec::new();
    let name_len = u32::try_from(owner.len() + 1).unwrap();
    n.extend_from_slice(&name_len.to_le_bytes());
    n.extend_from_slice(&u32::try_from(desc.len()).unwrap().to_le_bytes());
    n.extend_from_slice(&ty.to_le_bytes());
    n.extend_from_slice(owner.as_bytes());
    n.push(0);
    n.resize(n.len().next_multiple_of(4), 0);
    n.extend_from_slice(desc);
    n.resize(n.len().next_multiple_of(4), 0);
    n
}

/// Fake ISA: the loader never looks inside.
fn isa(seed: u8) -> Vec<u8> {
    (0..64).map(|i| seed.wrapping_add(i)).collect()
}

/// The sections of a zebin with one `.text.<k>` per kernel name and
/// `ze_info`, plus the compat notes (product config of a Battlemage-like
/// GMD ID 20.1.4, zebin version 1.77).
fn sections(kernels: &[&str], ze_info: &str) -> Vec<Sec> {
    let gmd: u32 = (20 << 22) | (1 << 14) | 4;
    let mut notes = note("INTELGT", 6, &gmd.to_le_bytes());
    notes.extend(note("INTELGT", 4, b"1.77\0"));
    notes.extend(note("OTHER", 6, &[1, 2, 3, 4]));
    let mut s = vec![sec(".text", SHT_PROGBITS, [])];
    for (i, k) in kernels.iter().enumerate() {
        s.push(sec(
            &format!(".text.{k}"),
            SHT_PROGBITS,
            isa(u8::try_from(i).unwrap()),
        ));
    }
    s.push(sec(".ze_info", SHT_ZEINFO, ze_info));
    s.push(sec(".note.intelgt.compat", SHT_NOTE, notes));
    s
}

fn zebin(kernels: &[&str], ze_info: &str) -> Vec<u8> {
    elf(ZEBIN, &sections(kernels, ze_info))
}

fn is_bad<T>(r: crate::runtime::error::Result<T>) -> bool {
    r.is_err_and(|e| matches!(e, Error::BadBinary(_)))
}
