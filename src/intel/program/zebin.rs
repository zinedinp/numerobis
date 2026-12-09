//! The ELF level of a zebin: which sections it has, the kernel ISA, the
//! `.ze_info` text and the target notes.
//!
//! Facts from `IGC/ZEBinWriter/zebin/spec/elf.md` in the
//! intel-graphics-compiler repository ("ELF Layout", "ELF Header Values",
//! "ZE Info Sections", "ELF note type for INTELGT") and the System V gABI
//! (ELF header, section header and note layout, which `loader::elf` reads).
//!
//! The loader copies each `.text.<kernel>` to the instruction heap as is,
//! so anything that would need linking or patching is rejected: relocation
//! sections, constant and global data (`.data.const`, `.bss.const`,
//! `.data.global`, `.bss.global`), external functions in `.text`, and any
//! section the spec does not list.

use crate::loader::elf::{self, Elf, machine};
use crate::runtime::error::{Error, Result};

fn bad(what: impl Into<String>) -> Error {
    Error::BadBinary(what.into())
}

/// `SHT_ZEBIN` section types (elf.md, "ZE Info Sections").
mod sht {
    pub(super) const SPIRV: u32 = 0xff00_0009;
    pub(super) const ZEINFO: u32 = 0xff00_0011;
    pub(super) const GTPIN_INFO: u32 = 0xff00_0012;
    pub(super) const VISAASM: u32 = 0xff00_0013;
    pub(super) const MISC: u32 = 0xff00_0014;
    pub(super) const PISA: u32 = 0xff00_0015;
}

/// Note types of the `INTELGT` owner (elf.md, "ELF note type for INTELGT").
mod nt {
    pub(super) const PRODUCT_FAMILY: u32 = 1;
    pub(super) const GFXCORE_FAMILY: u32 = 2;
    pub(super) const ZEBIN_VERSION: u32 = 4;
    pub(super) const PRODUCT_CONFIG: u32 = 6;
}

/// The note owner name (elf.md: "the owner name (INTELGT)").
const NOTE_OWNER: &str = "INTELGT";

/// `EI_ABIVERSION` of a zebin (elf.md, "ELF Header Values").
const ABI_VERSION: u8 = 1;

/// What the `.note.intelgt.compat` notes say the binary was built for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Target {
    /// `NT_INTELGT_PRODUCT_FAMILY`.
    pub(crate) product_family: Option<u32>,
    /// `NT_INTELGT_GFXCORE_FAMILY`.
    pub(crate) gfxcore_family: Option<u32>,
    /// `NT_INTELGT_PRODUCT_CONFIG`: a `GFX_GMD_ID` value, used instead of
    /// the two families.
    pub(crate) product_config: Option<u32>,
    /// `NT_INTELGT_ZEBIN_VERSION`, `"<major>.<minor>"`.
    pub(crate) zebin_version: Option<String>,
}

impl Target {
    /// The graphics IP of `product_config`. `GFX_GMD_ID` (elf.md):
    /// `RevisionID` bits 0..6, reserved 6..14, `GMDRelease` 14..22,
    /// `GMDArch` 22..32.
    pub(crate) fn ip(&self) -> Option<crate::intel::transport::Ip> {
        let v = self.product_config?;
        // Masked to 10, 8 and 6 bits, so the casts are lossless.
        #[allow(clippy::cast_possible_truncation, reason = "masked")]
        Some(crate::intel::transport::Ip {
            major: (v >> 22) as u16,
            minor: ((v >> 14) & 0xff) as u16,
            revision: (v & 0x3f) as u16,
        })
    }
}

/// The sections a zebin is made of, borrowed from the file.
#[derive(Debug)]
pub(crate) struct Zebin<'a> {
    /// `(kernel name, ISA)` from each `.text.<name>`.
    pub(crate) texts: Vec<(&'a str, &'a [u8])>,
    /// The `.ze_info` text.
    pub(crate) ze_info: &'a str,
    pub(crate) target: Target,
}

/// Reads the ELF level of a zebin.
///
/// # Errors
///
/// [`Error::BadBinary`] for anything but a 64-bit Intel GT ELF with
/// `EI_ABIVERSION` 1, one `.ze_info`, and no section that needs linking or
/// is not in the spec's layout.
pub(crate) fn read(image: &[u8]) -> Result<Zebin<'_>> {
    let file = Elf::parse(image)?;
    if file.machine != machine::INTEL_GT {
        return Err(bad(format!("not a zebin (e_machine {})", file.machine)));
    }
    // Kernel pointer arguments are 64-bit (stateless A64), and elf.md
    // uses ELFCLASS32 for 32-bit objects.
    if file.is32 {
        return Err(bad("32-bit zebin"));
    }
    // open: elf.md says EI_ABIVERSION is 2 "for Xe3P+ platform and without
    // compatibility mode" but not what changes with it; rejected until it is.
    if file.abi_version != ABI_VERSION {
        return Err(bad(format!(
            "zebin EI_ABIVERSION {} (only {ABI_VERSION} is understood)",
            file.abi_version
        )));
    }
    let mut texts: Vec<(&str, &[u8])> = Vec::new();
    let mut ze_info = None;
    let mut target = Target::default();
    for (i, s) in file.sections.iter().enumerate() {
        let n = s.name;
        let ok = match s.kind {
            0 => i == 0,
            elf::SHT_PROGBITS if n == ".text" => {
                if !s.data.is_empty() {
                    return Err(bad(".text holds external functions (needs linking)"));
                }
                true
            }
            elf::SHT_PROGBITS if n.starts_with(".text.") => {
                let name = &n[".text.".len()..];
                if s.data.is_empty() || texts.iter().any(|(k, _)| *k == name) {
                    return Err(bad(format!("{n}: empty or repeated")));
                }
                texts.push((name, s.data));
                true
            }
            // Debug info is not loaded; it never needs linking without
            // `.rel.*`, which is rejected below.
            elf::SHT_PROGBITS => n.starts_with(".debug_"),
            elf::SHT_SYMTAB => n == ".symtab",
            elf::SHT_STRTAB => n == ".strtab" || n == ".shstrtab",
            elf::SHT_NOTE if n == ".note.intelgt.compat" => {
                notes(&file, &mut target)?;
                true
            }
            sht::ZEINFO if n == ".ze_info" => {
                if ze_info.is_some() {
                    return Err(bad("more than one .ze_info"));
                }
                ze_info =
                    Some(core::str::from_utf8(s.data).map_err(|_| bad(".ze_info is not UTF-8"))?);
                true
            }
            sht::SPIRV => n == ".spv",
            sht::PISA => n == ".pisa",
            sht::GTPIN_INFO => n.starts_with(".gtpin_info."),
            sht::VISAASM => n.starts_with(".visaasm."),
            sht::MISC => n.starts_with(".misc."),
            // .rel.<kernel> / .rela.*: the ISA would need patching.
            elf::SHT_REL | elf::SHT_RELA => {
                return Err(bad(format!("{n}: relocations need linking")));
            }
            _ => false,
        };
        if !ok {
            let why = if [".data.const", ".bss.const", ".data.global", ".bss.global"].contains(&n) {
                "constant or global data needs linking"
            } else {
                "not a zebin section the loader understands"
            };
            return Err(bad(format!("section `{n}` (type {:#x}): {why}", s.kind)));
        }
    }
    let ze_info = ze_info.ok_or_else(|| bad("no .ze_info"))?;
    Ok(Zebin {
        texts,
        ze_info,
        target,
    })
}

/// The `INTELGT` notes; other owners and note types are skipped (the
/// spec says a consumer interprets an entry by owner and type).
fn notes(file: &Elf<'_>, t: &mut Target) -> Result<()> {
    for (owner, ty, desc) in file.notes()? {
        if owner != NOTE_OWNER {
            continue;
        }
        let word = || -> Result<u32> {
            let b: [u8; 4] = desc
                .try_into()
                .map_err(|_| bad(format!("INTELGT note {ty}: expected 4 bytes")))?;
            Ok(u32::from_le_bytes(b))
        };
        match ty {
            nt::PRODUCT_FAMILY => t.product_family = Some(word()?),
            nt::GFXCORE_FAMILY => t.gfxcore_family = Some(word()?),
            nt::PRODUCT_CONFIG => t.product_config = Some(word()?),
            nt::ZEBIN_VERSION => {
                let s = desc.split(|&b| b == 0).next().unwrap_or_default();
                let s = core::str::from_utf8(s).map_err(|_| bad("zebin version note"))?;
                t.zebin_version = Some(s.to_string());
            }
            _ => {}
        }
    }
    Ok(())
}
