//! NVIDIA architectures.

use super::generated;

/// NVIDIA architectures, oldest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NvidiaArch {
    /// GeForce 8000 to 300 (`G80` to `GT21x`, and the `MCP7x`/`MCP89` chipsets).
    Tesla,
    /// GeForce 400 and 500 (`GF1xx`).
    Fermi,
    /// GeForce 600 and 700 (`GK1xx`, `GK2xx`).
    Kepler,
    Maxwell,
    Pascal,
    Volta,
    Turing,
    Ampere,
    Ada,
    Hopper,
    Blackwell,
}

impl NvidiaArch {
    /// Tesla to Kepler from pci.ids (their ids interleave), the rest by range
    /// (their chips number upward).
    pub(super) const fn from_device(device: u32) -> Option<Self> {
        if let Some(arch) = generated::nvidia(device) {
            return Some(arch);
        }
        Some(match device {
            0x1340..=0x13FF | 0x1400..=0x14FF | 0x1600..=0x17FF => Self::Maxwell,
            0x1500..=0x15FF | 0x1B00..=0x1D7F => Self::Pascal,
            0x1D80..=0x1DFF => Self::Volta,
            0x1E00..=0x1FFF | 0x2180..=0x21FF => Self::Turing,
            0x2080..=0x20FF | 0x2200..=0x22FF | 0x2400..=0x25FF => Self::Ampere,
            0x2300..=0x23FF => Self::Hopper,
            0x2600..=0x28FF => Self::Ada,
            0x2900..=0x29FF | 0x2B00..=0x2FFF => Self::Blackwell,
            _ => return None,
        })
    }

    /// From a name that carries the chip: nouveau's chipset in hex
    /// (`"NV124"`, `"NVE7"`, its GL renderer) or the chip's codename
    /// (`"NVIDIA GeForce GTX 970 (NVK GM204)"`).
    pub(super) fn from_name(name: &str) -> Option<Self> {
        name.split(|c: char| !c.is_ascii_alphanumeric())
            .find_map(|word| Self::from_chipset(word).or_else(|| Self::from_codename(word)))
    }

    /// nouveau's `NVxx` chipset numbers.
    fn from_chipset(word: &str) -> Option<Self> {
        let hex = word.strip_prefix("NV")?;
        let chipset = u32::from_str_radix(hex, 16).ok()?;
        Some(match chipset {
            0x50 | 0x84..=0xAF => Self::Tesla,
            0xC0..=0xDF => Self::Fermi,
            0xE0..=0x10F => Self::Kepler,
            0x110..=0x12F => Self::Maxwell,
            0x130..=0x13F => Self::Pascal,
            0x140..=0x15F => Self::Volta,
            0x160..=0x16F => Self::Turing,
            0x170..=0x17F => Self::Ampere,
            0x180..=0x18F => Self::Hopper,
            0x190..=0x19F => Self::Ada,
            0x1A0..=0x1BF => Self::Blackwell,
            _ => return None,
        })
    }

    /// Chip codenames: `G92`, `GT215`, `GF108`, `GK104`, `GM204` ... `GB202`.
    fn from_codename(word: &str) -> Option<Self> {
        const PREFIXES: [(&str, NvidiaArch); 12] = [
            ("GT", NvidiaArch::Tesla),
            ("GF", NvidiaArch::Fermi),
            ("GK", NvidiaArch::Kepler),
            ("GM", NvidiaArch::Maxwell),
            ("GP", NvidiaArch::Pascal),
            ("GV", NvidiaArch::Volta),
            ("TU", NvidiaArch::Turing),
            ("GA", NvidiaArch::Ampere),
            ("GH", NvidiaArch::Hopper),
            ("AD", NvidiaArch::Ada),
            ("GB", NvidiaArch::Blackwell),
            ("G", NvidiaArch::Tesla),
        ];
        PREFIXES.iter().find_map(|&(prefix, arch)| {
            let number = word.strip_prefix(prefix)?;
            let chip =
                (2..=3).contains(&number.len()) && number.bytes().all(|b| b.is_ascii_digit());
            chip.then_some(arch)
        })
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Tesla => "Tesla",
            Self::Fermi => "Fermi",
            Self::Kepler => "Kepler",
            Self::Maxwell => "Maxwell",
            Self::Pascal => "Pascal",
            Self::Volta => "Volta",
            Self::Turing => "Turing",
            Self::Ampere => "Ampere",
            Self::Ada => "Ada",
            Self::Hopper => "Hopper",
            Self::Blackwell => "Blackwell",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_are_named_by_their_ids() {
        let arch = NvidiaArch::from_device;
        assert_eq!(arch(0x0193), Some(NvidiaArch::Tesla)); // 8800 GTS
        assert_eq!(arch(0x0A65), Some(NvidiaArch::Tesla)); // GT 210
        assert_eq!(arch(0x0DE1), Some(NvidiaArch::Fermi)); // GT 430
        assert_eq!(arch(0x1080), Some(NvidiaArch::Fermi)); // GTX 580
        assert_eq!(arch(0x1180), Some(NvidiaArch::Kepler)); // GTX 680
        assert_eq!(arch(0x1004), Some(NvidiaArch::Kepler)); // GTX 780
        assert_eq!(arch(0x13C2), Some(NvidiaArch::Maxwell)); // GTX 970
        assert_eq!(arch(0x1B80), Some(NvidiaArch::Pascal)); // GTX 1080
        assert_eq!(arch(0x2206), Some(NvidiaArch::Ampere)); // RTX 3080
        assert_eq!(arch(0x2684), Some(NvidiaArch::Ada)); // RTX 4090
        assert_eq!(arch(0x2B85), Some(NvidiaArch::Blackwell)); // RTX 5090
        assert_eq!(arch(0x0001), None);
    }
}
