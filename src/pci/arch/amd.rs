//! AMD architectures.

use super::generated;

/// AMD architectures, oldest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AmdArch {
    /// TeraScale 1 (VLIW5): Radeon HD 2000 to 4000, the RS780/RS880 chipsets.
    TeraScale1,
    /// TeraScale 2 (VLIW5): HD 5000, HD 6000 but the 6900s, Llano, Ontario.
    TeraScale2,
    /// TeraScale 3 (VLIW4): HD 6900, Trinity and Richland.
    TeraScale3,
    /// GCN 1 (Southern Islands): HD 7000, R7/R9 200 in part.
    Gcn1,
    /// GCN 2 (Sea Islands): R7/R9 200 in part, Kaveri, Kabini, Mullins.
    Gcn2,
    /// GCN 3 (Volcanic Islands): Tonga, Fiji, Carrizo, Stoney.
    Gcn3,
    /// GCN 4: Polaris (RX 400 and 500).
    Gcn4,
    /// GCN 5: Vega, Vega 20, and the Vega APUs (Raven to Cezanne).
    Gcn5,
    Rdna1,
    Rdna2,
    Rdna3,
    /// RDNA 3.5: Strix Point, Strix Halo.
    Rdna3_5,
    Rdna4,
    /// CDNA (Instinct): no display engine.
    Cdna,
}

impl AmdArch {
    /// TeraScale to GCN 5 from Mesa's and the kernel's lists, the rest by
    /// range.
    pub(super) const fn from_device(device: u32) -> Option<Self> {
        if let Some(arch) = generated::amd(device) {
            return Some(arch);
        }
        Some(match device {
            // Vega APUs the kernel finds through IP discovery: Picasso,
            // Cezanne, Lucienne, Barcelo.
            0x15D8 | 0x1638 | 0x164C | 0x15E7 => Self::Gcn5,
            0x7310..=0x731F | 0x7340..=0x734F | 0x7360..=0x736F => Self::Rdna1,
            // Navi 21-24, and the APUs Van Gogh, Rembrandt, Raphael, Mendocino,
            // Granite Ridge.
            0x73A0..=0x73FF | 0x7420..=0x743F | 0x163F | 0x1681 | 0x164E | 0x1506 | 0x13C0 => {
                Self::Rdna2
            }
            // Navi 31-33, Phoenix.
            0x7440..=0x749F | 0x15BF | 0x15C8 => Self::Rdna3,
            0x150E | 0x1586 => Self::Rdna3_5,
            0x7550..=0x759F => Self::Rdna4,
            // MI100, MI200, MI300.
            0x7388..=0x738F | 0x7408..=0x740F | 0x74A0..=0x74BF => Self::Cdna,
            _ => return None,
        })
    }

    /// From the chip family Mesa's drivers put in the name: r600's
    /// `"AMD BARTS (DRM 2.50.0 / ...)"`, radeonsi's `"AMD Radeon RX 580
    /// Series (radeonsi, polaris10, ...)"`, RADV's `"... (RADV GFX1150)"`.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        name.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .find_map(|word| Self::from_family(&word.to_ascii_uppercase()))
    }

    /// A chip family as Mesa and the kernel name it.
    fn from_family(family: &str) -> Option<Self> {
        Some(match family {
            "R600" | "RV610" | "RV620" | "RV630" | "RV635" | "RV670" | "RS780" | "RS880"
            | "RV710" | "RV730" | "RV740" | "RV770" => Self::TeraScale1,
            "CEDAR" | "REDWOOD" | "JUNIPER" | "CYPRESS" | "HEMLOCK" | "PALM" | "SUMO" | "SUMO2"
            | "BARTS" | "TURKS" | "CAICOS" => Self::TeraScale2,
            "CAYMAN" | "ARUBA" => Self::TeraScale3,
            "TAHITI" | "PITCAIRN" | "VERDE" | "OLAND" | "HAINAN" => Self::Gcn1,
            "BONAIRE" | "KAVERI" | "KABINI" | "HAWAII" | "MULLINS" => Self::Gcn2,
            "TOPAZ" | "ICELAND" | "TONGA" | "CARRIZO" | "FIJI" | "STONEY" => Self::Gcn3,
            "POLARIS10" | "POLARIS11" | "POLARIS12" | "VEGAM" => Self::Gcn4,
            "VEGA10" | "VEGA12" | "VEGA20" | "RAVEN" | "RAVEN2" | "RENOIR" => Self::Gcn5,
            "NAVI10" | "NAVI12" | "NAVI14" => Self::Rdna1,
            "NAVI21" | "NAVI22" | "NAVI23" | "NAVI24" | "VANGOGH" | "REMBRANDT"
            | "RAPHAEL_MENDOCINO" => Self::Rdna2,
            "NAVI31" | "NAVI32" | "NAVI33" | "PHOENIX" | "PHOENIX2" | "GFX1103_R1"
            | "GFX1103_R2" => Self::Rdna3,
            "GFX1150" | "GFX1151" | "GFX1152" | "GFX1153" => Self::Rdna3_5,
            "NAVI44" | "NAVI48" | "GFX1200" | "GFX1201" => Self::Rdna4,
            _ => return None,
        })
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::TeraScale1 => "TeraScale",
            Self::TeraScale2 => "TeraScale 2",
            Self::TeraScale3 => "TeraScale 3",
            Self::Gcn1 => "GCN 1",
            Self::Gcn2 => "GCN 2",
            Self::Gcn3 => "GCN 3",
            Self::Gcn4 => "GCN 4",
            Self::Gcn5 => "GCN 5",
            Self::Rdna1 => "RDNA 1",
            Self::Rdna2 => "RDNA 2",
            Self::Rdna3 => "RDNA 3",
            Self::Rdna3_5 => "RDNA 3.5",
            Self::Rdna4 => "RDNA 4",
            Self::Cdna => "CDNA",
        }
    }

    /// Any GCN generation.
    #[must_use]
    pub const fn is_gcn(self) -> bool {
        matches!(
            self,
            Self::Gcn1 | Self::Gcn2 | Self::Gcn3 | Self::Gcn4 | Self::Gcn5
        )
    }

    /// Any TeraScale generation (VLIW, no Vulkan driver).
    #[must_use]
    pub const fn is_terascale(self) -> bool {
        matches!(self, Self::TeraScale1 | Self::TeraScale2 | Self::TeraScale3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_are_named_by_their_ids() {
        let arch = AmdArch::from_device;
        assert_eq!(arch(0x9440), Some(AmdArch::TeraScale1)); // HD 4870
        assert_eq!(arch(0x6899), Some(AmdArch::TeraScale2)); // HD 5850
        assert_eq!(arch(0x6739), Some(AmdArch::TeraScale2)); // HD 6850
        assert_eq!(arch(0x6718), Some(AmdArch::TeraScale3)); // HD 6970
        assert_eq!(arch(0x6798), Some(AmdArch::Gcn1)); // HD 7970
        assert_eq!(arch(0x67B0), Some(AmdArch::Gcn2)); // R9 290X
        assert_eq!(arch(0x7300), Some(AmdArch::Gcn3)); // R9 Fury
        assert_eq!(arch(0x67DF), Some(AmdArch::Gcn4)); // RX 580
        assert_eq!(arch(0x687F), Some(AmdArch::Gcn5)); // Vega 64
        assert_eq!(arch(0x15DD), Some(AmdArch::Gcn5)); // Raven Ridge
        assert_eq!(arch(0x1638), Some(AmdArch::Gcn5)); // Cezanne
        assert_eq!(arch(0x73BF), Some(AmdArch::Rdna2)); // RX 6800 XT
        assert_eq!(arch(0x164E), Some(AmdArch::Rdna2)); // Raphael
        assert_eq!(arch(0x13C0), Some(AmdArch::Rdna2)); // Granite Ridge
        assert_eq!(arch(0x744C), Some(AmdArch::Rdna3)); // RX 7900 XTX
        assert_eq!(arch(0x7550), Some(AmdArch::Rdna4)); // RX 9070 XT
        assert_eq!(arch(0x0001), None);
        assert!(AmdArch::Gcn4.is_gcn() && AmdArch::TeraScale2.is_terascale());
    }
}
