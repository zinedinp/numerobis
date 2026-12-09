//! Intel graphics generations.

use super::generated;

/// Intel graphics architectures, oldest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntelArch {
    /// Gen6: Sandy Bridge.
    Gen6,
    /// Gen7: Ivy Bridge, Bay Trail.
    Gen7,
    /// Gen7.5: Haswell.
    Gen7_5,
    /// Gen8: Broadwell, Cherry Trail and Braswell.
    Gen8,
    /// Gen9 / Gen9.5: Skylake to Comet Lake, Apollo Lake, Gemini Lake.
    Gen9,
    /// Gen11: Ice Lake, Elkhart Lake, Jasper Lake.
    Gen11,
    /// Xe-LP: Tiger Lake, Rocket Lake, Alder Lake, Raptor Lake, DG1.
    XeLp,
    /// Xe-LPG: Meteor Lake, Arrow Lake.
    XeLpg,
    /// Xe-HPG: Arc A-series (Alchemist, DG2).
    XeHpg,
    /// Xe-HPC: Data Center GPU Max (Ponte Vecchio).
    XeHpc,
    /// Xe2-LPG: Lunar Lake.
    Xe2Lpg,
    /// Xe2-HPG: Arc B-series (Battlemage).
    Xe2Hpg,
    /// Xe3-LPG: Panther Lake.
    Xe3Lpg,
}

impl IntelArch {
    /// Gen6 to Gen11 from Mesa's lists, the current ones by range.
    pub(super) const fn from_device(device: u32) -> Option<Self> {
        if let Some(arch) = generated::intel(device) {
            return Some(arch);
        }
        Some(match device {
            0x9A40..=0x9AFF
            | 0x4C80..=0x4C9F
            | 0x4680..=0x46FF
            | 0xA720..=0xA7FF
            | 0x4905..=0x4908 => Self::XeLp,
            0x7D00..=0x7DFF => Self::XeLpg,
            0x5690..=0x56CF => Self::XeHpg,
            0x0BD0..=0x0BDB => Self::XeHpc,
            0x6420 | 0x64A0 | 0x64B0 => Self::Xe2Lpg,
            // Arc Pro B65/B70 (0xE222, 0xE223) from Intel's Xe KMD GPU
            // table (dgpu-docs.intel.com, "Xe KMD Driver GPUs").
            0xE200..=0xE21F | 0xE222 | 0xE223 => Self::Xe2Hpg,
            // Panther Lake, same table: Arc B390 (0xB080, 0xB082, 0xB084,
            // 0xB086), Arc B370 (0xB081, 0xB083, 0xB085, 0xB087), Intel
            // Graphics (0xB090, 0xB0A0).
            0xB080..=0xB087 | 0xB090 | 0xB0A0 => Self::Xe3Lpg,
            _ => return None,
        })
    }

    /// From the platform code Mesa's drivers (anv, hasvk, iris, crocus) put
    /// last in the name: `"Mesa Intel(R) HD Graphics 4600 (HSW GT2)"`.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        let open = name.rfind('(')?;
        let code = name[open + 1..].split([' ', ')']).next()?;
        Some(match code {
            "SNB" => Self::Gen6,
            "IVB" | "BYT" => Self::Gen7,
            "HSW" => Self::Gen7_5,
            "BDW" | "CHV" | "BSW" => Self::Gen8,
            "SKL" | "KBL" | "CFL" | "CML" | "WHL" | "AML" | "BXT" | "APL" | "GLK" => Self::Gen9,
            "ICL" | "EHL" | "JSL" => Self::Gen11,
            "TGL" | "RKL" | "ADL" | "RPL" | "DG1" => Self::XeLp,
            "MTL" | "ARL" => Self::XeLpg,
            "DG2" => Self::XeHpg,
            "PVC" => Self::XeHpc,
            "LNL" => Self::Xe2Lpg,
            "BMG" => Self::Xe2Hpg,
            "PTL" => Self::Xe3Lpg,
            _ => return None,
        })
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Gen6 => "Gen6",
            Self::Gen7 => "Gen7",
            Self::Gen7_5 => "Gen7.5",
            Self::Gen8 => "Gen8",
            Self::Gen9 => "Gen9",
            Self::Gen11 => "Gen11",
            Self::XeLp => "Xe-LP",
            Self::XeLpg => "Xe-LPG",
            Self::XeHpg => "Xe-HPG",
            Self::XeHpc => "Xe-HPC",
            Self::Xe2Lpg => "Xe2-LPG",
            Self::Xe2Hpg => "Xe2-HPG",
            Self::Xe3Lpg => "Xe3-LPG",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_are_named_by_their_ids() {
        let arch = IntelArch::from_device;
        assert_eq!(arch(0x0102), Some(IntelArch::Gen6)); // HD 2000
        assert_eq!(arch(0x0166), Some(IntelArch::Gen7)); // HD 4000 (mobile)
        assert_eq!(arch(0x0F31), Some(IntelArch::Gen7)); // Bay Trail
        assert_eq!(arch(0x0412), Some(IntelArch::Gen7_5)); // HD 4600
        assert_eq!(arch(0x1616), Some(IntelArch::Gen8)); // HD 5500
        assert_eq!(arch(0x22B1), Some(IntelArch::Gen8)); // Braswell
        assert_eq!(arch(0x5A85), Some(IntelArch::Gen9)); // Apollo Lake HD 500
        assert_eq!(arch(0x3185), Some(IntelArch::Gen9)); // Gemini Lake UHD 600
        assert_eq!(arch(0x5917), Some(IntelArch::Gen9)); // UHD 620
        assert_eq!(arch(0x9BC5), Some(IntelArch::Gen9)); // Comet Lake UHD 630
        assert_eq!(arch(0x8A52), Some(IntelArch::Gen11)); // Iris Plus G7
        assert_eq!(arch(0x4E55), Some(IntelArch::Gen11)); // Jasper Lake
        assert_eq!(arch(0xA780), Some(IntelArch::XeLp)); // UHD 770
        assert_eq!(arch(0x56A0), Some(IntelArch::XeHpg)); // Arc A770
        assert_eq!(arch(0x0BD5), Some(IntelArch::XeHpc)); // Max 1550
        assert_eq!(arch(0xE20B), Some(IntelArch::Xe2Hpg)); // Arc B580
        assert_eq!(arch(0xE223), Some(IntelArch::Xe2Hpg)); // Arc Pro B70
        assert_eq!(arch(0xB080), Some(IntelArch::Xe3Lpg)); // Arc B390
        assert_eq!(arch(0xB0A0), Some(IntelArch::Xe3Lpg)); // Intel Graphics
        assert_eq!(arch(0xB088), None);
        assert_eq!(arch(0x0001), None);
    }

    #[test]
    fn generations_order_oldest_first() {
        assert!(IntelArch::Gen7 < IntelArch::Gen7_5);
        assert!(IntelArch::Gen11 < IntelArch::XeLp);
        assert!(IntelArch::Xe2Hpg < IntelArch::Xe3Lpg);
    }
}
