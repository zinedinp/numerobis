//! GPU vendors: by PCI vendor id, and by the names drivers and tools show.

/// PCI vendor ids.
pub mod vendor_id {
    pub const AMD: u32 = 0x1002;
    pub const NVIDIA: u32 = 0x10DE;
    pub const INTEL: u32 = 0x8086;
    pub const ARM: u32 = 0x13B5;
    pub const QUALCOMM: u32 = 0x5143;
    pub const QUALCOMM_ACPI: u32 = 0x4D4F_4351;
    pub const IMGTEC: u32 = 0x1010;
    pub const APPLE: u32 = 0x106B;
    pub const TENSTORRENT: u32 = 0x1E52;
    /// Software rasterisers (WARP, the D3D12 mapping layer's own ids).
    pub const MICROSOFT: u32 = 0x1414;
    /// Mesa's software drivers (llvmpipe, lavapipe) report this.
    pub const MESA: u32 = 0x10005;
}

/// A GPU vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Vendor {
    Amd,
    Nvidia,
    Intel,
    Arm,
    Qualcomm,
    ImgTec,
    Apple,
    Tenstorrent,
    Microsoft,
    Mesa,
    Other(u32),
}

/// Words that name a vendor: the company, its GPU brands, and the open
/// drivers (Mesa, kernel) that serve only its GPUs.
const WORDS: &[(&str, Vendor)] = &[
    ("nvidia", Vendor::Nvidia),
    ("geforce", Vendor::Nvidia),
    ("quadro", Vendor::Nvidia),
    ("nouveau", Vendor::Nvidia),
    ("nvk", Vendor::Nvidia),
    ("amd", Vendor::Amd),
    ("ati", Vendor::Amd),
    ("radeon", Vendor::Amd),
    ("radeonsi", Vendor::Amd),
    ("radv", Vendor::Amd),
    ("amdgpu", Vendor::Amd),
    ("intel", Vendor::Intel),
    ("i915", Vendor::Intel),
    ("xe", Vendor::Intel),
    ("arm", Vendor::Arm),
    ("mali", Vendor::Arm),
    ("immortalis", Vendor::Arm),
    ("panfrost", Vendor::Arm),
    ("panthor", Vendor::Arm),
    ("lima", Vendor::Arm),
    ("qualcomm", Vendor::Qualcomm),
    ("adreno", Vendor::Qualcomm),
    ("freedreno", Vendor::Qualcomm),
    ("turnip", Vendor::Qualcomm),
    ("msm", Vendor::Qualcomm),
    ("imagination", Vendor::ImgTec),
    ("imgtec", Vendor::ImgTec),
    ("powervr", Vendor::ImgTec),
    ("pvrsrvkm", Vendor::ImgTec),
    ("apple", Vendor::Apple),
    ("asahi", Vendor::Apple),
    ("tenstorrent", Vendor::Tenstorrent),
    ("microsoft", Vendor::Microsoft),
    ("mesa", Vendor::Mesa),
];

impl Vendor {
    #[must_use]
    pub const fn from_pci(id: u32) -> Self {
        match id {
            vendor_id::AMD => Self::Amd,
            vendor_id::NVIDIA => Self::Nvidia,
            vendor_id::INTEL => Self::Intel,
            vendor_id::ARM => Self::Arm,
            vendor_id::QUALCOMM | vendor_id::QUALCOMM_ACPI => Self::Qualcomm,
            vendor_id::IMGTEC => Self::ImgTec,
            vendor_id::APPLE => Self::Apple,
            vendor_id::TENSTORRENT => Self::Tenstorrent,
            vendor_id::MICROSOFT => Self::Microsoft,
            vendor_id::MESA => Self::Mesa,
            other => Self::Other(other),
        }
    }

    /// The vendor a name gives away, for GPUs reached without PCI ids
    /// (`GL_VENDOR`/`GL_RENDERER`, a phone's Vulkan `deviceName`, a kernel
    /// module): a company (`"NVIDIA Corporation"`, `"ATI Technologies
    /// Inc."`), a brand (`"Radeon"`, `"Mali"`, `"PowerVR"`) or an open
    /// driver (`"nouveau"`, `"freedreno"`, `"panfrost"`), as a whole word in
    /// any case.
    ///
    /// A GPU maker named anywhere wins over Microsoft and Mesa, whose names
    /// wrap other vendors' GPUs: `"D3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)"`
    /// is Qualcomm, `"Mesa Intel(R) UHD Graphics 620"` Intel.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if name.to_ascii_lowercase().contains("advanced micro devices") {
            return Some(Self::Amd);
        }
        let words = || {
            name.split(|c: char| !c.is_ascii_alphanumeric())
                .filter_map(|word| {
                    WORDS
                        .iter()
                        .find(|(w, _)| w.eq_ignore_ascii_case(word))
                        .map(|&(_, vendor)| vendor)
                })
        };
        words()
            .find(|v| !v.wraps_others())
            .or_else(|| words().next())
    }

    /// Microsoft and Mesa: their names stand in front of layers and
    /// rasterisers that may run on any vendor's GPU.
    const fn wraps_others(self) -> bool {
        matches!(self, Self::Microsoft | Self::Mesa)
    }

    /// The PCI vendor id.
    #[must_use]
    pub const fn id(self) -> u32 {
        match self {
            Self::Amd => vendor_id::AMD,
            Self::Nvidia => vendor_id::NVIDIA,
            Self::Intel => vendor_id::INTEL,
            Self::Arm => vendor_id::ARM,
            Self::Qualcomm => vendor_id::QUALCOMM,
            Self::ImgTec => vendor_id::IMGTEC,
            Self::Apple => vendor_id::APPLE,
            Self::Tenstorrent => vendor_id::TENSTORRENT,
            Self::Microsoft => vendor_id::MICROSOFT,
            Self::Mesa => vendor_id::MESA,
            Self::Other(id) => id,
        }
    }

    /// The name drivers and tools show (`"NVIDIA"`, `"AMD"`, ...); `None` for
    /// an unknown id.
    #[must_use]
    pub const fn name(self) -> Option<&'static str> {
        Some(match self {
            Self::Amd => "AMD",
            Self::Nvidia => "NVIDIA",
            Self::Intel => "Intel",
            Self::Arm => "ARM",
            Self::Qualcomm => "Qualcomm",
            Self::ImgTec => "ImgTec",
            Self::Apple => "Apple",
            Self::Tenstorrent => "Tenstorrent",
            Self::Microsoft => "Microsoft",
            Self::Mesa => "Mesa",
            Self::Other(_) => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for id in [
            vendor_id::AMD,
            vendor_id::NVIDIA,
            vendor_id::INTEL,
            vendor_id::ARM,
            vendor_id::QUALCOMM,
            vendor_id::IMGTEC,
            vendor_id::APPLE,
            vendor_id::TENSTORRENT,
            vendor_id::MICROSOFT,
            vendor_id::MESA,
        ] {
            let vendor = Vendor::from_pci(id);
            assert_eq!(Vendor::from_name(vendor.name().unwrap()), Some(vendor));
        }
    }

    #[test]
    fn driver_strings_name_their_vendor() {
        let v = Vendor::from_name;
        assert_eq!(v("NVIDIA Corporation"), Some(Vendor::Nvidia));
        assert_eq!(v("ATI Technologies Inc."), Some(Vendor::Amd));
        assert_eq!(v("Advanced Micro Devices, Inc."), Some(Vendor::Amd));
        assert_eq!(
            v("Intel Open Source Technology Center"),
            Some(Vendor::Intel)
        );
        assert_eq!(v("Imagination Technologies"), Some(Vendor::ImgTec));
        assert_eq!(v("Mali-G52 MC2"), Some(Vendor::Arm));
        assert_eq!(v("Adreno (TM) 506"), Some(Vendor::Qualcomm));
        assert_eq!(v("nouveau"), Some(Vendor::Nvidia));
        // The DRM driver names.
        assert_eq!(v("xe"), Some(Vendor::Intel));
        assert_eq!(v("i915"), Some(Vendor::Intel));
        assert_eq!(v("llvmpipe (LLVM 15.0.7, 256 bits)"), None);
        assert_eq!(v("Some GPU"), None);
        // Whole words only.
        assert_eq!(v("Charming Graphics"), None);
    }

    #[test]
    fn gpu_makers_win_over_wrappers() {
        let v = Vendor::from_name;
        assert_eq!(
            v("Mesa Intel(R) UHD Graphics 620 (KBL GT2)"),
            Some(Vendor::Intel)
        );
        assert_eq!(
            v("Microsoft Corporation D3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)"),
            Some(Vendor::Qualcomm)
        );
        assert_eq!(
            v("Microsoft Corporation GDI Generic"),
            Some(Vendor::Microsoft)
        );
        assert_eq!(v("Mesa llvmpipe"), Some(Vendor::Mesa));
    }
}
