//! Which architecture a GPU is: from its PCI ids where the tables know them,
//! from the model in its name where a driver gives no ids (Mali, PowerVR,
//! older Adrenos). One module per vendor; the generations that get no new
//! ids come from driver lists ([`generated`], `scripts/gen-pci.py`).

mod adreno;
mod amd;
mod generated;
mod intel;
mod mali;
mod nvidia;
mod powervr;
mod tenstorrent;

pub use adreno::{AdrenoArch, acpi_device_chars, acpi_device_id};
pub use amd::AmdArch;
pub use intel::IntelArch;
pub use mali::MaliArch;
pub use nvidia::NvidiaArch;
pub use powervr::PowerVrArch;
pub use tenstorrent::TtArch;

use super::Vendor;

/// A GPU's or card's architecture, as far as the tables know it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Architecture {
    Intel(IntelArch),
    Nvidia(NvidiaArch),
    Amd(AmdArch),
    Tenstorrent(TtArch),
    Adreno(AdrenoArch),
    Mali(MaliArch),
    PowerVr(PowerVrArch),
    Unknown,
}

impl Architecture {
    /// The architecture of PCI device `device` of vendor `vendor`. Mali and
    /// PowerVR have no id tables: they are [`Unknown`](Self::Unknown) here
    /// and named by [`from_name`](Self::from_name).
    #[must_use]
    pub const fn from_pci(vendor: Vendor, device: u32) -> Self {
        match vendor {
            Vendor::Intel => match IntelArch::from_device(device) {
                Some(arch) => Self::Intel(arch),
                None => Self::Unknown,
            },
            Vendor::Nvidia => match NvidiaArch::from_device(device) {
                Some(arch) => Self::Nvidia(arch),
                None => Self::Unknown,
            },
            Vendor::Amd => match AmdArch::from_device(device) {
                Some(arch) => Self::Amd(arch),
                None => Self::Unknown,
            },
            Vendor::Tenstorrent => match TtArch::from_device(device) {
                Some(arch) => Self::Tenstorrent(arch),
                None => Self::Unknown,
            },
            Vendor::Qualcomm => match AdrenoArch::from_device(device) {
                Some(arch) => Self::Adreno(arch),
                None => Self::Unknown,
            },
            _ => Self::Unknown,
        }
    }

    /// The architecture a `vendor`'s GPU name gives away, for GPUs reached
    /// without ids the tables know (GL strings, a phone's Vulkan
    /// `deviceName`): the model (`"Mali-G52"`, `"PowerVR Rogue GE8320"`,
    /// `"Adreno (TM) 506"`) or the chip an open driver names (Mesa's
    /// `"(HSW GT2)"`, `"polaris10"`, nouveau's `"NV124"`, NVK's `"GM204"`).
    /// Proprietary desktop names (`"GeForce GTX 970"`) give none.
    #[must_use]
    pub fn from_name(vendor: Vendor, name: &str) -> Self {
        let arch = match vendor {
            Vendor::Intel => IntelArch::from_name(name).map(Self::Intel),
            Vendor::Nvidia => NvidiaArch::from_name(name).map(Self::Nvidia),
            Vendor::Amd => AmdArch::from_name(name).map(Self::Amd),
            Vendor::Qualcomm => AdrenoArch::from_name(name).map(Self::Adreno),
            Vendor::Arm => MaliArch::from_name(name).map(Self::Mali),
            Vendor::ImgTec => PowerVrArch::from_name(name).map(Self::PowerVr),
            _ => None,
        };
        arch.unwrap_or(Self::Unknown)
    }

    /// A short name: `"Xe2-HPG"`, `"Ada"`, `"RDNA 3"`.
    #[must_use]
    pub const fn name(self) -> Option<&'static str> {
        Some(match self {
            Self::Intel(arch) => arch.name(),
            Self::Nvidia(arch) => arch.name(),
            Self::Amd(arch) => arch.name(),
            Self::Tenstorrent(arch) => arch.name(),
            Self::Adreno(arch) => arch.name(),
            Self::Mali(arch) => arch.name(),
            Self::PowerVr(arch) => arch.name(),
            Self::Unknown => return None,
        })
    }

    /// `Some(false)` where the architecture has no resizable BAR, for OSes
    /// that don't show the capability (Windows): NVIDIA before Ampere. No
    /// `Some(true)`: a capable chip may still lack it in its firmware (the
    /// first RTX 30 cards needed a VBIOS update).
    #[must_use]
    pub fn resizable_bar(self) -> Option<bool> {
        match self {
            Self::Nvidia(arch) if arch < NvidiaArch::Ampere => Some(false),
            _ => None,
        }
    }
}

/// The decimal model number that follows `prefix` in `name` (`"G52"` after
/// `"Mali-"` gives 52 for prefix `"Mali-G"`), up to the first non-digit.
fn model_after(name: &str, prefix: &str) -> Option<u32> {
    let at = name.find(prefix)? + prefix.len();
    let digits: &str = &name[at..];
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    digits[..end].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_ids_stay_unknown() {
        assert_eq!(
            Architecture::from_pci(Vendor::Intel, 0x0001),
            Architecture::Unknown
        );
        assert_eq!(
            Architecture::from_pci(Vendor::Arm, 0x1234),
            Architecture::Unknown
        );
        assert_eq!(Architecture::Unknown.name(), None);
        assert_eq!(
            Architecture::from_name(Vendor::Arm, "Some GPU"),
            Architecture::Unknown
        );
    }

    #[test]
    fn names_give_the_architecture_without_ids() {
        let a = Architecture::from_name;
        assert_eq!(
            a(Vendor::Arm, "Mali-G52 MC2"),
            Architecture::Mali(MaliArch::Bifrost)
        );
        assert_eq!(
            a(Vendor::ImgTec, "PowerVR Rogue GE8320"),
            Architecture::PowerVr(PowerVrArch::Rogue)
        );
        assert_eq!(
            a(Vendor::Qualcomm, "Adreno (TM) 506"),
            Architecture::Adreno(AdrenoArch::A5xx)
        );
        assert_eq!(
            a(Vendor::Intel, "Mesa Intel(R) HD Graphics 4600 (HSW GT2)"),
            Architecture::Intel(IntelArch::Gen7_5)
        );
        assert_eq!(
            a(
                Vendor::Intel,
                "Mesa DRI Intel(R) Ivybridge Mobile (IVB GT2)"
            ),
            Architecture::Intel(IntelArch::Gen7)
        );
        assert_eq!(
            a(Vendor::Amd, "AMD BARTS (DRM 2.50.0 / 6.1.0, LLVM 15.0.7)"),
            Architecture::Amd(AmdArch::TeraScale2)
        );
        assert_eq!(
            a(
                Vendor::Amd,
                "AMD Radeon RX 580 Series (radeonsi, polaris10, LLVM 17.0.6)"
            ),
            Architecture::Amd(AmdArch::Gcn4)
        );
        assert_eq!(
            a(
                Vendor::Amd,
                "AMD Radeon 680M (radeonsi, raphael_mendocino, LLVM 17.0.6)"
            ),
            Architecture::Amd(AmdArch::Rdna2)
        );
        assert_eq!(
            a(Vendor::Amd, "AMD Radeon 890M Graphics (RADV GFX1150)"),
            Architecture::Amd(AmdArch::Rdna3_5)
        );
        assert_eq!(
            a(Vendor::Nvidia, "NVC1"),
            Architecture::Nvidia(NvidiaArch::Fermi)
        );
        assert_eq!(
            a(Vendor::Nvidia, "NV124"),
            Architecture::Nvidia(NvidiaArch::Maxwell)
        );
        assert_eq!(
            a(Vendor::Nvidia, "NVE7"),
            Architecture::Nvidia(NvidiaArch::Kepler)
        );
        assert_eq!(
            a(Vendor::Nvidia, "NVIDIA GeForce GTX 970 (NVK GM204)"),
            Architecture::Nvidia(NvidiaArch::Maxwell)
        );
        assert_eq!(
            a(Vendor::Nvidia, "GeForce 8800 GT (G92)"),
            Architecture::Nvidia(NvidiaArch::Tesla)
        );
    }

    #[test]
    fn proprietary_and_foreign_names_give_none() {
        let a = Architecture::from_name;
        assert_eq!(
            a(Vendor::Nvidia, "NVIDIA GeForce GTX 970/PCIe/SSE2"),
            Architecture::Unknown
        );
        assert_eq!(
            a(Vendor::Nvidia, "NVIDIA GeForce GT 730"),
            Architecture::Unknown
        );
        assert_eq!(
            a(Vendor::Intel, "Intel(R) Arc(TM) B580 Graphics"),
            Architecture::Unknown
        );
        // The vendor gates the tables: a Mali name isn't asked of Intel.
        assert_eq!(a(Vendor::Intel, "Mali-G52 MC2"), Architecture::Unknown);
    }

    #[test]
    fn model_numbers_stop_at_the_first_non_digit() {
        assert_eq!(model_after("Mali-G52 MC2", "Mali-G"), Some(52));
        assert_eq!(model_after("Mali-T720", "Mali-T"), Some(720));
        assert_eq!(model_after("Mali-", "Mali-G"), None);
    }
}
