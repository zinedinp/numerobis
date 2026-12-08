//! Qualcomm Adreno generations.

use super::model_after;

/// Qualcomm Adreno generations, as Mesa's freedreno groups them, oldest
/// first. A3xx to A5xx are named only from the model (`"Adreno (TM) 506"`):
/// no Vulkan driver reports them by chip id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AdrenoArch {
    /// A3xx: GLES 3.0.
    A3xx,
    /// A4xx: GLES 3.1.
    A4xx,
    /// A5xx: GLES 3.2, Vulkan 1.0/1.1 on the proprietary driver only.
    A5xx,
    /// A6xx, with A702 and A704 (an A6xx core despite the name).
    A6xx,
    /// A7xx gen 1: A710, A720, A722, A725, A730.
    A7xxGen1,
    /// A7xx gen 2: A735, A740, Snapdragon X1-45 and X1-85.
    A7xxGen2,
    /// A7xx gen 3: A750, A753.
    A7xxGen3,
    /// A8xx: A810 to A840, Snapdragon X2.
    A8xx,
}

impl AdrenoArch {
    /// By ACPI id (Windows) or chip id (Mesa's `freedreno_devices.py`; the
    /// speed bin above bit 32 is cut by Vulkan).
    pub(super) const fn from_device(device: u32) -> Option<Self> {
        if let Some(acpi) = acpi_device_chars(device) {
            // From the drivers' INF: X1-85 and X1-45.
            return match &acpi {
                b"0C36" | b"0D17" => Some(Self::A7xxGen2),
                _ => None,
            };
        }
        Some(match device {
            0x0600_0000..=0x0700_FFFF => Self::A6xx,
            0x0701_0000 | 0x0703_0001 | 0x0703_0002 | 0x4302_0000 | 0x4302_0100 => Self::A7xxGen1,
            0x4303_0B00 | 0x4303_0C00 | 0x4303_0E01 | 0x4305_0A00 | 0x4305_0A01 | 0x4305_0B00
            | 0x4305_0C01 => Self::A7xxGen2,
            0x4305_1401 | 0x4305_1701 => Self::A7xxGen3,
            0x4400_0000..=0x44FF_FFFF => Self::A8xx,
            _ => return None,
        })
    }

    /// From the model in a driver's name: `"Adreno (TM) 506"` (proprietary
    /// GLES), `"FD506"` (older freedreno), `"Adreno X1-85"`.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        if name.contains("X1-") {
            return Some(Self::A7xxGen2);
        }
        if name.contains("X2-") {
            return Some(Self::A8xx);
        }
        let model = model_after(name, "Adreno (TM) ")
            .or_else(|| model_after(name, "Adreno "))
            .or_else(|| model_after(name, "FD"))?;
        Some(match model {
            300..=399 => Self::A3xx,
            400..=499 => Self::A4xx,
            500..=599 => Self::A5xx,
            600..=699 | 702 | 704 => Self::A6xx,
            710 | 720 | 722 | 725 | 730 => Self::A7xxGen1,
            735 | 740 => Self::A7xxGen2,
            750 | 753 => Self::A7xxGen3,
            800..=899 => Self::A8xx,
            _ => return None,
        })
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::A3xx => "Adreno 3xx",
            Self::A4xx => "Adreno 4xx",
            Self::A5xx => "Adreno 5xx",
            Self::A6xx => "Adreno 6xx",
            Self::A7xxGen1 => "Adreno 7xx gen 1",
            Self::A7xxGen2 => "Adreno 7xx gen 2",
            Self::A7xxGen3 => "Adreno 7xx gen 3",
            Self::A8xx => "Adreno 8xx",
        }
    }
}

/// The four characters of an ACPI device id (`"0C36"`) as Qualcomm's
/// Windows driver reports them: a little-endian `u32`.
#[must_use]
pub const fn acpi_device_id(id: [u8; 4]) -> u32 {
    u32::from_le_bytes(id)
}

/// The ACPI device id in `device` when all four bytes are hex digits.
#[must_use]
pub const fn acpi_device_chars(device: u32) -> Option<[u8; 4]> {
    let b = device.to_le_bytes();
    let mut i = 0;
    while i < 4 {
        if !matches!(b[i], b'0'..=b'9' | b'A'..=b'F') {
            return None;
        }
        i += 1;
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pci::{Architecture, Gpu, Vendor};

    #[test]
    fn adrenos_are_named_by_chip_or_acpi_id() {
        let arch = |vendor, device| Gpu::from_pci(vendor, device).architecture;
        let gen2 = Architecture::Adreno(AdrenoArch::A7xxGen2);
        // Windows: the X1-85's ACPI id "0C36", as vulkaninfo shows it.
        assert_eq!(acpi_device_id(*b"0C36"), 0x3633_4330);
        assert_eq!(arch(0x5143, 0x3633_4330), gen2);
        assert_eq!(arch(0x5143, acpi_device_id(*b"0D17")), gen2); // X1-45
        // DXGI and Dozen name the vendor "QCOM".
        let dxgi = Gpu::from_pci(0x4D4F_4351, acpi_device_id(*b"0C36"));
        assert_eq!((dxgi.vendor, dxgi.architecture), (Vendor::Qualcomm, gen2));
        // Turnip: chip ids.
        assert_eq!(arch(0x5143, 0x4303_0C00), gen2); // X1-45
        assert_eq!(arch(0x5143, 0x4305_0C01), gen2); // X1-85
        let a = |d| AdrenoArch::from_device(d);
        assert_eq!(a(0x4305_1401), Some(AdrenoArch::A7xxGen3)); // A750
        assert_eq!(a(0x0703_0001), Some(AdrenoArch::A7xxGen1)); // A730
        assert_eq!(a(0x0700_0200), Some(AdrenoArch::A6xx)); // A702
        assert_eq!(a(0x0603_0500), Some(AdrenoArch::A6xx)); // 7c+ Gen 3
        assert_eq!(a(0x4405_0001), Some(AdrenoArch::A8xx)); // A830
        assert_eq!(a(acpi_device_id(*b"0FFF")), None);
        assert_eq!(a(0x4303_0000), None);
        assert_eq!(acpi_device_chars(0x4303_0C00), None);
    }

    #[test]
    fn older_adrenos_are_named_by_their_model() {
        let a = AdrenoArch::from_name;
        assert_eq!(a("Adreno (TM) 306"), Some(AdrenoArch::A3xx));
        assert_eq!(a("Adreno (TM) 430"), Some(AdrenoArch::A4xx));
        assert_eq!(a("Adreno (TM) 506"), Some(AdrenoArch::A5xx));
        assert_eq!(a("FD530"), Some(AdrenoArch::A5xx));
        assert_eq!(a("Adreno (TM) 618"), Some(AdrenoArch::A6xx));
        assert_eq!(a("Turnip Adreno (TM) 740"), Some(AdrenoArch::A7xxGen2));
        assert_eq!(
            a("Qualcomm(R) Adreno(TM) X1-85 GPU"),
            Some(AdrenoArch::A7xxGen2)
        );
        assert_eq!(a("Adreno (TM) 790"), None);
        assert_eq!(a("Mali-G52"), None);
    }
}
