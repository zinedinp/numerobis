//! Which GPU or accelerator card a pair of PCI ids names, on every OS and
//! before any backend opens the device: the ids are what Vulkan
//! (`vendorID`, `deviceID`), DXGI, sysfs and tt-kmd all report. For a graphics host that picks vendor paths at run
//! time, as miraculix's feature sets do for CPUs.
//!
//! The architecture tables hold the ids known to this crate; an id outside
//! them is [`Architecture::Unknown`], never a guess. One module per vendor
//! under `arch`; vendors by id and name in `vendor`, driver versions in
//! `driver`, addresses in `address`.

mod address;
mod arch;
pub mod bar;
mod driver;
mod vendor;

pub use address::PciAddress;
pub use arch::{
    AdrenoArch, AmdArch, Architecture, IntelArch, MaliArch, NvidiaArch, PowerVrArch, TtArch,
    acpi_device_chars, acpi_device_id,
};
pub use driver::{DriverOs, DriverVersion, driver_version, vendor_driver_version};
pub use vendor::{Vendor, vendor_id};

/// A GPU or card known by its PCI ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gpu {
    pub vendor: Vendor,
    pub device: u32,
    pub architecture: Architecture,
}

impl Gpu {
    #[must_use]
    pub const fn from_pci(vendor: u32, device: u32) -> Self {
        let vendor = Vendor::from_pci(vendor);
        Self {
            vendor,
            device,
            architecture: Architecture::from_pci(vendor, device),
        }
    }

    /// The architecture from the GPU's `name` where the ids left it unknown
    /// (Mali and PowerVR have no id tables): see [`Architecture::from_name`].
    #[must_use]
    pub fn or_named(mut self, name: &str) -> Self {
        if self.architecture == Architecture::Unknown {
            self.architecture = Architecture::from_name(self.vendor, name);
        }
        self
    }
}

/// `bytes` with a binary unit, for logs (`11.83 GiB`, `256 MiB`).
#[must_use]
pub fn bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut unit = 0;
    let mut whole = bytes;
    while whole >= 1024 && unit + 1 < UNITS.len() {
        whole /= 1024;
        unit += 1;
    }
    let exact = bytes.is_multiple_of(1 << (10 * unit));
    if exact {
        format!("{whole} {}", UNITS[unit])
    } else {
        #[allow(clippy::cast_precision_loss, reason = "two decimals for a log")]
        let v = bytes as f64 / (1u64 << (10 * unit)) as f64;
        format!("{v:.2} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_name_vendor_and_architecture() {
        let gpu = Gpu::from_pci(0x8086, 0xE20B); // Arc B580
        assert_eq!(gpu.vendor, Vendor::Intel);
        assert_eq!(gpu.architecture, Architecture::Intel(IntelArch::Xe2Hpg));
        let other = Gpu::from_pci(0x1234, 0x5678);
        assert_eq!(other.vendor, Vendor::Other(0x1234));
        assert_eq!(other.vendor.name(), None);
        assert_eq!(other.architecture, Architecture::Unknown);
    }

    #[test]
    fn byte_counts_read_in_binary_units() {
        assert_eq!(bytes(256 << 20), "256 MiB");
        assert_eq!(bytes(1536), "1.50 KiB");
    }
}
