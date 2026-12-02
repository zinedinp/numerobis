//! Driver versions as each vendor counts them.

use std::fmt;

use super::Vendor;

/// The OS a driver version was read on: one vendor packs it differently per OS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverOs {
    Windows,
    Other,
}

impl DriverOs {
    /// The OS this was built for.
    #[must_use]
    pub const fn host() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else {
            Self::Other
        }
    }
}

/// A driver version as its vendor counts: up to four numbers, compared
/// left to right (compare versions of one vendor only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DriverVersion {
    parts: [u32; 4],
    len: usize,
}

impl DriverVersion {
    /// From its numbers, most significant first; more than four are cut.
    #[must_use]
    pub const fn new(parts: &[u32]) -> Self {
        let mut out = [0; 4];
        let mut i = 0;
        while i < parts.len() && i < 4 {
            out[i] = parts[i];
            i += 1;
        }
        Self { parts: out, len: i }
    }

    #[must_use]
    pub fn parts(&self) -> &[u32] {
        &self.parts[..self.len]
    }

    /// `"32.0.101.9175"`, `"24.3.1"`: up to four dot-separated numbers, the
    /// rest of the text after them ignored; `None` without a number.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let end = text
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(text.len());
        let parts: Vec<u32> = text[..end]
            .split('.')
            .take(4)
            .map_while(|p| p.parse().ok())
            .collect();
        (!parts.is_empty()).then(|| Self::new(&parts))
    }
}

impl fmt::Display for DriverVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, part) in self.parts().iter().enumerate() {
            if i > 0 {
                f.write_str(".")?;
            }
            write!(f, "{part}")?;
        }
        Ok(())
    }
}

/// `VkPhysicalDeviceProperties::driverVersion` as its vendor writes it out:
/// NVIDIA packs 10.8.8.6 bits, Intel's Windows driver 18.14 bits, everyone
/// else (Mesa among them) the Vulkan version layout.
#[must_use]
pub fn driver_version(vendor: Vendor, raw: u32, os: DriverOs) -> DriverVersion {
    match (vendor, os) {
        (Vendor::Nvidia, _) => {
            DriverVersion::new(&[raw >> 22, (raw >> 14) & 0xFF, (raw >> 6) & 0xFF, raw & 0x3F])
        }
        (Vendor::Intel, DriverOs::Windows) => DriverVersion::new(&[raw >> 14, raw & 0x3FFF]),
        _ => DriverVersion::new(&[raw >> 22, (raw >> 12) & 0x3FF, raw & 0xFFF]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_versions_are_unpacked_as_their_vendor_packs_them() {
        // NVIDIA 566.36: 566 << 22 | 36 << 14.
        let nvidia = (566 << 22) | (36 << 14);
        assert_eq!(
            driver_version(Vendor::Nvidia, nvidia, DriverOs::Windows).to_string(),
            "566.36.0.0"
        );
        // Intel on Windows, 101.6559: 101 << 14 | 6559.
        let intel = (101 << 14) + 6559;
        assert_eq!(
            driver_version(Vendor::Intel, intel, DriverOs::Windows).to_string(),
            "101.6559"
        );
        // Mesa on Linux, 24.3.1 in the Vulkan layout.
        let mesa = (24 << 22) | (3 << 12) | 1;
        assert_eq!(
            driver_version(Vendor::Intel, mesa, DriverOs::Other).to_string(),
            "24.3.1"
        );
        assert_eq!(
            driver_version(Vendor::Amd, mesa, DriverOs::Windows).to_string(),
            "24.3.1"
        );
    }

    #[test]
    fn driver_versions_compare_part_by_part() {
        let old = DriverVersion::new(&[101, 6559]);
        let new = DriverVersion::new(&[101, 9175]);
        assert!(old < new);
        assert_eq!(new.parts(), [101, 9175]);
        assert_eq!(DriverVersion::new(&[1, 2, 3, 4, 5]).to_string(), "1.2.3.4");
    }

    #[test]
    fn driver_versions_parse_from_text() {
        let p = |s| DriverVersion::parse(s).map(|v| v.to_string());
        assert_eq!(p("32.0.101.9175").as_deref(), Some("32.0.101.9175"));
        assert_eq!(p("24.3.1-devel").as_deref(), Some("24.3.1"));
        assert_eq!(p("566.36 (whql)").as_deref(), Some("566.36"));
        assert_eq!(p("1.2.3.4.5").as_deref(), Some("1.2.3.4"));
        assert_eq!(p("devel"), None);
    }
}
