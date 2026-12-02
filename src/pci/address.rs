//! PCI function addresses.

use std::fmt;
use std::str::FromStr;

/// A PCI function's address: `domain:bus:device.function`, as Linux names it
/// (`0000:03:00.0`) and `VK_EXT_pci_bus_info` reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PciAddress {
    pub domain: u32,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl fmt::Display for PciAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

impl FromStr for PciAddress {
    type Err = ();

    /// `0000:03:00.0`; the domain may be left out (`03:00.0`).
    fn from_str(s: &str) -> Result<Self, ()> {
        let (rest, function) = s.rsplit_once('.').ok_or(())?;
        let mut parts = rest.rsplit(':');
        let device = parts.next().ok_or(())?;
        let bus = parts.next().ok_or(())?;
        let domain = parts.next().unwrap_or("0");
        if parts.next().is_some() {
            return Err(());
        }
        let hex8 = |v: &str| u8::from_str_radix(v, 16).map_err(|_| ());
        Ok(Self {
            domain: u32::from_str_radix(domain, 16).map_err(|_| ())?,
            bus: hex8(bus)?,
            device: hex8(device)?,
            function: hex8(function)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci_addresses_parse_like_linux_names_them() {
        let a: PciAddress = "0000:03:00.0".parse().unwrap();
        assert_eq!(
            a,
            PciAddress {
                domain: 0,
                bus: 3,
                device: 0,
                function: 0
            }
        );
        assert_eq!(a.to_string(), "0000:03:00.0");
        assert_eq!(
            "0a:1f.7".parse::<PciAddress>().unwrap().to_string(),
            "0000:0a:1f.7"
        );
        assert!("0000:03:00".parse::<PciAddress>().is_err());
        assert!("1:2:3:4.0".parse::<PciAddress>().is_err());
    }
}
