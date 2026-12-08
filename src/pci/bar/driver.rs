//! The driver bound to a GPU, as the OS tells it without any graphics API.

use std::fmt;

use crate::pci::DriverVersion;

/// The driver bound to a GPU.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Driver {
    /// The kernel module (Linux, the device's `driver` link): `amdgpu` or
    /// `radeon`, `nouveau` or `nvidia`, `i915` or `xe`, ...
    pub module: Option<String>,
    /// The installed driver's version in its INF numbering (Windows,
    /// `DEVPKEY_Device_DriverVersion`): `32.0.101.9175`, `31.0.15.6636`.
    /// On Linux the module's own (`/sys/module/<module>/version`), which
    /// `nvidia` has and in-tree drivers (`amdgpu`, `i915`, `xe`) lack.
    pub version: Option<DriverVersion>,
    /// The same version as the vendor's tools count it (Windows; NVIDIA
    /// `621.47`, Intel `101.9175`; see [`vendor_driver_version`](crate::pci::vendor_driver_version)).
    pub vendor_version: Option<DriverVersion>,
    /// The driver's date (Windows, `DEVPKEY_Device_DriverDate`).
    pub date: Option<Date>,
}

impl Driver {
    /// Whether the OS told anything.
    #[must_use]
    pub fn is_known(&self) -> bool {
        self.module.is_some() || self.version.is_some() || self.date.is_some()
    }
}

impl fmt::Display for Driver {
    /// `amdgpu`, `101.9175 (INF 32.0.101.9175) of 2025-10-20`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut sep = "";
        if let Some(module) = &self.module {
            f.write_str(module)?;
            sep = " ";
        }
        match (self.vendor_version, self.version) {
            (Some(own), Some(inf)) => write!(f, "{sep}{own} (INF {inf})")?,
            (_, Some(inf)) => write!(f, "{sep}{inf}")?,
            _ => {}
        }
        if self.version.is_some() {
            sep = " ";
        }
        if let Some(date) = self.date {
            write!(f, "{sep}of {date}")?;
        }
        Ok(())
    }
}

/// A calendar day.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Date {
    pub year: u16,
    pub month: u8,
    pub day: u8,
}

impl Date {
    /// From a Windows `FILETIME`: 100 ns ticks since 1601-01-01 UTC.
    #[must_use]
    pub fn from_filetime(ticks: u64) -> Option<Self> {
        const TICKS_PER_DAY: u64 = 864_000_000_000;
        // Days from 1601-01-01 to 1970-01-01.
        const UNIX_EPOCH: i64 = 134_774;
        let days = i64::try_from(ticks / TICKS_PER_DAY).ok()? - UNIX_EPOCH;
        Self::from_unix_days(days)
    }

    /// The civil date `days` after 1970-01-01 (Howard Hinnant's
    /// `civil_from_days`).
    fn from_unix_days(days: i64) -> Option<Self> {
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = yoe + era * 400 + i64::from(month <= 2);
        Some(Self {
            year: u16::try_from(year).ok()?,
            month: u8::try_from(month).ok()?,
            day: u8::try_from(day).ok()?,
        })
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filetimes_become_dates() {
        // 1970-01-01 is 11_644_473_600 s after 1601-01-01.
        let epoch = 11_644_473_600 * 10_000_000;
        assert_eq!(
            Date::from_filetime(epoch).unwrap().to_string(),
            "1970-01-01"
        );
        // 2024-02-29: 19_782 days after 1970.
        let leap = epoch + 19_782 * 864_000_000_000;
        assert_eq!(Date::from_filetime(leap).unwrap().to_string(), "2024-02-29");
        assert_eq!(Date::from_filetime(0).unwrap().to_string(), "1601-01-01");
    }

    #[test]
    fn drivers_read_as_one_line() {
        let windows = Driver {
            version: DriverVersion::parse("32.0.101.9175"),
            date: Some(Date {
                year: 2025,
                month: 10,
                day: 20,
            }),
            ..Driver::default()
        };
        assert_eq!(windows.to_string(), "32.0.101.9175 of 2025-10-20");
        let nvidia = Driver {
            vendor_version: DriverVersion::parse("621.47"),
            version: DriverVersion::parse("32.0.16.2147"),
            ..Driver::default()
        };
        assert_eq!(nvidia.to_string(), "621.47 (INF 32.0.16.2147)");
        let linux = Driver {
            module: Some("amdgpu".into()),
            ..Driver::default()
        };
        assert_eq!(linux.to_string(), "amdgpu");
        assert!(!Driver::default().is_known());
    }
}
