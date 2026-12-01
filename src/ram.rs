//! The machine's physical memory as the OS reports it: what an integrated
//! or `SoC` GPU shares with everything else, kept apart from a card's VRAM
//! (`pci::bar`, `vulkan::Memory`).
//!
//! - How much there is and how much is free now: Windows
//!   `GlobalMemoryStatusEx`, Linux `/proc/meminfo` ([`read`]).
//! - What it is: the kind (DDR5, LPDDR5X, ...), the speed and the bus width,
//!   from the firmware's SMBIOS memory devices ([`config`], parsed in
//!   [`smbios`]). Windows `GetSystemFirmwareTable`; Linux
//!   `/sys/firmware/dmi/tables/DMI`, which only root may read. Device-tree
//!   machines (most Arm Linux boards) have no SMBIOS.
//!
//! [`SystemMemory`] puts both together; `pci::bar::Gpu::system_ram` holds
//! one for the GPUs that share it.

use std::fmt;
use std::sync::OnceLock;

use crate::pci::bytes;
use crate::platform::{Status, Support};

pub mod smbios;

/// Where this was run: Windows; Linux only unit-tested.
pub const SUPPORT: Support = Support::new(Status::Untested, Status::Tested);

/// Physical memory in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ram {
    pub total: u64,
    /// What can be allocated without paging out: free plus reclaimable
    /// caches (Linux `MemAvailable`, Windows `ullAvailPhys`).
    pub available: u64,
}

/// A memory technology, system RAM's or a `SoC`'s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryKind {
    Ddr3,
    Ddr4,
    Ddr5,
    Lpddr3,
    Lpddr4,
    /// SMBIOS has no code for it; known from the [`crate::soc`] catalogue.
    Lpddr4x,
    Lpddr5,
    /// SMBIOS reports it as LPDDR5; above LPDDR5's 6400 MT/s it can only be
    /// this ([`smbios::Device`]).
    Lpddr5x,
    /// `MediaTek`'s LPDDR5 "Turbo" (9600 MT/s); from the catalogue only.
    Lpddr5t,
    Hbm,
    /// Another SMBIOS memory type code.
    Other(u8),
}

impl MemoryKind {
    /// Soldered low-power memory, the kind `SoC`s and thin laptops carry.
    #[must_use]
    pub const fn is_low_power(self) -> bool {
        matches!(
            self,
            Self::Lpddr3
                | Self::Lpddr4
                | Self::Lpddr4x
                | Self::Lpddr5
                | Self::Lpddr5x
                | Self::Lpddr5t
        )
    }
}

impl fmt::Display for MemoryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Ddr3 => "DDR3",
            Self::Ddr4 => "DDR4",
            Self::Ddr5 => "DDR5",
            Self::Lpddr3 => "LPDDR3",
            Self::Lpddr4 => "LPDDR4",
            Self::Lpddr4x => "LPDDR4X",
            Self::Lpddr5 => "LPDDR5",
            Self::Lpddr5x => "LPDDR5X",
            Self::Lpddr5t => "LPDDR5T",
            Self::Hbm => "HBM",
            Self::Other(code) => return write!(f, "memory type {code:#04x}"),
        };
        f.write_str(name)
    }
}

/// Bytes per second over a `width`-bit bus at `speed` MT/s.
#[must_use]
pub fn bandwidth(speed: u32, width: u32) -> f64 {
    f64::from(speed) * 1e6 * f64::from(width) / 8.0
}

/// How the installed memory is set up, from the SMBIOS memory devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// The kind most of the installed devices are.
    pub kind: MemoryKind,
    /// MT/s the bus runs at: the slowest device's configured speed.
    pub speed: Option<u32>,
    /// Data bits over all installed devices (128 for dual-channel DDR5 or
    /// eight 16-bit LPDDR5X channels), where each device tells its own.
    /// Soldered memory lists one device per channel; of modules, only one
    /// or two count, since SMBIOS doesn't tell two modules on a channel
    /// (a desktop with four DIMMs, still 128-bit) from four channels.
    pub bus_width: Option<u32>,
    /// Every device soldered down (a row of chips or on the package), as
    /// LPDDR always is.
    pub soldered: bool,
}

impl Config {
    /// Peak bytes per second, where speed and width are known.
    #[must_use]
    pub fn bandwidth(&self) -> Option<f64> {
        Some(bandwidth(self.speed?, self.bus_width?))
    }

    /// From the installed devices; `None` when there are none.
    #[must_use]
    pub fn of(devices: &[smbios::Device]) -> Option<Self> {
        let first = devices.first()?;
        let kind = devices
            .iter()
            .map(|d| d.kind)
            .max_by_key(|&k| devices.iter().filter(|d| d.kind == k).count())
            .unwrap_or(first.kind);
        let soldered = devices.iter().all(|d| d.soldered);
        let bus_width = devices
            .iter()
            .map(|d| d.data_width.map(u32::from))
            .sum::<Option<u32>>()
            .filter(|_| soldered || devices.len() <= 2);
        Some(Self {
            kind,
            speed: devices.iter().filter_map(|d| d.speed).min(),
            bus_width,
            soldered,
        })
    }
}

impl fmt::Display for Config {
    /// `LPDDR5X-8448, 128-bit (135.17 GB/s)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kind)?;
        if let Some(speed) = self.speed {
            write!(f, "-{speed}")?;
        }
        if let Some(width) = self.bus_width {
            write!(f, ", {width}-bit")?;
        }
        if let Some(bw) = self.bandwidth() {
            write!(f, " ({:.2} GB/s)", bw / 1e9)?;
        }
        Ok(())
    }
}

/// System RAM as a GPU that shares it sees it: how much, and what.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemMemory {
    pub total: u64,
    pub config: Option<Config>,
}

impl SystemMemory {
    /// Just the size.
    #[must_use]
    pub const fn sized(total: u64) -> Self {
        Self {
            total,
            config: None,
        }
    }
}

impl fmt::Display for SystemMemory {
    /// `32 GiB LPDDR5X-8448, 128-bit (135.17 GB/s)`, or `32 GiB`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", bytes(self.total))?;
        match self.config {
            Some(c) => write!(f, " {c}"),
            None => Ok(()),
        }
    }
}

/// The machine's memory now; `None` where the OS can't be read.
#[must_use]
pub fn read() -> Option<Ram> {
    #[cfg(windows)]
    return windows::read();
    #[cfg(target_os = "linux")]
    return parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?);
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

static CONFIG: OnceLock<Option<Config>> = OnceLock::new();

/// The memory setup from SMBIOS, read once and kept (it changes only with
/// the hardware). `None` where the firmware table can't be read or lists
/// no installed device.
#[must_use]
pub fn config() -> Option<Config> {
    *CONFIG.get_or_init(|| Config::of(&smbios::read_devices()?))
}

/// Total RAM and its setup, for the GPUs that share it.
#[must_use]
pub fn system() -> Option<SystemMemory> {
    Some(SystemMemory {
        total: read()?.total,
        config: config(),
    })
}

/// `MemTotal` and `MemAvailable` of a `/proc/meminfo`.
#[must_use]
pub fn parse_meminfo(text: &str) -> Option<Ram> {
    let field = |name: &str| {
        let line = text.lines().find(|l| l.starts_with(name))?;
        let kib: u64 = line[name.len()..]
            .trim()
            .trim_end_matches("kB")
            .trim()
            .parse()
            .ok()?;
        kib.checked_mul(1024)
    };
    Some(Ram {
        total: field("MemTotal:")?,
        available: field("MemAvailable:")?,
    })
}

#[cfg(windows)]
mod windows {
    use super::Ram;

    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    const _: () = assert!(size_of::<MemoryStatus>() == 64);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }

    pub(super) fn read() -> Option<Ram> {
        let mut status = MemoryStatus {
            length: 64,
            load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `status` is a `MEMORYSTATUSEX` with its length set.
        let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) } != 0;
        ok.then_some(Ram {
            total: status.total_phys,
            available: status.avail_phys,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_gives_total_and_available() {
        let text = "MemTotal:       16303596 kB\nMemFree:         1048576 kB\n\
                    MemAvailable:    8151798 kB\nBuffers:          123456 kB\n";
        assert_eq!(
            parse_meminfo(text),
            Some(Ram {
                total: 16_303_596 * 1024,
                available: 8_151_798 * 1024,
            })
        );
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn this_machine_has_memory() {
        if let Some(ram) = read() {
            assert!(ram.total > 0 && ram.available <= ram.total);
        }
        if let Some(system) = system() {
            assert!(system.total > 0);
        }
    }

    #[test]
    fn configs_add_up_channels_and_take_the_slowest_speed() {
        let lp = |speed| smbios::Device {
            size: 4 << 30,
            kind: MemoryKind::Lpddr5x,
            speed: Some(speed),
            data_width: Some(16),
            soldered: true,
        };
        // Eight 16-bit LPDDR5X channels, as a Snapdragon X Elite laptop lists them.
        let x_elite = Config::of(&[lp(8448); 8]).unwrap();
        assert_eq!(
            (x_elite.bus_width, x_elite.speed, x_elite.soldered),
            (Some(128), Some(8448), true)
        );
        assert_eq!(x_elite.to_string(), "LPDDR5X-8448, 128-bit (135.17 GB/s)");
        // Two DDR5 SO-DIMMs, one slower: the bus runs at its speed.
        let dimm = |speed| smbios::Device {
            size: 16 << 30,
            kind: MemoryKind::Ddr5,
            speed: Some(speed),
            data_width: Some(64),
            soldered: false,
        };
        let mixed = Config::of(&[dimm(5600), dimm(4800)]).unwrap();
        assert_eq!(mixed.to_string(), "DDR5-4800, 128-bit (76.80 GB/s)");
        assert!(!mixed.soldered && !mixed.kind.is_low_power());
        let one_unknown = Config::of(&[
            dimm(5600),
            smbios::Device {
                data_width: None,
                ..dimm(5600)
            },
        ]);
        assert_eq!(one_unknown.and_then(|c| c.bus_width), None);
        assert_eq!(Config::of(&[]), None);
        // Four DIMMs: two per channel, or four channels; no width.
        let four = Config::of(&[dimm(3200); 4]).unwrap();
        assert_eq!((four.bus_width, four.speed), (None, Some(3200)));
        assert_eq!(four.to_string(), "DDR5-3200");
        assert_eq!(
            SystemMemory {
                total: 32 << 30,
                config: Some(x_elite)
            }
            .to_string(),
            "32 GiB LPDDR5X-8448, 128-bit (135.17 GB/s)"
        );
        assert_eq!(SystemMemory::sized(16 << 30).to_string(), "16 GiB");
    }
}
