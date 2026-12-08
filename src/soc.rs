//! Common `SoC`s and APUs: the GPU each carries and the memory it shares
//! with the CPU. What the OS can't tell about an integrated GPU (the bus
//! width, the fastest memory the chip takes) is here, by the ids or the
//! name its drivers report.
//!
//! The figures are the vendors' maximum configuration. A laptop may run
//! slower memory (DDR5 SO-DIMMs on an APU that also takes LPDDR5X), and a
//! binned chip a narrower bus: [`crate::ram::config`] reads what is
//! actually installed, where the firmware tells.
//!
//! Lookup ([`find`]): by vendor and device id first (PCI ids; Adreno chip
//! ids under Mesa's turnip, ACPI ids under Windows), then by the longest
//! name pattern found in the driver's device name (Apple, Arm, the
//! Snapdragon X2, whose ids aren't in the tables).

use std::fmt;

use crate::pci::{Vendor, acpi_device_id, vendor_id};
use crate::ram::{MemoryKind, bandwidth};

/// The memory a `SoC` takes at most.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySpec {
    pub kind: MemoryKind,
    /// MT/s.
    pub speed: u32,
    /// Data bits; more than one where bins of the chip differ (M3 Max:
    /// 384 or 512).
    pub bus_widths: &'static [u32],
    /// Socketed memory the chip takes instead, kind and MT/s (AMD and Intel
    /// laptop chips with SO-DIMMs).
    pub or: Option<(MemoryKind, u32)>,
}

impl MemorySpec {
    /// Peak bytes per second on the widest bus.
    #[must_use]
    pub fn bandwidth(&self) -> f64 {
        bandwidth(
            self.speed,
            self.bus_widths.iter().copied().max().unwrap_or(0),
        )
    }
}

impl fmt::Display for MemorySpec {
    /// `LPDDR5X-8448, 128-bit (135.17 GB/s)`, widths joined by `/`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{}, ", self.kind, self.speed)?;
        for (i, w) in self.bus_widths.iter().enumerate() {
            write!(f, "{}{w}", if i > 0 { "/" } else { "" })?;
        }
        write!(f, "-bit ({:.2} GB/s)", self.bandwidth() / 1e9)?;
        if let Some((kind, speed)) = self.or {
            write!(f, ", or {kind}-{speed}")?;
        }
        Ok(())
    }
}

/// Where a `SoC` goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Segment {
    Laptop,
    /// Laptops and desktops alike (Apple's Max and Ultra, Strix Halo), and
    /// AMD's socketed desktop chips (Raphael, Granite Ridge).
    Workstation,
    Handheld,
    Phone,
}

/// One `SoC` or APU family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Soc {
    /// The chip family as sold.
    pub name: &'static str,
    /// The GPU's vendor, as its drivers report it.
    pub vendor: Vendor,
    /// The GPU, as marketed.
    pub gpu: &'static str,
    /// Device ids its drivers report.
    pub device_ids: &'static [u32],
    /// Parts of the driver's device name that name the GPU, where the ids
    /// are shared or not known.
    pub names: &'static [&'static str],
    pub memory: MemorySpec,
    pub segment: Segment,
}

impl fmt::Display for Soc {
    /// `Snapdragon X Elite (Adreno X1-85), up to LPDDR5X-8448, ...`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}), up to {}", self.name, self.gpu, self.memory)
    }
}

const fn lp(kind: MemoryKind, speed: u32, bus_widths: &'static [u32]) -> MemorySpec {
    MemorySpec {
        kind,
        speed,
        bus_widths,
        or: None,
    }
}

/// Two DDR5 DIMM channels, socketed (AM5).
const fn ddr5(speed: u32) -> MemorySpec {
    MemorySpec {
        kind: MemoryKind::Ddr5,
        speed,
        bus_widths: &[128],
        or: None,
    }
}

const fn lp_or_ddr5(speed: u32, ddr5: u32) -> MemorySpec {
    MemorySpec {
        kind: MemoryKind::Lpddr5x,
        speed,
        bus_widths: &[128],
        or: Some((MemoryKind::Ddr5, ddr5)),
    }
}

const fn soc(
    name: &'static str,
    vendor: u32,
    gpu: &'static str,
    device_ids: &'static [u32],
    names: &'static [&'static str],
    memory: MemorySpec,
    segment: Segment,
) -> Soc {
    Soc {
        name,
        vendor: Vendor::from_pci(vendor),
        gpu,
        device_ids,
        names,
        memory,
        segment,
    }
}

use MemoryKind::{Lpddr4x, Lpddr5, Lpddr5t, Lpddr5x};
use Segment::{Handheld, Laptop, Phone, Workstation};
use vendor_id::{AMD, APPLE, ARM, INTEL, QUALCOMM};

/// The Adreno X1s' ACPI ids, as Windows reports them.
const X1_85_ACPI: u32 = acpi_device_id(*b"0C36");
const X1_45_ACPI: u32 = acpi_device_id(*b"0D17");

/// The catalogue.
pub static SOCS: &[Soc] = &[
    // Qualcomm, Windows on Arm. Ids: the ACPI id (Windows), the chip id
    // (turnip).
    soc(
        "Snapdragon X Elite, X Plus (10-core)",
        QUALCOMM,
        "Adreno X1-85",
        &[X1_85_ACPI, 0x4305_0C01],
        &["X1-85"],
        lp(Lpddr5x, 8448, &[128]),
        Laptop,
    ),
    soc(
        "Snapdragon X Plus (8-core), Snapdragon X",
        QUALCOMM,
        "Adreno X1-45",
        &[X1_45_ACPI, 0x4303_0C00],
        &["X1-45"],
        lp(Lpddr5x, 8448, &[128]),
        Laptop,
    ),
    soc(
        "Snapdragon X2 Elite, X2 Elite Extreme",
        QUALCOMM,
        "Adreno X2-90 / X2-85",
        &[],
        &["X2-90", "X2-85"],
        lp(Lpddr5x, 9523, &[128, 192]),
        Laptop,
    ),
    // Qualcomm, phones (turnip chip ids).
    soc(
        "Snapdragon 8 Gen 2",
        QUALCOMM,
        "Adreno 740",
        &[0x4305_0A01],
        &["Adreno (TM) 740", "Adreno 740"],
        lp(Lpddr5x, 8533, &[64]),
        Phone,
    ),
    soc(
        "Snapdragon 8 Gen 3",
        QUALCOMM,
        "Adreno 750",
        &[0x4305_1401],
        &["Adreno (TM) 750", "Adreno 750"],
        lp(Lpddr5x, 9600, &[64]),
        Phone,
    ),
    soc(
        "Snapdragon 8 Elite",
        QUALCOMM,
        "Adreno 830",
        &[0x4405_0001],
        &["Adreno (TM) 830", "Adreno 830"],
        lp(Lpddr5x, 10667, &[64]),
        Phone,
    ),
    // MediaTek: Arm's GPU, Arm's vendor id.
    soc(
        "MediaTek Dimensity 9300",
        ARM,
        "Immortalis-G720 MC12",
        &[],
        &["G720"],
        lp(Lpddr5t, 9600, &[64]),
        Phone,
    ),
    // Apple: by name (MoltenVK, KosmicKrisp, asahi all say "Apple M…").
    soc(
        "Apple M1",
        APPLE,
        "M1 GPU",
        &[],
        &["Apple M1"],
        lp(Lpddr4x, 4266, &[128]),
        Laptop,
    ),
    soc(
        "Apple M1 Pro",
        APPLE,
        "M1 Pro GPU",
        &[],
        &["Apple M1 Pro"],
        lp(Lpddr5, 6400, &[256]),
        Laptop,
    ),
    soc(
        "Apple M1 Max",
        APPLE,
        "M1 Max GPU",
        &[],
        &["Apple M1 Max"],
        lp(Lpddr5, 6400, &[512]),
        Workstation,
    ),
    soc(
        "Apple M1 Ultra",
        APPLE,
        "M1 Ultra GPU",
        &[],
        &["Apple M1 Ultra"],
        lp(Lpddr5, 6400, &[1024]),
        Workstation,
    ),
    soc(
        "Apple M2",
        APPLE,
        "M2 GPU",
        &[],
        &["Apple M2"],
        lp(Lpddr5, 6400, &[128]),
        Laptop,
    ),
    soc(
        "Apple M2 Pro",
        APPLE,
        "M2 Pro GPU",
        &[],
        &["Apple M2 Pro"],
        lp(Lpddr5, 6400, &[256]),
        Laptop,
    ),
    soc(
        "Apple M2 Max",
        APPLE,
        "M2 Max GPU",
        &[],
        &["Apple M2 Max"],
        lp(Lpddr5, 6400, &[512]),
        Workstation,
    ),
    soc(
        "Apple M2 Ultra",
        APPLE,
        "M2 Ultra GPU",
        &[],
        &["Apple M2 Ultra"],
        lp(Lpddr5, 6400, &[1024]),
        Workstation,
    ),
    soc(
        "Apple M3",
        APPLE,
        "M3 GPU",
        &[],
        &["Apple M3"],
        lp(Lpddr5, 6400, &[128]),
        Laptop,
    ),
    soc(
        "Apple M3 Pro",
        APPLE,
        "M3 Pro GPU",
        &[],
        &["Apple M3 Pro"],
        lp(Lpddr5, 6400, &[192]),
        Laptop,
    ),
    soc(
        "Apple M3 Max",
        APPLE,
        "M3 Max GPU",
        &[],
        &["Apple M3 Max"],
        lp(Lpddr5, 6400, &[384, 512]),
        Workstation,
    ),
    soc(
        "Apple M3 Ultra",
        APPLE,
        "M3 Ultra GPU",
        &[],
        &["Apple M3 Ultra"],
        lp(Lpddr5, 6400, &[1024]),
        Workstation,
    ),
    soc(
        "Apple M4",
        APPLE,
        "M4 GPU",
        &[],
        &["Apple M4"],
        lp(Lpddr5x, 7500, &[128]),
        Laptop,
    ),
    soc(
        "Apple M4 Pro",
        APPLE,
        "M4 Pro GPU",
        &[],
        &["Apple M4 Pro"],
        lp(Lpddr5x, 8533, &[256]),
        Laptop,
    ),
    soc(
        "Apple M4 Max",
        APPLE,
        "M4 Max GPU",
        &[],
        &["Apple M4 Max"],
        lp(Lpddr5x, 8533, &[384, 512]),
        Workstation,
    ),
    soc(
        "Apple M5",
        APPLE,
        "M5 GPU",
        &[],
        &["Apple M5"],
        lp(Lpddr5x, 9600, &[128]),
        Laptop,
    ),
    // AMD APUs (PCI ids; Windows names most of them "AMD Radeon(TM) Graphics").
    soc(
        "AMD Rembrandt (Ryzen 6000)",
        AMD,
        "Radeon 680M / 660M",
        &[0x1681],
        &["680M", "660M"],
        MemorySpec {
            kind: Lpddr5,
            speed: 6400,
            bus_widths: &[128],
            or: Some((MemoryKind::Ddr5, 4800)),
        },
        Laptop,
    ),
    soc(
        "AMD Van Gogh (Steam Deck)",
        AMD,
        "Van Gogh GPU",
        &[0x163F],
        &["VANGOGH"],
        lp(Lpddr5, 6400, &[128]),
        Handheld,
    ),
    soc(
        "AMD Phoenix, Hawk Point (Ryzen 7040, 8040)",
        AMD,
        "Radeon 780M / 760M / 740M",
        &[0x15BF, 0x15C8],
        &["780M", "760M", "740M"],
        lp_or_ddr5(7500, 5600),
        Laptop,
    ),
    soc(
        "AMD Strix Point (Ryzen AI 300)",
        AMD,
        "Radeon 890M / 880M",
        &[0x150E],
        &["890M", "880M"],
        lp_or_ddr5(7500, 5600),
        Laptop,
    ),
    // AM5 desktop chips: a 2 CU RDNA 2 GPU in the I/O die. Their device
    // names ("AMD Radeon Graphics", RADV's RAPHAEL_MENDOCINO, "610M") are
    // Mendocino's too, so by id only.
    soc(
        "AMD Raphael (Ryzen 7000 desktop)",
        AMD,
        "Radeon Graphics (2 CU)",
        &[0x164E],
        &[],
        ddr5(5200),
        Workstation,
    ),
    soc(
        "AMD Granite Ridge (Ryzen 9000 desktop)",
        AMD,
        "Radeon Graphics (2 CU)",
        &[0x13C0],
        &[],
        ddr5(5600),
        Workstation,
    ),
    soc(
        "AMD Strix Halo (Ryzen AI Max)",
        AMD,
        "Radeon 8060S / 8050S / 8040S",
        &[0x1586],
        &["8060S", "8050S", "8040S"],
        lp(Lpddr5x, 8000, &[256]),
        Workstation,
    ),
    // Intel.
    soc(
        "Intel Meteor Lake (Core Ultra 100)",
        INTEL,
        "Arc Graphics (Xe-LPG)",
        &[0x7D40, 0x7D45, 0x7D55, 0x7DD5],
        &[],
        lp_or_ddr5(7467, 5600),
        Laptop,
    ),
    soc(
        "Intel Arrow Lake H (Core Ultra 200H)",
        INTEL,
        "Arc 140T / 130T",
        &[0x7D51, 0x7DD1],
        &["140T", "130T"],
        lp_or_ddr5(8400, 6400),
        Laptop,
    ),
    soc(
        "Intel Lunar Lake (Core Ultra 200V)",
        INTEL,
        "Arc 140V / 130V",
        &[0x64A0, 0x6420],
        &["140V", "130V"],
        lp(Lpddr5x, 8533, &[128]),
        Laptop,
    ),
    soc(
        "Intel Panther Lake (Core Ultra series 3)",
        INTEL,
        "Arc B390 / B370",
        &[],
        &["B390", "B370"],
        lp_or_ddr5(9600, 7200),
        Laptop,
    ),
];

/// The `SoC` whose GPU reports these ids, or whose name holds one of its
/// patterns (the longest match wins, so "Apple M1 Pro" isn't an "Apple M1").
/// `vendor` is compared as a [`Vendor`]: Qualcomm's `"QCOM"` (DXGI) is
/// Qualcomm.
#[must_use]
pub fn find(vendor: u32, device: u32, name: Option<&str>) -> Option<&'static Soc> {
    let vendor = Vendor::from_pci(vendor);
    let of_vendor = || SOCS.iter().filter(move |s| s.vendor == vendor);
    if device != 0
        && let Some(soc) = of_vendor().find(|s| s.device_ids.contains(&device))
    {
        return Some(soc);
    }
    let name = name?;
    of_vendor()
        .filter_map(|s| {
            let longest = s
                .names
                .iter()
                .filter(|p| name.contains(**p))
                .map(|p| p.len())
                .max()?;
            Some((longest, s))
        })
        .max_by_key(|&(len, _)| len)
        .map(|(_, s)| s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socs_are_found_by_id() {
        let name = |v, d| find(v, d, None).map(|s| s.name);
        // The X1-85 under Windows (ACPI id, also with DXGI's vendor) and turnip.
        let x_elite = Some("Snapdragon X Elite, X Plus (10-core)");
        assert_eq!(name(0x5143, 0x3633_4330), x_elite);
        assert_eq!(name(0x4D4F_4351, 0x3633_4330), x_elite);
        assert_eq!(name(0x5143, 0x4305_0C01), x_elite);
        assert_eq!(name(0x1002, 0x1681), Some("AMD Rembrandt (Ryzen 6000)"));
        assert_eq!(name(0x1002, 0x1586), Some("AMD Strix Halo (Ryzen AI Max)"));
        // Desktop Ryzen: Zen 4 and Zen 5.
        assert_eq!(
            name(0x1002, 0x164E),
            Some("AMD Raphael (Ryzen 7000 desktop)")
        );
        assert_eq!(
            name(0x1002, 0x13C0),
            Some("AMD Granite Ridge (Ryzen 9000 desktop)")
        );
        assert_eq!(
            name(0x8086, 0x64A0),
            Some("Intel Lunar Lake (Core Ultra 200V)")
        );
        // A card isn't a SoC, nor is an id under another vendor.
        assert_eq!(name(0x8086, 0xE20B), None);
        assert_eq!(name(0x10DE, 0x1681), None);
    }

    #[test]
    fn socs_are_found_by_the_longest_name() {
        let name = |v, n| find(v, 0, Some(n)).map(|s| s.name);
        assert_eq!(name(0x106B, "Apple M1 Pro"), Some("Apple M1 Pro"));
        assert_eq!(name(0x106B, "Apple M1"), Some("Apple M1"));
        assert_eq!(name(0x106B, "Apple M4 Max (G16C)"), Some("Apple M4 Max"));
        assert_eq!(
            name(0x5143, "Qualcomm(R) Adreno(TM) X2-90 GPU"),
            Some("Snapdragon X2 Elite, X2 Elite Extreme")
        );
        assert_eq!(
            name(0x13B5, "Mali-G720-Immortalis MC12"),
            Some("MediaTek Dimensity 9300")
        );
        assert_eq!(
            name(0x1002, "AMD Radeon 890M Graphics (RADV GFX1150)"),
            Some("AMD Strix Point (Ryzen AI 300)")
        );
        // The vendor gates the name: an Intel "140V" isn't asked of AMD.
        assert_eq!(name(0x1002, "Intel(R) Arc(TM) 140V GPU (16GB)"), None);
        assert_eq!(name(0x106B, "AMD Radeon 890M"), None);
    }

    #[test]
    fn memory_specs_read_as_bandwidth() {
        let x = find(0x5143, 0x3633_4330, None).unwrap();
        assert_eq!(
            x.to_string(),
            "Snapdragon X Elite, X Plus (10-core) (Adreno X1-85), up to \
             LPDDR5X-8448, 128-bit (135.17 GB/s)"
        );
        let x2 = find(0x5143, 0, Some("Adreno X2-85")).unwrap();
        assert_eq!(
            x2.memory.to_string(),
            "LPDDR5X-9523, 128/192-bit (228.55 GB/s)"
        );
        let strix = find(0x1002, 0x150E, None).unwrap();
        assert_eq!(
            strix.memory.to_string(),
            "LPDDR5X-7500, 128-bit (120.00 GB/s), or DDR5-5600"
        );
        let m4_max = find(0x106B, 0, Some("Apple M4 Max")).unwrap();
        assert!((m4_max.memory.bandwidth() / 1e9 - 546.1).abs() < 0.1);
    }

    #[test]
    fn the_catalogue_is_consistent() {
        for s in SOCS {
            assert!(!s.memory.bus_widths.is_empty(), "{}", s.name);
            assert!(
                !(s.device_ids.is_empty() && s.names.is_empty()),
                "{}",
                s.name
            );
            // Soldered low-power memory, socketed only as the alternative;
            // AM5's desktop chips take DIMMs alone.
            assert!(
                s.memory.kind.is_low_power() || s.memory.or.is_none(),
                "{}",
                s.name
            );
            // An id names one SoC only.
            for &id in s.device_ids {
                let same = SOCS
                    .iter()
                    .filter(|o| o.vendor == s.vendor && o.device_ids.contains(&id));
                assert_eq!(same.count(), 1, "{} {id:#x}", s.name);
            }
            // The ids land in a known architecture.
            for &id in s.device_ids {
                let gpu = crate::pci::Gpu::from_pci(s.vendor.id(), id);
                assert_ne!(
                    gpu.architecture,
                    crate::pci::Architecture::Unknown,
                    "{} {id:#x}",
                    s.name
                );
            }
        }
    }
}
