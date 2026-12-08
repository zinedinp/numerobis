//! A card's PCI side: its BARs, the aperture through which the CPU reaches
//! VRAM, resizable BAR, and the PCIe link in the slot. What a GPU that
//! shares system RAM does instead is in [`super::shared`]; the [`Gpu`]
//! methods in `bar.rs` pick between the two.

use std::fmt;

use super::Gpu;
use crate::pci::bytes;

/// The aperture of a discrete GPU without resizable BAR.
pub const LEGACY_APERTURE: u64 = 256 << 20;
const FOUR_GIB: u64 = 1 << 32;

/// One memory BAR (Windows: one assigned memory range).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bar {
    /// The BAR number (Linux); Windows lists ranges without it.
    pub index: Option<u8>,
    pub base: u64,
    pub size: u64,
    /// Linux only.
    pub prefetchable: Option<bool>,
    /// A 64-bit BAR (Linux; on Windows known when it lies above 4 GiB).
    pub is_64bit: Option<bool>,
    /// Sizes the resizable-BAR capability allows for it (Linux
    /// `resource<N>_resize`): empty when it is not resizable or the OS
    /// doesn't tell.
    pub resizable: Vec<u64>,
}

impl Bar {
    /// One past the last byte.
    #[must_use]
    pub fn end(&self) -> u64 {
        self.base.saturating_add(self.size)
    }

    /// Mapped above 4 GiB, which takes "Above 4G Decoding" in the firmware.
    #[must_use]
    pub fn above_4g(&self) -> bool {
        self.end() > FOUR_GIB
    }
}

/// A PCIe link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Link {
    /// PCIe generation, 1 (2.5 GT/s) to 6 (64 GT/s).
    pub generation: u8,
    /// Lanes.
    pub width: u8,
}

impl Link {
    /// Transfers per second per lane, in GT/s.
    #[must_use]
    pub fn gts(self) -> f64 {
        match self.generation {
            1 => 2.5,
            2 => 5.0,
            3 => 8.0,
            4 => 16.0,
            5 => 32.0,
            _ => 64.0,
        }
    }

    /// Usable bytes per second in each direction, after the line code
    /// (8b/10b up to Gen 2, 128b/130b for Gen 3 to 5, 242/256 FLITs in Gen 6).
    #[must_use]
    pub fn bandwidth(self) -> f64 {
        let code = match self.generation {
            1 | 2 => 8.0 / 10.0,
            3..=5 => 128.0 / 130.0,
            _ => 242.0 / 256.0,
        };
        self.gts() * 1e9 * code / 8.0 * f64::from(self.width)
    }

    /// From the PCIe Link Status speed code (1 = 2.5 GT/s ...) and width, as
    /// Windows reports them. `None` for codes outside the spec.
    #[must_use]
    pub fn from_codes(speed: u32, width: u32) -> Option<Self> {
        let generation = u8::try_from(speed).ok().filter(|g| (1..=6).contains(g))?;
        let width = u8::try_from(width).ok().filter(|&w| w > 0)?;
        Some(Self { generation, width })
    }

    /// From sysfs: `current_link_speed` (`16.0 GT/s PCIe`, `8 GT/s`) and
    /// `current_link_width` (`16`).
    #[must_use]
    pub fn from_sysfs(speed: &str, width: &str) -> Option<Self> {
        let gts: f64 = speed.split_whitespace().next()?.parse().ok()?;
        let generation = [2.5, 5.0, 8.0, 16.0, 32.0, 64.0]
            .iter()
            .position(|&g| (g - gts).abs() < 0.01)?;
        let width = width.trim().parse::<u8>().ok().filter(|&w| w > 0)?;
        Some(Self {
            generation: u8::try_from(generation + 1).ok()?,
            width,
        })
    }
}

impl fmt::Display for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PCIe {}.0 x{} ({:.2} GB/s)",
            self.generation,
            self.width,
            self.bandwidth() / 1e9
        )
    }
}

/// The resizable-BAR state in one word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizableBar {
    /// The CPU sees all of VRAM (resizable BAR on, or a BAR that large
    /// anyway).
    Active,
    /// The card can, but the aperture is smaller than VRAM: turn on "Above
    /// 4G Decoding" and "Resizable BAR" in the firmware. `max` is the
    /// largest size the card offers.
    Inactive { max: u64 },
    /// The card has no resizable-BAR capability: its config space says so
    /// (Linux), or its architecture has none (NVIDIA before Ampere).
    NotCapable,
    /// The aperture is small and the OS does not say whether the card could
    /// do more (Windows).
    Unknown,
    /// The OS doesn't show this process the ranges at all
    /// ([`Gpu::ranges_hidden`]).
    Hidden,
    /// An integrated or `SoC` GPU: no aperture to resize, the CPU reaches
    /// its memory directly ([`Gpu::shares_system_ram`]).
    Integrated,
}

impl fmt::Display for ResizableBar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Active => f.write_str("active"),
            Self::Inactive { max } => write!(f, "capable up to {}, not active", bytes(max)),
            Self::NotCapable => f.write_str("not capable"),
            Self::Unknown => f.write_str("unknown (small aperture; the OS doesn't say why)"),
            Self::Hidden => f.write_str("unknown (the OS hides the ranges from a 32-bit process)"),
            Self::Integrated => f.write_str("not applicable (integrated GPU)"),
        }
    }
}

/// Linux `resource`: one `start end flags` line per resource, BARs 0 to 5
/// first. Memory BARs only.
#[must_use]
pub fn parse_resource(text: &str) -> Vec<Bar> {
    const IORESOURCE_MEM: u64 = 0x200;
    const IORESOURCE_PREFETCH: u64 = 0x2000;
    const IORESOURCE_MEM_64: u64 = 0x0010_0000;
    let hex = |v: &str| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok();
    text.lines()
        .take(6)
        .enumerate()
        .filter_map(|(i, line)| {
            let mut f = line.split_whitespace().map(hex);
            let (start, end, flags) = (f.next()??, f.next()??, f.next()??);
            (flags & IORESOURCE_MEM != 0 && end > start).then(|| Bar {
                index: u8::try_from(i).ok(),
                base: start,
                // `end > start`, so only `0..=u64::MAX` could overflow the `+ 1`.
                size: (end - start).saturating_add(1),
                prefetchable: Some(flags & IORESOURCE_PREFETCH != 0),
                is_64bit: Some(flags & IORESOURCE_MEM_64 != 0),
                resizable: Vec::new(),
            })
        })
        .collect()
}

/// Linux `resource<N>_resize`: a hex mask, bit `n` for a size of 1 MiB << n.
#[must_use]
pub fn parse_resize_mask(text: &str) -> Vec<u64> {
    let Ok(mask) = u64::from_str_radix(text.trim().trim_start_matches("0x"), 16) else {
        return Vec::new();
    };
    (0..44)
        .filter(|bit| mask & (1 << bit) != 0)
        .map(|bit| (1u64 << 20) << bit)
        .collect()
}

impl Gpu {
    /// The BAR that maps VRAM: the largest memory range.
    #[must_use]
    pub fn aperture(&self) -> Option<&Bar> {
        self.bars.iter().max_by_key(|b| b.size)
    }

    /// Whether the aperture lies above 4 GiB ("Above 4G Decoding" is on).
    #[must_use]
    pub fn above_4g(&self) -> Option<bool> {
        self.aperture().map(Bar::above_4g)
    }

    /// Whether the card can resize its aperture: known on Linux; `None` on
    /// Windows, which doesn't tell. Other BARs (registers, a second window)
    /// may be resizable too, which doesn't count.
    #[must_use]
    pub fn resizable_bar_capable(&self) -> Option<bool> {
        let bar = self.aperture()?;
        bar.index?;
        Some(!bar.resizable.is_empty())
    }

    /// The aperture's size.
    pub(super) fn card_cpu_visible(&self) -> Option<u64> {
        self.aperture().map(|b| b.size)
    }

    /// The aperture covers VRAM; without a known VRAM size, an aperture
    /// beyond the legacy 256 MiB counts.
    pub(super) fn card_full_access(&self) -> Option<bool> {
        let visible = self.card_cpu_visible()?;
        Some(match self.vram {
            Some(vram) => visible >= vram,
            None => visible > LEGACY_APERTURE,
        })
    }

    /// The resizable-BAR state of a card.
    pub(super) fn card_resizable_bar(&self) -> ResizableBar {
        if self.card_full_access() == Some(true) {
            return ResizableBar::Active;
        }
        let capable = self
            .resizable_bar_capable()
            .or_else(|| self.ids.architecture.resizable_bar());
        match capable {
            Some(true) => ResizableBar::Inactive {
                max: self
                    .aperture()
                    .and_then(|b| b.resizable.iter().copied().max())
                    .unwrap_or(0),
            },
            Some(false) => ResizableBar::NotCapable,
            None => ResizableBar::Unknown,
        }
    }

    /// The link line: the slot's, or why there is none.
    pub(super) fn fmt_card_link(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.link, self.max_link) {
            // NVIDIA and AMD lower the speed while the GPU idles (Gen 2 at P5 on an
            // RTX 3080), so a slower read with every lane is no slot problem.
            (Some(l), Some(m)) if l.width == m.width && l.generation < m.generation => write!(
                f,
                "  link: {m}, at PCIe {}.0 when read (GPUs lower it while idle)",
                l.generation
            )?,
            (Some(l), Some(m)) if l != m => write!(f, "  link: {l}, can train to {m}")?,
            (Some(l), _) => write!(f, "  link: {l}")?,
            (None, _) if self.behind_switch => {
                write!(
                    f,
                    "  link: behind the on-board switch, not reported by the OS"
                )?;
                if let Some(own) = self.own_link {
                    write!(f, " (GPU-internal {own})")?;
                }
            }
            (None, _) => write!(f, "  link: not reported")?,
        }
        if self.behind_switch && self.link.is_some() {
            write!(f, " (on-board switch)")?;
        }
        Ok(())
    }

    /// The memory line: VRAM and the aperture.
    pub(super) fn fmt_card_memory(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vram = self.vram.map_or_else(|| "unknown".into(), bytes);
        match self.aperture() {
            Some(bar) => write!(
                f,
                "  VRAM {vram}, CPU-visible {} at {:#x} ({} 4 GiB)",
                bytes(bar.size),
                bar.base,
                if bar.above_4g() { "above" } else { "below" }
            ),
            None if self.ranges_hidden => write!(
                f,
                "  VRAM {vram}, memory BARs hidden from this process (32-bit under WOW64)"
            ),
            None => write!(f, "  VRAM {vram}, no memory BAR reported"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{bar, gpu};
    use super::*;

    #[test]
    fn sysfs_resources_become_memory_bars() {
        // An NVIDIA card with resizable BAR: 16 MiB registers, 16 GiB VRAM
        // aperture above 4 GiB, 32 MiB, an I/O BAR, the ROM.
        let text = "\
0x00000000a1000000 0x00000000a1ffffff 0x0000000000040200
0x0000006000000000 0x00000063ffffffff 0x000000000014220c
0x0000000000000000 0x0000000000000000 0x0000000000000000
0x0000006400000000 0x0000006401ffffff 0x000000000014220c
0x0000000000000000 0x0000000000000000 0x0000000000000000
0x0000000000003000 0x000000000000307f 0x0000000000040101
0x00000000a2000000 0x00000000a207ffff 0x0000000000046200
";
        let bars = parse_resource(text);
        assert_eq!(bars.len(), 3);
        assert_eq!((bars[1].index, bars[1].size), (Some(1), 16 << 30));
        assert_eq!(bars[1].prefetchable, Some(true));
        assert_eq!(bars[1].is_64bit, Some(true));
        assert!(bars[1].above_4g() && !bars[0].above_4g());
    }

    #[test]
    fn resize_masks_list_sizes() {
        // Bits 8 to 14: 256 MiB to 16 GiB.
        let sizes = parse_resize_mask("0000000000007f00\n");
        assert_eq!(sizes.first(), Some(&(256 << 20)));
        assert_eq!(sizes.last(), Some(&(16 << 30)));
        assert_eq!(parse_resize_mask("garbage"), Vec::<u64>::new());
    }

    #[test]
    fn links_parse_and_count_bandwidth() {
        let gen4 = Link::from_sysfs("16.0 GT/s PCIe\n", "16\n").unwrap();
        assert_eq!((gen4.generation, gen4.width), (4, 16));
        assert_eq!(
            Link::from_sysfs("8 GT/s", "4"),
            Some(Link {
                generation: 3,
                width: 4
            })
        );
        assert_eq!(Link::from_sysfs("Unknown", "0"), None);
        assert_eq!(
            Link::from_codes(4, 8),
            Some(Link {
                generation: 4,
                width: 8
            })
        );
        assert_eq!(Link::from_codes(9, 8), None);
        assert_eq!(gen4.to_string(), "PCIe 4.0 x16 (31.51 GB/s)");
        let gen1 = Link::from_codes(1, 1).unwrap();
        assert!((gen1.bandwidth() - 250e6).abs() < 1.0);
    }

    #[test]
    fn the_aperture_decides_the_resizable_bar_state() {
        let vram = 12 << 30;
        let regs = bar(None, 0xF600_0000, 16 << 20, vec![]);
        // Windows, resizable BAR on: a 16 GiB range high up.
        let on = gpu(
            vec![regs.clone(), bar(None, 0x40_0000_0000, 16 << 30, vec![])],
            Some(vram),
        );
        assert_eq!(on.resizable_bar(), ResizableBar::Active);
        assert_eq!(
            (on.cpu_visible(), on.above_4g()),
            (Some(16 << 30), Some(true))
        );
        assert_eq!(on.resizable_bar_capable(), None);
        assert_eq!(
            on.to_string(),
            "Intel(R) Arc(TM) B580 Graphics [8086:e20b] Intel Xe2-HPG at 0000:03:00.0\n  \
             link: PCIe 4.0 x8 (15.75 GB/s) (on-board switch)\n  \
             VRAM 12 GiB, CPU-visible 16 GiB at 0x4000000000 (above 4 GiB)\n  \
             resizable BAR: active"
        );
        // Windows, off: 256 MiB below 4 GiB, and no word on the capability.
        let off = gpu(
            vec![regs, bar(None, 0xE000_0000, 256 << 20, vec![])],
            Some(vram),
        );
        assert_eq!(off.resizable_bar(), ResizableBar::Unknown);
        // The same on NVIDIA: Turing (RTX 2070 SUPER) has none, Ampere
        // (RTX 3080) may, its firmware decides.
        let nvidia = |device| Gpu {
            ids: crate::pci::Gpu::from_pci(0x10DE, device),
            ..off.clone()
        };
        assert_eq!(nvidia(0x1E84).resizable_bar(), ResizableBar::NotCapable);
        assert_eq!(nvidia(0x2206).resizable_bar(), ResizableBar::Unknown);
        let hidden = Gpu {
            ranges_hidden: true,
            ..gpu(Vec::new(), Some(12 << 30))
        };
        assert_eq!(hidden.resizable_bar(), ResizableBar::Hidden);
        assert!(hidden.to_string().contains("hidden from this process"));
        assert_eq!(off.above_4g(), Some(false));
        // Linux, capable but off.
        let sizes = parse_resize_mask("7f00");
        let linux = gpu(
            vec![bar(Some(2), 0xE000_0000, 256 << 20, sizes)],
            Some(vram),
        );
        assert_eq!(
            linux.resizable_bar(),
            ResizableBar::Inactive { max: 16 << 30 }
        );
        // Linux, not capable.
        let old = gpu(
            vec![bar(Some(1), 0xE000_0000, 256 << 20, vec![])],
            Some(vram),
        );
        assert_eq!(old.resizable_bar(), ResizableBar::NotCapable);
        // Only the aperture's sizes count, wherever it sits and whatever
        // else is resizable: NVIDIA (VRAM at BAR 1, registers at 0 and a
        // 32 MiB window at 3 resizable too, as on an RTX 3080), AMD (VRAM at
        // 0, doorbells at 2), Intel Arc (registers at 0, VRAM at 2).
        let mib = 1 << 20;
        let shapes = [
            (1, &[(0, 16 * mib, "10"), (3, 32 * mib, "20")][..]),
            (0, &[(2, 2 * mib, "2"), (5, mib, "")]),
            (2, &[(0, 16 * mib, "10")]),
        ];
        let sysfs = |i: u8, size, mask| {
            let base = 0xF0_0000_0000 + (u64::from(i) << 36);
            bar(Some(i), base, size, parse_resize_mask(mask))
        };
        for (at, others) in shapes {
            let card = |aperture, mask| {
                let mut bars = vec![sysfs(at, aperture, mask)];
                bars.extend(others.iter().map(|&(i, size, mask)| sysfs(i, size, mask)));
                gpu(bars, Some(10 << 30))
            };
            let fixed = card(256 * mib, "");
            assert_eq!(fixed.resizable_bar_capable(), Some(false), "BAR {at}");
            assert_eq!(fixed.resizable_bar(), ResizableBar::NotCapable, "BAR {at}");
            assert_eq!(
                card(256 * mib, "7fc0").resizable_bar(),
                ResizableBar::Inactive { max: 16 << 30 },
                "BAR {at}"
            );
            assert_eq!(card(16 << 30, "7fc0").resizable_bar(), ResizableBar::Active);
        }
        // VRAM unknown: a large aperture still counts.
        let unknown = gpu(vec![bar(None, 0x40_0000_0000, 8 << 30, vec![])], None);
        assert_eq!(unknown.full_access(), Some(true));
    }

    #[test]
    fn behind_a_switch_without_a_slot_link_the_internal_one_is_named() {
        let windows = Gpu {
            link: None,
            max_link: None,
            ..gpu(vec![], Some(12 << 30))
        };
        let shown = windows.to_string();
        assert!(
            shown.contains(
                "link: behind the on-board switch, not reported by the OS \
                 (GPU-internal PCIe 1.0 x1 (0.25 GB/s))\n"
            ),
            "{shown}"
        );
    }
}
