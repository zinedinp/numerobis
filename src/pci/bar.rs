//! A GPU's PCI side: its BARs (how much VRAM the CPU can map, and whether
//! that window sits above 4 GiB), the resizable-BAR capability, and the PCIe
//! link. Read from the OS, without a driver API.
//!
//! - **Linux**: sysfs (`/sys/bus/pci/devices/*`): `resource`,
//!   `resource<N>_resize`, `current_link_*` / `max_link_*`, `amdgpu`'s
//!   `mem_info_vram_total` / `mem_info_vis_vram_total` /
//!   `mem_info_gtt_total`, the driver's `/sys/module/<driver>/version`, the
//!   model name from `/proc/driver/nvidia/gpus/<address>/information`. Run
//!   on an AMD Radeon 680M (integrated, amdgpu) and an RTX 3080 (`nvidia`).
//! - **Windows**: the configuration manager (`cfgmgr32`): the memory ranges
//!   the OS assigned, `DEVPKEY_PciDevice_*Link*`, and the VRAM size from the
//!   display driver's registry key. Run on an Intel Arc B580.
//!
//! Cards with a PCIe switch on board (Intel Arc, recent AMD) show a x1 link
//! on the GPU itself; [`Gpu::link`] is the switch's upstream link, the one in
//! the slot.
//!
//! Where the GPU sits is its [`Placement`], and everything below that
//! talks about memory or the link asks it first:
//!
//! - [`Placement::Integrated`] (Intel iGPUs, AMD APUs) has BARs and a link
//!   too, but neither means what it does on a card: its "VRAM" is a
//!   carve-out of system RAM the CPU reaches directly, and the link is
//!   internal to the `SoC`. It reports [`ResizableBar::Integrated`] and all
//!   of that carve-out as CPU-visible.
//! - [`Placement::Soc`] (Qualcomm's Adreno, Arm's Mali, Apple's AGX,
//!   Imagination's `PowerVR`) is no PCI device at all: Windows lists it under
//!   the `ACPI` enumerator, Linux on the platform bus with its device tree
//!   node (`/sys/bus/platform/devices/*/of_node/compatible`). It has no BARs
//!   and no link, and shares system RAM with the CPU.
//!
//! Both share the machine's RAM, whose size the scan records in
//! [`Gpu::system_ram`] (from [`crate::ram`]).
//!
//! The code is split by that line: [`card`] holds the BARs, the link and
//! resizable BAR of a card; [`shared`] what is different about GPUs that
//! share system RAM, and how they are found; `linux` and `windows` read
//! the OS. This file holds the [`Gpu`] both describe and the dispatch
//! between them, down to the [`UploadPath`] a backend takes.
//!
//! Vulkan tells the CPU-visible VRAM from its side with
//! `vulkan::Memory` (and DirectX with
//! `directx::modern::VideoMemory`). Where the OS doesn't count VRAM
//! (Linux drivers but `amdgpu`; NVIDIA's shows it to root only),
//! [`Gpu::with_vram`] takes Vulkan's count.

use std::fmt;
use std::io;
use std::sync::OnceLock;

use super::{PciAddress, Vendor};
use crate::platform::{Status, Support};
use crate::ram::SystemMemory;

pub mod card;
mod driver;
#[cfg(target_os = "linux")]
mod linux;
pub mod shared;
#[cfg(windows)]
mod windows;

pub use card::{Bar, LEGACY_APERTURE, Link, ResizableBar, parse_resize_mask, parse_resource};
pub use driver::{Date, Driver};
pub use shared::{
    in_virtual_machine, is_root_bus, parse_acpi_instance, parse_adreno_compatible,
    parse_soc_compatible, placement_by, root_complex,
};

/// Where this was run: Windows (Intel Arc B580), Linux (AMD Radeon 680M,
/// integrated).
pub const SUPPORT: Support = Support::new(Status::Tested, Status::Tested);

/// Where a GPU sits, and so what its BARs, link and VRAM mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Placement {
    /// A card (or a laptop's soldered-down equivalent): its own VRAM behind
    /// a BAR, a link in a slot.
    Discrete,
    /// A PCI function in the CPU package (Intel iGPU, AMD APU): BARs and a
    /// link exist, but its memory is a carve-out of system RAM.
    Integrated,
    /// A device of the `SoC` itself, not on PCI: no BARs, no link, system
    /// RAM shared with the CPU.
    Soc,
}

impl Placement {
    /// Whether the GPU uses system RAM rather than VRAM of its own.
    #[must_use]
    pub const fn shares_system_ram(self) -> bool {
        matches!(self, Self::Integrated | Self::Soc)
    }
}

impl fmt::Display for Placement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
            Self::Soc => "SoC",
        })
    }
}

/// One display-class PCI device, or the `SoC`'s own GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct Gpu {
    /// Vendor and architecture by the PCI ids (a [`Placement::Soc`] GPU's
    /// in the form its Vulkan driver reports them; device 0 where the OS
    /// doesn't tell the chip).
    pub ids: super::Gpu,
    pub address: Option<PciAddress>,
    /// Where the GPU sits, where the OS tells ([`placement_by`]); `None`
    /// for a PCI device nothing gives away (an AMD or NVIDIA GPU without
    /// `amdgpu`'s counters, on a root port or a VM's root bus; virtio-gpu).
    /// `vulkan::DeviceInfo::device_type` knows it from the driver.
    pub placement: Option<Placement>,
    /// The device description (Windows), the model name (Linux `nvidia`).
    pub name: Option<String>,
    pub bars: Vec<Bar>,
    /// The link in the slot: the GPU's own, or its on-board switch's
    /// upstream link. Windows reports links on endpoints only, so behind a
    /// switch it stays `None` there.
    pub link: Option<Link>,
    /// The fastest that slot link could train to.
    pub max_link: Option<Link>,
    /// Whether the GPU sits behind a PCIe switch of its own vendor on the
    /// card (Intel Arc, recent AMD).
    pub behind_switch: bool,
    /// The link the GPU itself reports: behind a switch an internal one
    /// (often x1), which says nothing about the slot.
    pub own_link: Option<Link>,
    /// VRAM in bytes, where the OS tells (Windows: the display driver's
    /// registry key; Linux: `amdgpu` only). [`with_vram`](Self::with_vram)
    /// sets it from `vulkan::Memory::vram` otherwise. On an integrated GPU
    /// the carve-out of system RAM.
    pub vram: Option<u64>,
    /// The VRAM the CPU can reach as the driver counts it (Linux `amdgpu`
    /// `mem_info_vis_vram_total`): the aperture on a card, all of
    /// [`vram`](Self::vram) on an integrated GPU.
    pub vis_vram: Option<u64>,
    /// System memory the GPU maps through its page tables (Linux `amdgpu`
    /// `mem_info_gtt_total`). On an integrated GPU most of what it can use.
    pub gtt: Option<u64>,
    /// The machine's RAM, which the GPU shares with the CPU: set by the
    /// scan for an integrated or `SoC` GPU, `None` for a card.
    pub system_ram: Option<SystemMemory>,
    /// The driver bound to it, as far as the OS tells without a graphics API.
    pub driver: Driver,
    /// The OS keeps the assigned memory ranges from this process, so
    /// [`bars`](Self::bars) is empty without saying anything about the
    /// card: a 32-bit process on 64-bit Windows, where the configuration
    /// manager's resource calls return `CR_CALL_NOT_IMPLEMENTED` under
    /// WOW64. Run 64-bit to read them.
    pub ranges_hidden: bool,
}

/// How data best gets from the CPU into GPU memory on this GPU: the branch a
/// backend takes once, at startup, from the scan (one binary for every
/// machine, no build-time switch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UploadPath {
    /// The GPU shares system RAM: map the buffer and write in place, no
    /// copy (integrated and `SoC` GPUs).
    ZeroCopy,
    /// A card whose VRAM the CPU sees whole (resizable BAR active): write
    /// straight into device-local memory, write-combined, no staging copy.
    DirectVram,
    /// A card with a small or unknown aperture: write to host memory and
    /// let the GPU copy it over.
    Staging,
}

impl fmt::Display for UploadPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroCopy => "zero-copy (shared system RAM)",
            Self::DirectVram => "direct to VRAM through the BAR",
            Self::Staging => "staging copy",
        })
    }
}

impl Gpu {
    /// A [`Placement::Soc`] GPU: without BARs or link.
    #[must_use]
    pub fn soc(ids: super::Gpu, name: Option<String>, vram: Option<u64>) -> Self {
        Self {
            ids,
            address: None,
            placement: Some(Placement::Soc),
            name,
            bars: Vec::new(),
            link: None,
            max_link: None,
            behind_switch: false,
            own_link: None,
            vram,
            vis_vram: None,
            gtt: None,
            system_ram: None,
            driver: Driver::default(),
            ranges_hidden: false,
        }
    }

    /// A copy with [`vram`](Self::vram) from a graphics API
    /// (`vulkan::Memory::vram`) where the OS didn't count it. The OS's
    /// count stays; so does an unknown carve-out on a GPU that shares
    /// system RAM, whose API heap is the shared pool. 0 (no device-local
    /// heap) changes nothing.
    #[must_use]
    pub fn with_vram(&self, vram: u64) -> Self {
        let mut gpu = self.clone();
        if gpu.vram.is_none() && vram > 0 && !gpu.shares_system_ram() {
            gpu.vram = Some(vram);
        }
        gpu
    }

    /// Bytes of GPU memory the CPU can map: the aperture on a card
    /// ([`card`]); on an integrated or `SoC` GPU, which bypasses any BAR,
    /// the carve-out or all of system RAM ([`shared`]).
    #[must_use]
    pub fn cpu_visible(&self) -> Option<u64> {
        if self.shares_system_ram() {
            self.shared_cpu_visible()
        } else {
            self.card_cpu_visible()
        }
    }

    /// Whether the CPU sees all of the GPU's memory: always on a GPU that
    /// shares system RAM; on a card, as [`card`] counts it.
    #[must_use]
    pub fn full_access(&self) -> Option<bool> {
        if self.shares_system_ram() {
            Some(true)
        } else {
            self.card_full_access()
        }
    }

    /// The resizable-BAR state.
    #[must_use]
    pub fn resizable_bar(&self) -> ResizableBar {
        if self.ranges_hidden && self.bars.is_empty() {
            ResizableBar::Hidden
        } else if self.shares_system_ram() {
            ResizableBar::Integrated
        } else {
            self.card_resizable_bar()
        }
    }

    /// How uploads should go ([`UploadPath`]). A card of unknown placement
    /// counts as a card.
    #[must_use]
    pub fn upload_path(&self) -> UploadPath {
        if self.shares_system_ram() {
            UploadPath::ZeroCopy
        } else if self.full_access() == Some(true) {
            UploadPath::DirectVram
        } else {
            UploadPath::Staging
        }
    }

    /// Name, ids, architecture, and where it sits. Without a name the
    /// vendor leads, once.
    fn fmt_header(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vendor = self.ids.vendor.name().unwrap_or("unknown vendor");
        let arch = self.ids.architecture.name();
        let ids = format!("[{:04x}:{:04x}]", self.ids.vendor.id(), self.ids.device);
        match (&self.name, arch) {
            (Some(name), Some(arch)) => write!(f, "{name} {ids} {vendor} {arch}")?,
            (Some(name), None) => write!(f, "{name} {ids}")?,
            (None, Some(arch)) => write!(f, "{vendor} {arch} {ids}")?,
            (None, None) => write!(f, "{vendor} {ids}")?,
        }
        if let Some(at) = self.address {
            write!(f, " at {at}")?;
        }
        match self.placement {
            Some(Placement::Soc) => {
                if let Some(id) = super::acpi_device_chars(self.ids.device) {
                    write!(f, " (ACPI {})", String::from_utf8_lossy(&id))?;
                }
                write!(f, " on the SoC")
            }
            Some(Placement::Integrated) => write!(f, ", integrated"),
            Some(Placement::Discrete) | None => Ok(()),
        }
    }
}

impl fmt::Display for Gpu {
    /// Multi-line: name and ids, link, memory (and, sharing system RAM, its
    /// kind and the `SoC`), resizable BAR.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_header(f)?;
        writeln!(f)?;
        if self.shares_system_ram() {
            self.fmt_shared_link(f)?;
            writeln!(f)?;
            self.fmt_shared_memory(f)?;
        } else {
            self.fmt_card_link(f)?;
            writeln!(f)?;
            self.fmt_card_memory(f)?;
        }
        writeln!(f)?;
        write!(f, "  resizable BAR: {}", self.resizable_bar())
    }
}

static SCANNED: OnceLock<Vec<Gpu>> = OnceLock::new();

/// Every display-class PCI device (base class 0x03), by address, then the
/// `SoC`'s own GPUs ([`Placement::Soc`]). Read from
/// the OS on the first call and kept for the process (like miraculix's
/// `detect_features`): BARs and links only change with a reboot, a firmware
/// setting or a hot plug. A failed read isn't kept, the next call tries
/// again. [`scan_fresh`] always reads; [`warm_up`] fills it at startup.
///
/// # Errors
///
/// As [`scan_fresh`].
pub fn scan() -> io::Result<&'static [Gpu]> {
    if let Some(gpus) = SCANNED.get() {
        return Ok(gpus);
    }
    let gpus = scan_fresh()?;
    Ok(SCANNED.get_or_init(|| gpus))
}

/// Optional: [`scan`] at startup, so the first use later doesn't pay for
/// it. An error is left for that use to see.
pub fn warm_up() {
    let _ = scan();
}

/// The scanned device at `address`, or else the first one with these ids
/// (two identical cards without an address are told apart by order only),
/// or else the `SoC` GPU of that vendor whose chip the OS didn't name.
/// The vendor is compared as a [`Vendor`], so Qualcomm's ACPI-style id
/// (`"QCOM"`, from DXGI) finds the Adreno too. `vulkan::DeviceInfo::bar`
/// asks with a Vulkan device's ids, `directx::modern` with DXGI's.
#[must_use]
pub fn find(vendor: u32, device: u32, address: Option<PciAddress>) -> Option<&'static Gpu> {
    find_in(scan().ok()?, vendor, device, address)
}

fn find_in(gpus: &[Gpu], vendor: u32, device: u32, address: Option<PciAddress>) -> Option<&Gpu> {
    let vendor = Vendor::from_pci(vendor);
    let soc = |g: &&Gpu| g.placement == Some(Placement::Soc) && g.ids.vendor == vendor;
    address
        .and_then(|a| gpus.iter().find(|g| g.address == Some(a)))
        .or_else(|| {
            gpus.iter()
                .find(|g| g.ids.vendor == vendor && g.ids.device == device)
        })
        .or_else(|| gpus.iter().filter(soc).find(|g| g.ids.device == 0))
}

/// What the OS reports now, without the cache.
///
/// # Errors
///
/// When the OS's device list can't be read (sysfs missing, configuration
/// manager failing); [`io::ErrorKind::Unsupported`] on other systems.
pub fn scan_fresh() -> io::Result<Vec<Gpu>> {
    let mut gpus = scan_os()?;
    shared::share_system_ram(&mut gpus, crate::ram::system());
    Ok(gpus)
}

fn scan_os() -> io::Result<Vec<Gpu>> {
    #[cfg(target_os = "linux")]
    return linux::scan();
    #[cfg(windows)]
    return windows::scan();
    #[cfg(not(any(target_os = "linux", windows)))]
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "pci::bar reads sysfs (Linux) or cfgmgr32 (Windows)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn gpu(bars: Vec<Bar>, vram: Option<u64>) -> Gpu {
        Gpu {
            ids: crate::pci::Gpu::from_pci(0x8086, 0xE20B),
            address: "0000:03:00.0".parse().ok(),
            placement: Some(Placement::Discrete),
            name: Some("Intel(R) Arc(TM) B580 Graphics".into()),
            bars,
            link: Link::from_codes(4, 8),
            max_link: Link::from_codes(4, 8),
            behind_switch: true,
            own_link: Link::from_codes(1, 1),
            vram,
            vis_vram: None,
            gtt: None,
            system_ram: None,
            driver: Driver::default(),
            ranges_hidden: false,
        }
    }

    pub(super) fn bar(index: Option<u8>, base: u64, size: u64, resizable: Vec<u64>) -> Bar {
        Bar {
            index,
            base,
            size,
            prefetchable: index.map(|_| true),
            is_64bit: None,
            resizable,
        }
    }

    #[test]
    fn find_prefers_the_address_then_the_ids() {
        let first = gpu(vec![], Some(12 << 30));
        let second = Gpu {
            address: "0000:04:00.0".parse().ok(),
            ..gpu(vec![], Some(10 << 30))
        };
        let gpus = [first, second];
        let at = |a: &str| find_in(&gpus, 0x8086, 0xE20B, a.parse().ok()).and_then(|g| g.vram);
        assert_eq!(at("0000:04:00.0"), Some(10 << 30));
        // No address, or one not listed: the first with the ids.
        assert_eq!(at(""), Some(12 << 30));
        assert_eq!(at("0000:09:00.0"), Some(12 << 30));
        assert!(find_in(&gpus, 0x10DE, 0x2206, None).is_none());
    }

    #[test]
    fn the_scan_is_read_once_and_kept() {
        // Where the OS can't be read (CI, other systems) there is nothing to
        // keep; the error isn't cached either.
        if let Ok(first) = scan() {
            warm_up();
            assert!(std::ptr::eq(first, scan().unwrap()));
        } else {
            assert!(scan().is_err());
        }
    }

    #[test]
    fn vulkan_fills_in_vram_the_os_did_not_count() {
        // An RTX 3080 under `nvidia`: a 16 GiB aperture, VRAM unknown.
        let card = gpu(vec![bar(Some(1), 0xF8_0000_0000, 16 << 30, vec![])], None);
        assert_eq!(card.with_vram(10 << 30).vram, Some(10 << 30));
        assert_eq!(card.with_vram(0).vram, None);
        // The OS's count wins.
        let counted = gpu(vec![], Some(12 << 30));
        assert_eq!(counted.with_vram(10 << 30).vram, Some(12 << 30));
        // An integrated GPU's Vulkan heap is the shared pool, no carve-out.
        let apu = Gpu {
            placement: Some(Placement::Integrated),
            ..card
        };
        assert_eq!(apu.with_vram(16 << 30).vram, None);
    }

    #[test]
    fn without_a_name_the_header_names_the_vendor_once() {
        let card = Gpu {
            ids: crate::pci::Gpu::from_pci(0x10DE, 0x2216),
            address: "0000:01:00.0".parse().ok(),
            name: None,
            ..gpu(vec![], None)
        };
        let header = |g: &Gpu| g.to_string().lines().next().map(str::to_owned);
        assert_eq!(
            header(&card).as_deref(),
            Some("NVIDIA Ampere [10de:2216] at 0000:01:00.0")
        );
        let named = Gpu {
            name: Some("NVIDIA GeForce RTX 3080".into()),
            ..card
        };
        assert_eq!(
            header(&named).as_deref(),
            Some("NVIDIA GeForce RTX 3080 [10de:2216] NVIDIA Ampere at 0000:01:00.0")
        );
    }

    #[test]
    fn the_upload_path_follows_the_placement() {
        let mib = 1 << 20;
        let rebar = gpu(
            vec![bar(None, 0x40_0000_0000, 16 << 30, vec![])],
            Some(12 << 30),
        );
        let small = gpu(
            vec![bar(None, 0xE000_0000, 256 * mib, vec![])],
            Some(12 << 30),
        );
        let soc = Gpu::soc(crate::pci::Gpu::from_pci(0x5143, 0x4305_0C01), None, None);
        assert_eq!(rebar.upload_path(), UploadPath::DirectVram);
        assert_eq!(small.upload_path(), UploadPath::Staging);
        assert_eq!(soc.upload_path(), UploadPath::ZeroCopy);
        // The same card, known as integrated: its BAR doesn't matter.
        let apu = Gpu {
            placement: Some(Placement::Integrated),
            ..small
        };
        assert_eq!(apu.upload_path(), UploadPath::ZeroCopy);
        assert_eq!(
            UploadPath::ZeroCopy.to_string(),
            "zero-copy (shared system RAM)"
        );
    }
}
