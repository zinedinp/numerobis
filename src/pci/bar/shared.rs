//! GPUs that share system RAM with the CPU: integrated ones on PCI (Intel
//! iGPUs, AMD APUs) and the `SoC`'s own, off PCI (Adreno, Mali, AGX,
//! `PowerVR`). How they are told from cards ([`placement_by`]), how the
//! `SoC` ones are found ([`parse_acpi_instance`], [`parse_soc_compatible`]),
//! and what their memory is: a carve-out or all of [`crate::ram`], and the
//! [`crate::soc`] catalogue's entry for the chip.

use std::fmt;

use super::{Gpu, Placement};
use crate::pci::{self, Vendor, bytes, vendor_id};
use crate::ram::SystemMemory;
use crate::soc::Soc;

impl Gpu {
    /// Whether the GPU is known to sit in the CPU package or the `SoC`
    /// ([`Placement::Integrated`] or [`Placement::Soc`]).
    #[must_use]
    pub fn is_integrated(&self) -> bool {
        self.shares_system_ram()
    }

    /// Whether the GPU is known to use system RAM rather than VRAM of its
    /// own: then BARs and link say nothing about what the CPU reaches.
    #[must_use]
    pub fn shares_system_ram(&self) -> bool {
        self.placement.is_some_and(Placement::shares_system_ram)
    }

    /// The `SoC` or APU this GPU belongs to, from the catalogue (by ids,
    /// then by name).
    #[must_use]
    pub fn known_soc(&self) -> Option<&'static Soc> {
        crate::soc::find(self.ids.vendor.id(), self.ids.device, self.name.as_deref())
    }

    /// The carve-out where the OS tells it, else all of system RAM, else
    /// (nothing known) the aperture.
    pub(super) fn shared_cpu_visible(&self) -> Option<u64> {
        self.vis_vram
            .or(self.vram)
            .or(self.system_ram.map(|m| m.total))
            .or(self.aperture().map(|b| b.size))
    }

    /// The link line: none on a `SoC` GPU, internal on an integrated one.
    pub(super) fn fmt_shared_link(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.placement == Some(Placement::Soc) {
            return write!(f, "  link: none, part of the SoC");
        }
        match self.link.or(self.own_link) {
            Some(l) => write!(f, "  link: internal to the SoC (reports {l})"),
            None => write!(f, "  link: internal to the SoC"),
        }
    }

    /// The memory line (carve-out or all of system RAM, GTT), then what the
    /// RAM is and which `SoC` this is, where known.
    pub(super) fn fmt_shared_memory(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ram = match self.system_ram {
            Some(m) => format!("{} system RAM", bytes(m.total)),
            None => "system RAM".into(),
        };
        match self.vram {
            Some(vram) => write!(
                f,
                "  VRAM {} carved out of {ram}, all CPU-visible",
                bytes(vram)
            )?,
            None => write!(f, "  memory: {ram} shared with the CPU, all CPU-visible")?,
        }
        if let Some(gtt) = self.gtt {
            write!(f, "; GTT {}", bytes(gtt))?;
        }
        if let Some(config) = self.system_ram.and_then(|m| m.config) {
            write!(f, "\n  system RAM: {config}")?;
            if config.soldered {
                write!(f, ", soldered")?;
            }
        }
        if let Some(soc) = self.known_soc() {
            write!(f, "\n  SoC: {soc}")?;
        }
        Ok(())
    }
}

/// Records the machine's RAM on the GPUs that share it.
pub(super) fn share_system_ram(gpus: &mut [Gpu], ram: Option<SystemMemory>) {
    for gpu in gpus.iter_mut().filter(|g| g.shares_system_ram()) {
        gpu.system_ram = ram;
    }
}

/// Vendor and device of an `ACPI\QCOM0C36\...` (or
/// `ACPI\VEN_QCOM&DEV_0C36...`) instance id, each four characters as a
/// little-endian `u32`: what Qualcomm's Windows drivers report as ids.
#[must_use]
pub fn parse_acpi_instance(instance: &str) -> Option<(u32, u32)> {
    let rest = instance.strip_prefix(r"ACPI\")?;
    let (vendor, device) = match rest.strip_prefix("VEN_") {
        Some(rest) => (
            rest.get(..4)?,
            rest.get(4..)?.strip_prefix("&DEV_")?.get(..4)?,
        ),
        None => (rest.get(..4)?, rest.get(4..8)?),
    };
    let vendor: [u8; 4] = vendor.as_bytes().try_into().ok()?;
    let device: [u8; 4] = device.as_bytes().try_into().ok()?;
    if !vendor.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    let device = pci::acpi_device_chars(u32::from_le_bytes(device))?;
    Some((u32::from_le_bytes(vendor), u32::from_le_bytes(device)))
}

/// The chip id in a device tree `compatible` (NUL-separated):
/// `qcom,adreno-43050c01`, or the older `qcom,adreno-630.2` (GPU id and
/// patch level). Mesa's turnip reports it as `deviceID`.
#[must_use]
pub fn parse_adreno_compatible(compatible: &[u8]) -> Option<u32> {
    compatible.split(|&b| b == 0).find_map(|entry| {
        let rest = std::str::from_utf8(entry)
            .ok()?
            .strip_prefix("qcom,adreno-")?;
        if rest.len() == 8 {
            return u32::from_str_radix(rest, 16).ok();
        }
        let (id, patch) = rest.split_once('.')?;
        let (id, patch): (u32, u32) = (id.parse().ok()?, patch.parse().ok()?);
        (100..1000).contains(&id).then_some(
            ((id / 100) << 24) | ((id / 10 % 10) << 16) | ((id % 10) << 8) | (patch & 0xFF),
        )
    })
}

/// Vendor and device ids of a `SoC` GPU's device tree `compatible`
/// (NUL-separated), as its Vulkan driver reports them:
///
/// - `qcom,adreno-*`: Qualcomm with the chip id ([`parse_adreno_compatible`]).
/// - `arm,mali-*` (Midgard, Bifrost, Valhall, Utgard; panfrost, panthor,
///   lima): Arm. Not `arm,mali-dp*` (display processor) or `arm,mali-c*`
///   (camera ISP).
/// - `apple,agx-*` (asahi): Apple.
/// - `img,img-*`, `img,powervr-*` (powervr): Imagination.
///
/// Device 0 where the node doesn't name the chip (all but Adreno: Mali's
/// product id lives in a GPU register, not the device tree); [`find`](super::find)
/// matches those by vendor.
#[must_use]
pub fn parse_soc_compatible(compatible: &[u8]) -> Option<(u32, u32)> {
    if let Some(chip) = parse_adreno_compatible(compatible) {
        return Some((vendor_id::QUALCOMM, chip));
    }
    compatible.split(|&b| b == 0).find_map(|entry| {
        let entry = std::str::from_utf8(entry).ok()?;
        let vendor = if let Some(mali) = entry.strip_prefix("arm,mali-") {
            let gpu = [
                "midgard", "bifrost", "valhall", "utgard", "400", "450", "300",
            ]
            .iter()
            .any(|p| mali.starts_with(p))
                || mali
                    .strip_prefix('t')
                    .is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()));
            gpu.then_some(vendor_id::ARM)?
        } else if entry.starts_with("apple,agx-") {
            vendor_id::APPLE
        } else if entry.starts_with("img,img-") || entry.starts_with("img,powervr-") {
            vendor_id::IMGTEC
        } else {
            return None;
        };
        Some((vendor, 0))
    })
}

/// The GPUs among the platform devices in `root`
/// (`/sys/bus/platform/devices`), by their device tree node
/// ([`parse_soc_compatible`]).
#[cfg(any(target_os = "linux", test))]
pub(super) fn platform_gpus(root: &std::path::Path) -> Vec<Gpu> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut found: Vec<(String, Gpu)> = Vec::new();
    for entry in entries.flatten() {
        let compatible = std::fs::read(entry.path().join("of_node").join("compatible"));
        let Some((vendor, device)) = compatible.ok().and_then(|c| parse_soc_compatible(&c)) else {
            continue;
        };
        let ids = pci::Gpu::from_pci(vendor, device);
        if !found.iter().any(|(_, g)| g.ids == ids) {
            let name = entry.file_name().to_string_lossy().into_owned();
            found.push((name, Gpu::soc(ids, None, None)));
        }
    }
    // `read_dir` has no order; the node name (`3d00000.gpu`) gives one.
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found.into_iter().map(|(_, g)| g).collect()
}

/// Where a display-class PCI device sits, from what the OS shows:
///
/// - `root_complex`: `Some(true)` for a device on the root bus with no
///   bridge above it (a root-complex integrated endpoint; Windows also says
///   so in `DEVPKEY_PciDevice_DeviceType`), which on real hardware is a
///   chip in the CPU package, whoever made it: Intel's iGPUs at `00:02.0`,
///   AMD's APUs before Raven Ridge (`00:01.0`, under `radeon` too).
///   [`Placement::Integrated`]. `None` where the bus says nothing: in a
///   virtual machine ([`in_virtual_machine`]), whose root bus holds
///   passed-through cards and virtio-gpu alike.
/// - `vis_vram` beyond the largest BAR: the CPU reaches more VRAM than any
///   aperture maps, so it isn't going through one. `amdgpu` does this for
///   its APUs, whose carve-out it maps directly (behind an internal root
///   port since Raven Ridge). `amdgpu` counters present without that: a
///   card.
/// - The ids of an APU in the [`crate::soc`] catalogue (Windows shows AMD's
///   APUs no other way).
/// - An Intel GPU behind a bridge (`Some(false)`): an Arc card, Intel's
///   iGPUs being on the root bus.
///
/// `None` when nothing tells: other GPUs behind a root port may be either.
#[must_use]
pub fn placement_by(
    ids: pci::Gpu,
    root_complex: Option<bool>,
    aperture: Option<u64>,
    vis_vram: Option<u64>,
) -> Option<Placement> {
    if root_complex == Some(true) {
        return Some(Placement::Integrated);
    }
    if let Some(vis) = vis_vram {
        let integrated = aperture.is_some_and(|a| vis > a);
        return Some(if integrated {
            Placement::Integrated
        } else {
            Placement::Discrete
        });
    }
    if crate::soc::find(ids.vendor.id(), ids.device, None).is_some() {
        return Some(Placement::Integrated);
    }
    (ids.vendor == Vendor::Intel && root_complex == Some(false)).then_some(Placement::Discrete)
}

/// What the root bus says for [`placement_by`]: `on_root_bus` on real
/// hardware, nothing in a virtual machine.
#[must_use]
pub fn root_complex(on_root_bus: bool, virtual_machine: bool) -> Option<bool> {
    (!virtual_machine).then_some(on_root_bus)
}

/// Whether this runs under a hypervisor, by the CPU's own word: CPUID leaf
/// 1, ECX bit 31, which the x86 hypervisors set for their guests (KVM,
/// Hyper-V, `VMware`, Xen, `VirtualBox`). Windows with virtualization-based
/// security on runs under Hyper-V too, its devices still on the real root
/// bus: there this errs toward saying less, not wrong. `false` on other
/// CPUs, which have no such bit.
#[must_use]
pub fn in_virtual_machine() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        const HYPERVISOR: u32 = 1 << 31;
        std::arch::x86_64::__cpuid(1).ecx & HYPERVISOR != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether a Windows instance id is a PCI root bus (`ACPI\PNP0A08`, PCI
/// Express, or `ACPI\PNP0A03`, conventional PCI).
#[must_use]
pub fn is_root_bus(instance: &str) -> bool {
    [r"ACPI\PNP0A08", r"ACPI\PNP0A03"].iter().any(|bus| {
        instance
            .get(..bus.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(bus))
    })
}

#[cfg(test)]
mod tests {
    use super::super::find_in;
    use super::super::tests::{bar, gpu};
    use super::super::{Link, ResizableBar};
    use super::*;

    #[test]
    fn placements_are_told_apart() {
        // AMD APU behind an internal root port, whose 1 GiB carve-out
        // amdgpu maps past its 256 MiB BAR; an AMD card with a 256 MiB BAR
        // the driver counts as the visible part; an Arc card behind a root
        // port; an AMD or NVIDIA GPU there without amdgpu: no word.
        let mib = 1 << 20;
        let ids = |vendor, device| pci::Gpu::from_pci(vendor, device);
        let (intel, amd, nvidia) = (
            ids(0x8086, 0x4680),
            ids(0x1002, 0x73BF),
            ids(0x10DE, 0x2684),
        );
        let integrated = Some(Placement::Integrated);
        let discrete = Some(Placement::Discrete);
        let (root, port, vm) = (Some(true), Some(false), None);
        // On real hardware the root bus makes an iGPU, whoever made it: an
        // Intel iGPU, a Kaveri APU under `radeon` (no `amdgpu` counters).
        assert_eq!(placement_by(intel, root, Some(256 * mib), None), integrated);
        let kaveri = ids(0x1002, 0x1304);
        assert_eq!(
            placement_by(kaveri, root, Some(256 * mib), None),
            integrated
        );
        assert_eq!(
            placement_by(amd, port, Some(256 * mib), Some(1024 * mib)),
            integrated
        );
        assert_eq!(
            placement_by(amd, port, Some(256 * mib), Some(256 * mib)),
            discrete
        );
        let arc = ids(0x8086, 0xE20B);
        assert_eq!(placement_by(arc, port, Some(16 << 30), None), discrete);
        assert_eq!(placement_by(amd, port, Some(256 * mib), None), None);
        assert_eq!(placement_by(nvidia, port, Some(16 << 30), None), None);
        // An APU the catalogue knows, without amdgpu (Windows): integrated.
        let strix_halo = ids(0x1002, 0x1586);
        assert_eq!(
            placement_by(strix_halo, port, Some(256 * mib), None),
            integrated
        );
        // In a VM the root bus says nothing: a passed-through NVIDIA or
        // AMD card (amdgpu counting its 256 MiB aperture as the visible
        // part), an Arc card, virtio-gpu.
        assert_eq!(root_complex(true, true), vm);
        assert_eq!(root_complex(true, false), root);
        assert_eq!(placement_by(nvidia, vm, Some(16 << 30), None), None);
        assert_eq!(
            placement_by(amd, vm, Some(256 * mib), Some(256 * mib)),
            discrete
        );
        assert_eq!(placement_by(arc, vm, Some(16 << 30), None), None);
        let virtio = ids(0x1AF4, 0x1050);
        assert_eq!(placement_by(virtio, vm, Some(8 * mib), None), None);
        // There, only what tells an iGPU anywhere makes one: an APU's
        // carve-out past its BAR, the catalogue.
        assert_eq!(
            placement_by(amd, vm, Some(256 * mib), Some(1024 * mib)),
            integrated
        );
        assert_eq!(
            placement_by(strix_halo, vm, Some(256 * mib), None),
            integrated
        );
        assert!(!Placement::Discrete.shares_system_ram());
        assert!(Placement::Integrated.shares_system_ram() && Placement::Soc.shares_system_ram());
    }

    #[test]
    fn windows_root_buses_are_recognised() {
        assert!(is_root_bus(r"ACPI\PNP0A08\0"));
        assert!(is_root_bus(r"ACPI\PNP0A03\1"));
        assert!(is_root_bus(r"acpi\pnp0a08\0"));
        // A root port above a card.
        assert!(!is_root_bus(
            r"PCI\VEN_8086&DEV_A70D&SUBSYS_00000000&REV_01\3&11583659&0&08"
        ));
        assert!(!is_root_bus("ACPI"));
    }

    fn radeon_680m() -> Gpu {
        // The Radeon 680M as Linux shows it.
        Gpu {
            ids: crate::pci::Gpu::from_pci(0x1002, 0x1681),
            address: "0000:04:00.0".parse().ok(),
            placement: Some(Placement::Integrated),
            name: None,
            bars: vec![
                bar(Some(0), 0x4_b000_0000, 256 << 20, vec![]),
                bar(Some(2), 0x4_c000_0000, 2 << 20, vec![]),
            ],
            link: Link::from_codes(4, 16),
            max_link: Link::from_codes(4, 16),
            behind_switch: false,
            own_link: Link::from_codes(4, 16),
            vram: Some(1 << 30),
            vis_vram: Some(1 << 30),
            gtt: Some(7_723_339_776),
            system_ram: None,
            driver: crate::pci::bar::Driver::default(),
            ranges_hidden: false,
        }
    }

    #[test]
    fn an_integrated_gpu_reads_as_one() {
        let apu = radeon_680m();
        assert!(apu.is_integrated() && apu.shares_system_ram());
        assert_eq!(apu.resizable_bar(), ResizableBar::Integrated);
        assert_eq!(apu.cpu_visible(), Some(1 << 30));
        assert_eq!(apu.full_access(), Some(true));
        assert_eq!(
            apu.to_string(),
            "AMD RDNA 2 [1002:1681] at 0000:04:00.0, integrated\n  \
             link: internal to the SoC (reports PCIe 4.0 x16 (31.51 GB/s))\n  \
             VRAM 1 GiB carved out of system RAM, all CPU-visible; GTT 7.19 GiB\n  \
             SoC: AMD Rembrandt (Ryzen 6000) (Radeon 680M / 660M), up to LPDDR5-6400, \
             128-bit (102.40 GB/s), or DDR5-4800\n  \
             resizable BAR: not applicable (integrated GPU)"
        );
        // The scan adds the machine's RAM to the GPUs that share it.
        let mut gpus = [apu.clone(), gpu(vec![], Some(12 << 30))];
        let ddr5 = crate::ram::Config {
            kind: crate::ram::MemoryKind::Ddr5,
            speed: Some(4800),
            bus_width: Some(128),
            soldered: false,
        };
        let ram = SystemMemory {
            total: 16 << 30,
            config: Some(ddr5),
        };
        share_system_ram(&mut gpus, Some(ram));
        assert_eq!((gpus[0].system_ram, gpus[1].system_ram), (Some(ram), None));
        let shown = gpus[0].to_string();
        assert!(
            shown.contains(
                "\n  VRAM 1 GiB carved out of 16 GiB system RAM, all CPU-visible; GTT 7.19 GiB\n  \
                 system RAM: DDR5-4800, 128-bit (76.80 GB/s)\n  SoC: AMD Rembrandt"
            ),
            "{shown}"
        );
        // Not known as integrated: read as a card, as before.
        let card = Gpu {
            placement: None,
            ..apu
        };
        assert!(!card.is_integrated());
        assert_eq!(card.resizable_bar(), ResizableBar::NotCapable);
        assert_eq!(card.cpu_visible(), Some(256 << 20));
        assert!(
            card.to_string()
                .contains("\n  link: PCIe 4.0 x16 (31.51 GB/s)\n")
        );
    }

    #[test]
    fn an_intel_igpu_without_a_link_or_carve_out_shares_all_of_ram() {
        // A UHD 770 at 00:02.0 on Windows: no PCIe link, a 256 MiB GMADR.
        let igpu = Gpu {
            ids: crate::pci::Gpu::from_pci(0x8086, 0x4680),
            address: "0000:00:02.0".parse().ok(),
            placement: Some(Placement::Integrated),
            name: Some("Intel(R) UHD Graphics 770".into()),
            bars: vec![bar(None, 0x40_0000_0000, 256 << 20, vec![])],
            link: None,
            max_link: None,
            behind_switch: false,
            own_link: None,
            vram: None,
            vis_vram: None,
            gtt: None,
            system_ram: Some(SystemMemory::sized(32 << 30)),
            driver: crate::pci::bar::Driver::default(),
            ranges_hidden: false,
        };
        assert_eq!(igpu.cpu_visible(), Some(32 << 30));
        let shown = igpu.to_string();
        assert!(shown.contains("\n  link: internal to the SoC\n"), "{shown}");
        assert!(
            shown.contains("\n  memory: 32 GiB system RAM shared with the CPU, all CPU-visible\n"),
            "{shown}"
        );
    }

    #[test]
    fn a_soc_gpu_is_integrated_without_a_pci_side() {
        // The Snapdragon X1-85 as Windows lists it.
        let (vendor, device) = parse_acpi_instance(r"ACPI\QCOM0C36\2&DABA3FF&0").unwrap();
        let x1 = Gpu::soc(
            crate::pci::Gpu::from_pci(vendor, device),
            Some("Qualcomm(R) Adreno(TM) X1-85 GPU".into()),
            None,
        );
        assert!(x1.is_integrated());
        assert_eq!(x1.resizable_bar(), ResizableBar::Integrated);
        assert_eq!(x1.full_access(), Some(true));
        assert_eq!(x1.cpu_visible(), None);
        assert_eq!(
            x1.to_string(),
            "Qualcomm(R) Adreno(TM) X1-85 GPU [5143:36334330] Qualcomm Adreno 7xx gen 2 \
             (ACPI 0C36) on the SoC\n  \
             link: none, part of the SoC\n  \
             memory: system RAM shared with the CPU, all CPU-visible\n  \
             SoC: Snapdragon X Elite, X Plus (10-core) (Adreno X1-85), up to LPDDR5X-8448, \
             128-bit (135.17 GB/s)\n  \
             resizable BAR: not applicable (integrated GPU)"
        );
        let mut gpus = [x1];
        share_system_ram(&mut gpus, Some(SystemMemory::sized(32 << 30)));
        assert_eq!(gpus[0].cpu_visible(), Some(32 << 30));
        // Found with the ids its Vulkan driver reports, and with DXGI's,
        // which name the vendor "QCOM".
        assert!(find_in(&gpus, 0x5143, 0x3633_4330, None).is_some());
        assert!(find_in(&gpus, 0x4D4F_4351, 0x3633_4330, None).is_some());
        assert!(find_in(&gpus, 0x5143, 0x4305_0C01, None).is_none());
    }

    #[test]
    fn acpi_instance_ids_name_vendor_and_device_by_four_characters() {
        let x1 = Some((0x4D4F_4351, 0x3633_4330));
        assert_eq!(parse_acpi_instance(r"ACPI\QCOM0C36\2&DABA3FF&0"), x1);
        assert_eq!(
            parse_acpi_instance(r"ACPI\VEN_QCOM&DEV_0C36&SUBSYS_CLS08380"),
            x1
        );
        // EISA ids: three letters, four digits.
        assert_eq!(parse_acpi_instance(r"ACPI\PNP0A08\0"), None);
        assert_eq!(parse_acpi_instance(r"ACPI\QCOM0CZ6\0"), None);
        assert_eq!(parse_acpi_instance(r"PCI\VEN_8086&DEV_E20B"), None);
    }

    #[test]
    fn device_tree_compatibles_give_the_chip_id() {
        assert_eq!(
            parse_adreno_compatible(b"qcom,adreno-43050c01\0qcom,adreno\0"),
            Some(0x4305_0C01)
        );
        assert_eq!(
            parse_adreno_compatible(b"qcom,adreno-630.2\0qcom,adreno\0"),
            Some(0x0603_0002)
        );
        assert_eq!(parse_adreno_compatible(b"qcom,x1e80100-mdss\0"), None);
        assert_eq!(parse_adreno_compatible(b"qcom,adreno\0"), None);
    }

    #[test]
    fn device_tree_compatibles_name_soc_gpus() {
        let soc = |c: &[u8]| parse_soc_compatible(c);
        let (arm, apple, imgtec) = (Some((0x13B5, 0)), Some((0x106B, 0)), Some((0x1010, 0)));
        assert_eq!(
            soc(b"qcom,adreno-43050c01\0qcom,adreno\0"),
            Some((0x5143, 0x4305_0C01))
        );
        // Mali under panthor (RK3588), panfrost (Bifrost, Midgard), lima.
        assert_eq!(soc(b"rockchip,rk3588-mali\0arm,mali-valhall-csf\0"), arm);
        assert_eq!(soc(b"amlogic,meson-g12a-mali\0arm,mali-bifrost\0"), arm);
        assert_eq!(soc(b"rockchip,rk3399-mali\0arm,mali-t860\0"), arm);
        assert_eq!(soc(b"allwinner,sun50i-h6-mali\0arm,mali-450\0"), arm);
        // Mali's display processor and camera ISP aren't GPUs.
        assert_eq!(soc(b"arm,mali-dp650\0"), None);
        assert_eq!(soc(b"arm,mali-c55\0"), None);
        assert_eq!(soc(b"apple,agx-g13g\0apple,agx-g13\0"), apple);
        assert_eq!(
            soc(b"ti,am62-gpu\0img,img-axe-1-16m\0img,img-rogue\0"),
            imgtec
        );
        assert_eq!(soc(b"qcom,x1e80100-mdss\0"), None);
    }

    #[test]
    fn platform_devices_with_a_gpu_node_are_found() {
        let root = std::env::temp_dir().join(format!("numerobis-platform-{}", std::process::id()));
        let node = |name: &str, compatible: &[u8]| {
            let dir = root.join(name).join("of_node");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("compatible"), compatible).unwrap();
        };
        node(
            "fb000000.gpu",
            b"rockchip,rk3588-mali\0arm,mali-valhall-csf\0",
        );
        node("3d00000.gpu", b"qcom,adreno-43030c00\0qcom,adreno\0");
        node("ae00000.display-subsystem", b"qcom,x1e80100-mdss\0");
        std::fs::create_dir_all(root.join("serial8250")).unwrap();
        let gpus = platform_gpus(&root);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(gpus.len(), 2);
        assert!(gpus.iter().all(|g| g.placement == Some(Placement::Soc)));
        // In node-name order.
        assert_eq!(
            gpus[0].ids.architecture,
            crate::pci::Architecture::Adreno(crate::pci::AdrenoArch::A7xxGen2)
        );
        assert_eq!(gpus[1].ids.vendor, Vendor::Arm);
        // Turnip reports the chip id as `deviceID`; panvk the Mali product
        // id, which the device tree doesn't carry: found by vendor.
        assert!(find_in(&gpus, 0x5143, 0x4303_0C00, None).is_some());
        let mali = find_in(&gpus, 0x13B5, 0xA867_0000, None);
        assert_eq!(mali.map(|g| g.ids.vendor), Some(Vendor::Arm));
        assert!(find_in(&gpus, 0x1010, 0x3610_4812, None).is_none());
    }
}
