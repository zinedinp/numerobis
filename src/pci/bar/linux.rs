//! The Linux scan: sysfs, PCI and platform devices.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use super::shared::platform_gpus;
use super::{
    Driver, Gpu, Link, in_virtual_machine, parse_resize_mask, parse_resource, placement_by,
    root_complex,
};
use crate::pci::{self, DriverVersion, PciAddress};

const ROOT: &str = "/sys/bus/pci/devices";
/// Where the `SoC`'s own GPU sits.
const PLATFORM: &str = "/sys/bus/platform/devices";
/// NVIDIA's per-GPU folders, by PCI address; readable without root.
const NVIDIA_GPUS: &str = "/proc/driver/nvidia/gpus";

fn read(dir: &Path, name: &str) -> Option<String> {
    fs::read_to_string(dir.join(name)).ok()
}

fn number(dir: &Path, name: &str) -> Option<u64> {
    read(dir, name)?.trim().parse().ok()
}

fn hex(dir: &Path, name: &str) -> Option<u32> {
    u32::from_str_radix(read(dir, name)?.trim().trim_start_matches("0x"), 16).ok()
}

fn link(dir: &Path, which: &str) -> Option<Link> {
    Link::from_sysfs(
        &read(dir, &format!("{which}_link_speed"))?,
        &read(dir, &format!("{which}_link_width"))?,
    )
}

/// The most a link can train to: the device's own maximum, capped by the
/// port above it (a Gen 4 card in a Gen 3 slot trains to Gen 3). The PCI
/// host's folder above a root-bus device has no link, so `own` stays.
fn capped(own: Option<Link>, port: Option<Link>) -> Option<Link> {
    match (own, port) {
        (Some(own), Some(port)) => Some(Link {
            generation: own.generation.min(port.generation),
            width: own.width.min(port.width),
        }),
        (own, _) => own,
    }
}

/// The `Model:` line of NVIDIA's `information` file:
/// `NVIDIA GeForce RTX 3080`.
fn parse_nvidia_model(information: &str) -> Option<String> {
    information.lines().find_map(|line| {
        let model = line.strip_prefix("Model:")?.trim();
        (!model.is_empty()).then(|| model.to_owned())
    })
}

/// The model name, from the bound module's own source where it has one
/// (`nvidia`: [`NVIDIA_GPUS`]); `None` for the rest, whose names come
/// from a graphics API.
fn model_name(module: Option<&str>, address: &str) -> Option<String> {
    match module? {
        "nvidia" => {
            parse_nvidia_model(&read(&Path::new(NVIDIA_GPUS).join(address), "information")?)
        }
        _ => None,
    }
}

/// The bound module and its version (`/sys/module/<module>/version`, where
/// the module has one).
fn driver(dir: &Path) -> Driver {
    let module = fs::read_link(dir.join("driver"))
        .ok()
        .and_then(|l| l.file_name()?.to_str().map(str::to_owned));
    let version = module
        .as_deref()
        .and_then(|m| DriverVersion::parse(&read(&Path::new("/sys/module").join(m), "version")?));
    Driver {
        module,
        version,
        ..Driver::default()
    }
}

/// The topmost bridge of the GPU's own vendor above it: its on-board
/// switch's upstream port, whose link is the one in the slot.
fn slot_device(dev: &Path, vendor: u32) -> PathBuf {
    let mut top = dev.to_path_buf();
    let mut at = dev.parent();
    while let Some(dir) = at {
        let is_bridge = hex(dir, "class").is_some_and(|c| c >> 8 == 0x0604);
        if !is_bridge || hex(dir, "vendor") != Some(vendor) {
            break;
        }
        top = dir.to_path_buf();
        at = dir.parent();
    }
    top
}

pub(super) fn scan() -> io::Result<Vec<Gpu>> {
    let mut out = Vec::new();
    let virtual_machine = in_virtual_machine();
    for entry in fs::read_dir(ROOT)? {
        // A device removed while the scan runs (hot unplug, a VF going
        // away) loses only itself, not the scan.
        let Ok(dir) = entry.and_then(|e| fs::canonicalize(e.path())) else {
            continue;
        };
        if hex(&dir, "class").is_none_or(|c| c >> 16 != 0x03) {
            continue;
        }
        let (Some(vendor), Some(device)) = (hex(&dir, "vendor"), hex(&dir, "device")) else {
            continue;
        };
        let mut bars = read(&dir, "resource").map_or_else(Vec::new, |t| parse_resource(&t));
        for bar in &mut bars {
            if let Some(i) = bar.index {
                bar.resizable = read(&dir, &format!("resource{i}_resize"))
                    .map_or_else(Vec::new, |t| parse_resize_mask(&t));
            }
        }
        let slot = slot_device(&dir, vendor);
        // A PCI device's parent directory is a bridge with its own
        // `class`, or the root bus (`/sys/devices/pci0000:00`) without.
        let root_bus = dir.parent().is_some_and(|p| !p.join("class").exists());
        let vis_vram = number(&dir, "mem_info_vis_vram_total");
        let aperture = bars.iter().map(|b| b.size).max();
        let ids = pci::Gpu::from_pci(vendor, device);
        let driver = driver(&dir);
        let at = dir.file_name().and_then(|n| n.to_str());
        let name = at.and_then(|at| model_name(driver.module.as_deref(), at));
        out.push(Gpu {
            ids,
            address: at.and_then(|n| n.parse::<PciAddress>().ok()),
            placement: placement_by(
                ids,
                root_complex(root_bus, virtual_machine),
                aperture,
                vis_vram,
            ),
            name,
            bars,
            link: link(&slot, "current"),
            max_link: capped(
                link(&slot, "max"),
                slot.parent().and_then(|port| link(port, "max")),
            ),
            behind_switch: slot != dir,
            own_link: link(&dir, "current"),
            vram: number(&dir, "mem_info_vram_total"),
            vis_vram,
            gtt: number(&dir, "mem_info_gtt_total"),
            system_ram: None,
            driver,
            ranges_hidden: false,
        });
    }
    out.sort_by_key(|g| g.address);
    out.extend(platform_gpus(Path::new(PLATFORM)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_information_names_the_model() {
        // An RTX 3080 under 620.85.02.
        let text = "Model: \t\t NVIDIA GeForce RTX 3080\nIRQ:   \t\t 135\n\
                    GPU UUID: \t GPU-3a12b4f7-28fd-19c4-9f2e-c8b826da8e2a\n\
                    Bus Location: \t 0000:01:00.0\nGPU Firmware: \t 620.85.02\n";
        assert_eq!(
            parse_nvidia_model(text).as_deref(),
            Some("NVIDIA GeForce RTX 3080")
        );
        assert_eq!(parse_nvidia_model("Model: \t\n"), None);
        assert_eq!(parse_nvidia_model("IRQ: 135\n"), None);
    }
}
