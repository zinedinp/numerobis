//! The Linux scan: sysfs, PCI and platform devices.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use super::shared::platform_gpus;
use super::{Driver, Gpu, Link, parse_resize_mask, parse_resource, placement_by};
use crate::pci::{self, PciAddress};

const ROOT: &str = "/sys/bus/pci/devices";
/// Where the `SoC`'s own GPU sits.
const PLATFORM: &str = "/sys/bus/platform/devices";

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
        out.push(Gpu {
            ids,
            address: dir
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.parse::<PciAddress>().ok()),
            placement: placement_by(ids, root_bus, aperture, vis_vram),
            name: None,
            bars,
            link: link(&slot, "current"),
            max_link: capped(link(&slot, "max"), slot.parent().and_then(|port| link(port, "max"))),
            behind_switch: slot != dir,
            own_link: link(&dir, "current"),
            vram: number(&dir, "mem_info_vram_total"),
            vis_vram,
            gtt: number(&dir, "mem_info_gtt_total"),
            system_ram: None,
            driver: Driver {
                module: fs::read_link(dir.join("driver"))
                    .ok()
                    .and_then(|l| l.file_name()?.to_str().map(str::to_owned)),
                ..Driver::default()
            },
            ranges_hidden: false,
        });
    }
    out.sort_by_key(|g| g.address);
    out.extend(platform_gpus(Path::new(PLATFORM)));
    Ok(out)
}
