//! One reader per thing the kernel tells about an open adapter. Each
//! returns `None` (or an empty list) where the query fails, so one
//! unsupported query never hides the others.

use std::path::PathBuf;

use super::kinds::{
    AdapterKind, Budget, Hags, MemoryModel, Node, NodeEngine, NodeFlags, PciIds, Physical,
    Segments, UmdApi, UserModeDriver,
};
use crate::pci::{DriverVersion, PciAddress};
use crate::runtime::error::{Error, Result};
use crate::runtime::os::windows::kmt::{self, kmt, query, query_value};
use crate::runtime::os::windows::types::{
    self, AdapterAddress, DriverDescription, Handle, NodeMetadata, Qai, QueryDeviceIds,
    QueryVideoMemoryInfo, SegmentGroup, SegmentSizeInfo, UmdFileName, UmdVersion,
};

/// Physical adapters asked for at most (linked adapters have 2 to 4).
const MAX_PHYSICAL: u32 = 16;
/// Nodes asked for at most per physical adapter.
const MAX_NODES: u32 = 64;

/// The driver's name for the adapter.
pub(super) fn name(h: Handle) -> Option<String> {
    let d = query_value(
        h,
        Qai::DriverDescription,
        DriverDescription { text: [0; 4096] },
    )
    .ok()?;
    Some(wide(&d.text)).filter(|n| !n.is_empty())
}

pub(super) fn address(h: Handle) -> Option<PciAddress> {
    pci_address(query_value(h, Qai::AdapterAddress, AdapterAddress::default()).ok()?)
}

pub(super) fn kind(h: Handle) -> AdapterKind {
    AdapterKind(query_value(h, Qai::AdapterType, 0u32).unwrap_or(0))
}

pub(super) fn wddm(h: Handle) -> Option<(u32, u32)> {
    query_value(h, Qai::DriverVersion, 0u32)
        .ok()
        .map(types::wddm)
}

pub(super) fn driver(h: Handle) -> Option<DriverVersion> {
    let v = query_value(h, Qai::KmdDriverVersion, 0u64).ok()?;
    (v != 0).then(|| driver_version(v))
}

pub(super) fn hags(h: Handle) -> Option<Hags> {
    query_value(h, Qai::Wddm27Caps, 0u32)
        .ok()
        .map(Hags::from_raw)
}

pub(super) fn memory_model(h: Handle) -> Option<MemoryModel> {
    query_value(h, Qai::Wddm20Caps, 0u32)
        .ok()
        .map(MemoryModel::from_raw)
}

pub(super) fn segments(h: Handle) -> Option<Segments> {
    let s = query_value(h, Qai::GetSegmentSize, SegmentSizeInfo::default()).ok()?;
    Some(Segments {
        dedicated_video: s.dedicated_video,
        dedicated_system: s.dedicated_system,
        shared_system: s.shared_system,
    })
}

/// How many physical adapters (1 where the query fails).
pub(super) fn physical_count(h: Handle) -> u32 {
    query_value(h, Qai::PhysicalAdapterCount, 1u32)
        .unwrap_or(1)
        .clamp(1, MAX_PHYSICAL)
}

/// Ids and budgets of each physical adapter.
pub(super) fn physical(h: Handle, count: u32) -> Vec<Physical> {
    (0..count)
        .map(|index| Physical {
            index,
            ids: ids(h, index),
            local: budget(h, SegmentGroup::Local, index).ok(),
            non_local: budget(h, SegmentGroup::NonLocal, index).ok(),
        })
        .collect()
}

fn ids(h: Handle, index: u32) -> Option<PciIds> {
    let ask = QueryDeviceIds {
        physical_adapter: index,
        ..QueryDeviceIds::default()
    };
    let q = query_value(h, Qai::PhysicalAdapterDeviceIds, ask).ok()?;
    Some(PciIds::from(q.ids))
}

fn budget(h: Handle, group: SegmentGroup, index: u32) -> Result<Budget> {
    let f = kmt()?
        .adapter
        .query_video_memory_info
        .ok_or_else(|| Error::Unsupported("D3DKMTQueryVideoMemoryInfo".into()))?;
    let mut q = QueryVideoMemoryInfo::ask(h, group, index);
    // SAFETY: a null process handle is the calling process; no other pointers.
    kmt::check(unsafe { f.call(&mut q) })?;
    Ok(Budget {
        budget: q.budget,
        usage: q.usage,
        reservation: q.reservation,
        available_for_reservation: q.available_for_reservation,
    })
}

/// The nodes of every physical adapter. Asked by ordinal until the kernel
/// rejects one: it has no count of its own outside the driver caps.
pub(super) fn nodes(h: Handle, physical: u32) -> Vec<Node> {
    (0..physical).flat_map(|p| nodes_of(h, p)).collect()
}

fn nodes_of(h: Handle, physical: u32) -> Vec<Node> {
    (0..MAX_NODES)
        .map_while(|ordinal| {
            let m = query_value(h, Qai::NodeMetadata, NodeMetadata::ask(ordinal, physical)).ok()?;
            let (name, engine, flags) = (m.name, m.engine, m.flags);
            Some(Node {
                physical,
                ordinal,
                engine: NodeEngine::from_raw(engine),
                name: wide(&name),
                flags: NodeFlags(flags),
                gpu_mmu: m.gpu_mmu != 0,
                io_mmu: m.io_mmu != 0,
            })
        })
        .collect()
}

/// The user-mode drivers the adapter names, oldest API first.
pub(super) fn umds(h: Handle) -> Vec<UserModeDriver> {
    UmdVersion::ALL
        .into_iter()
        .filter_map(|v| {
            let mut f = UmdFileName {
                version: v.raw(),
                name: [0; 260],
            };
            query(h, Qai::UmDriverName, &mut f).ok()?;
            let path = wide(&f.name);
            (!path.is_empty()).then(|| UserModeDriver {
                api: UmdApi::from_version(v),
                path: PathBuf::from(path),
            })
        })
        .collect()
}

fn pci_address(a: AdapterAddress) -> Option<PciAddress> {
    Some(PciAddress {
        domain: 0,
        bus: u8::try_from(a.bus).ok()?,
        device: u8::try_from(a.device).ok().filter(|&d| d < 32)?,
        function: u8::try_from(a.function).ok().filter(|&f| f < 8)?,
    })
}

/// `KMD_DRIVER_VERSION`: four 16-bit parts, the first on top.
fn driver_version(v: u64) -> DriverVersion {
    let part = |shift: u32| u32::from(((v >> shift) & 0xFFFF) as u16);
    DriverVersion::new(&[part(48), part(32), part(16), part(0)])
}

/// Up to the first NUL.
fn wide(s: &[u16]) -> String {
    let len = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf16_lossy(&s[..len])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_versions_read_like_device_manager() {
        let v = (32u64 << 48) | (101 << 16) | 0x1AE1;
        assert_eq!(driver_version(v).to_string(), "32.0.101.6881");
    }

    #[test]
    fn impossible_pci_locations_are_none() {
        let a = |bus, device, function| {
            pci_address(AdapterAddress {
                bus,
                device,
                function,
            })
        };
        assert_eq!(a(3, 0, 0).unwrap().to_string(), "0000:03:00.0");
        assert_eq!(a(u32::MAX, 0, 0), None);
        assert_eq!(a(3, 32, 0), None);
        assert_eq!(a(3, 0, 8), None);
    }

    #[test]
    fn wide_strings_end_at_the_first_nul() {
        let w: Vec<u16> = "Copy\0junk".encode_utf16().collect();
        assert_eq!(wide(&w), "Copy");
        assert_eq!(wide(&[]), "");
    }
}
