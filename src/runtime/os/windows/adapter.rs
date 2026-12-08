//! The adapters WDDM's graphics kernel knows, as it describes them: LUID,
//! PCI ids and location, kind, WDDM and driver versions, hardware
//! scheduling, segment sizes, this process's memory budgets and the
//! engines (nodes). Vendor-neutral: the same queries on every GPU.
//!
//! The LUID is the key to the other views of the same adapter: DXGI's
//! `luid` and Vulkan's `deviceLUID` hold the same value
//! ([`Adapter::matches_vulkan`]); the PCI location leads to
//! [`pci::bar`](crate::pci::bar) ([`Adapter::bar`]).

use std::fmt;
use std::path::PathBuf;

use super::kmt::{self, kmt, query, query_value, status};
use super::types::{
    self, AdapterAddress, AdapterInfo, CloseAdapter, DeviceIds, DriverDescription, EnumAdapters2,
    EnumAdapters3, Handle, Luid, NodeMetadata, OpenAdapterFromLuid, QueryDeviceIds,
    QueryVideoMemoryInfo, SegmentSizeInfo, UmdFileName, adapter_type, engine, filter, qai,
    segment_group, wddm_2_7,
};
use crate::pci::{self, DriverVersion, PciAddress};
use crate::runtime::error::{Error, Result};

/// An adapter handle, closed on drop.
#[derive(Debug)]
pub(crate) struct OpenAdapter(Handle);

impl OpenAdapter {
    /// Opens the adapter with this LUID (DXGI's form, `HighPart` on top).
    pub(crate) fn from_luid(luid: u64) -> Result<OpenAdapter> {
        let mut open = OpenAdapterFromLuid {
            luid: Luid::from_u64(luid),
            adapter: 0,
        };
        // SAFETY: a plain struct, no pointers in it.
        kmt::check(unsafe { kmt()?.open_adapter_from_luid.call(&mut open) })?;
        Ok(OpenAdapter(open.adapter))
    }

    pub(crate) fn handle(&self) -> Handle {
        self.0
    }
}

impl Drop for OpenAdapter {
    fn drop(&mut self) {
        if let Ok(k) = kmt() {
            let mut close = CloseAdapter { adapter: self.0 };
            // SAFETY: a plain struct; the handle is ours and closed once.
            let _ = unsafe { k.close_adapter.call(&mut close) };
        }
    }
}

/// The adapters, each opened: with `EnumAdapters3` compute-only ones too.
fn enumerate() -> Result<Vec<(OpenAdapter, AdapterInfo)>> {
    let k = kmt()?;
    let list = |count: &mut u32, out: *mut AdapterInfo| -> i32 {
        if let Some(e3) = k.enum_adapters3 {
            let mut e = EnumAdapters3 {
                filter: filter::INCLUDE_COMPUTE_ONLY,
                count: *count,
                adapters: out,
            };
            // SAFETY: `out` is null or holds `count` entries.
            let s = unsafe { e3.call(&mut e) };
            *count = e.count;
            s
        } else {
            let mut e = EnumAdapters2 {
                count: *count,
                adapters: out,
            };
            // SAFETY: as above.
            let s = unsafe { k.enum_adapters2.call(&mut e) };
            *count = e.count;
            s
        }
    };
    // An adapter can arrive between counting and listing: count again then.
    for _ in 0..4 {
        let mut count = 0;
        kmt::check(list(&mut count, core::ptr::null_mut()))?;
        let mut infos = vec![AdapterInfo::default(); count as usize];
        let s = list(&mut count, infos.as_mut_ptr());
        if s == status::BUFFER_TOO_SMALL {
            continue;
        }
        kmt::check(s)?;
        infos.truncate(count as usize);
        return Ok(infos
            .into_iter()
            .map(|i| (OpenAdapter(i.adapter), i))
            .collect());
    }
    Err(Error::NtStatus(status::BUFFER_TOO_SMALL))
}

/// Every adapter the graphics kernel lists: render and display adapters,
/// compute-only (MCDM) ones where Windows can list them, and software
/// adapters such as the Basic Render Driver.
///
/// # Errors
///
/// [`Error::Unsupported`] without the `D3DKMT` thunks, [`Error::NtStatus`]
/// when listing fails. A query that fails for one adapter leaves its field
/// `None` instead.
pub fn adapters() -> Result<Vec<Adapter>> {
    Ok(enumerate()?
        .iter()
        .map(|(open, info)| Adapter::query(open.handle(), info))
        .collect())
}

/// The adapter with this LUID, as [`adapters`] describes it.
///
/// # Errors
///
/// As [`adapters`]; [`Error::NoDevice`] when no adapter has the LUID.
pub fn adapter(luid: u64) -> Result<Adapter> {
    adapters()?
        .into_iter()
        .find(|a| a.luid == luid)
        .ok_or(Error::NoDevice)
}

/// One adapter, as the graphics kernel describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Adapter {
    /// The LUID (`HighPart << 32 | LowPart`), as DXGI's adapter `luid`.
    pub luid: u64,
    /// The driver's name for it (`DRIVER_DESCRIPTION`).
    pub name: Option<String>,
    /// The PCI ids of the first physical adapter.
    pub ids: Option<PciIds>,
    /// Where it sits on PCI (domain 0: WDDM does not report the segment).
    pub address: Option<PciAddress>,
    pub kind: AdapterKind,
    /// The WDDM version the kernel-mode driver implements, `(major, minor)`.
    pub wddm: Option<(u32, u32)>,
    /// The kernel-mode driver's version, as Device Manager shows it.
    pub driver: Option<DriverVersion>,
    /// Hardware-accelerated GPU scheduling (WDDM 2.7 and later).
    pub hags: Option<Hags>,
    pub segments: Option<Segments>,
    /// This process's budget in the adapter's own memory (VRAM).
    pub local: Option<Budget>,
    /// This process's budget in system memory the adapter reaches.
    pub non_local: Option<Budget>,
    /// The engines, by node ordinal.
    pub nodes: Vec<Node>,
    /// Physical adapters behind this one (more than 1: a linked adapter).
    pub physical_adapters: Option<u32>,
    /// Video present sources (0: no display).
    pub sources: u32,
    /// The Direct3D 12 user-mode driver (in the driver store).
    pub umd: Option<PathBuf>,
}

impl Adapter {
    fn query(h: Handle, info: &AdapterInfo) -> Adapter {
        let ids = query_value(h, qai::PHYSICALADAPTERDEVICEIDS, QueryDeviceIds::default())
            .ok()
            .map(|q| PciIds::from(q.ids));
        let address = query_value(h, qai::ADAPTERADDRESS, AdapterAddress::default())
            .ok()
            .and_then(pci_address);
        Adapter {
            luid: info.luid.to_u64(),
            name: query_value(
                h,
                qai::DRIVER_DESCRIPTION,
                DriverDescription { text: [0; 4096] },
            )
            .ok()
            .map(|d| wide(&d.text))
            .filter(|n| !n.is_empty()),
            ids,
            address,
            kind: AdapterKind(query_value(h, qai::ADAPTERTYPE, 0u32).unwrap_or(0)),
            wddm: query_value(h, qai::DRIVERVERSION, 0u32)
                .ok()
                .map(types::wddm),
            driver: query_value(h, qai::KMD_DRIVER_VERSION, 0u64)
                .ok()
                .filter(|&v| v != 0)
                .map(driver_version),
            hags: query_value(h, qai::WDDM_2_7_CAPS, 0u32).ok().map(|v| Hags {
                supported: v & wddm_2_7::HW_SCH_SUPPORTED != 0,
                enabled: v & wddm_2_7::HW_SCH_ENABLED != 0,
                enabled_by_default: v & wddm_2_7::HW_SCH_ENABLED_BY_DEFAULT != 0,
            }),
            segments: query_value(h, qai::GETSEGMENTSIZE, SegmentSizeInfo::default())
                .ok()
                .map(|s| Segments {
                    dedicated_video: s.dedicated_video,
                    dedicated_system: s.dedicated_system,
                    shared_system: s.shared_system,
                }),
            local: budget(h, segment_group::LOCAL).ok(),
            non_local: budget(h, segment_group::NON_LOCAL).ok(),
            nodes: nodes(h),
            physical_adapters: query_value(h, qai::PHYSICALADAPTERCOUNT, 0u32).ok(),
            sources: info.sources,
            umd: umd(h),
        }
    }

    /// Vendor and architecture by the PCI ids.
    #[must_use]
    pub fn gpu(&self) -> Option<pci::Gpu> {
        self.ids.map(|i| pci::Gpu::from_pci(i.vendor, i.device))
    }

    /// The same GPU as [`pci::bar`](crate::pci::bar) scanned it (BARs,
    /// link, resizable BAR), found by PCI location, else by ids.
    #[must_use]
    pub fn bar(&self) -> Option<&'static pci::bar::Gpu> {
        let ids = self.ids?;
        pci::bar::find(ids.vendor, ids.device, self.address)
    }

    /// Whether Vulkan's `VkPhysicalDeviceIDProperties::deviceLUID` names
    /// this adapter.
    #[must_use]
    pub fn matches_vulkan(&self, device_luid: [u8; 8]) -> bool {
        Luid::from_bytes(device_luid).to_u64() == self.luid
    }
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

fn budget(h: Handle, group: u32) -> Result<Budget> {
    let f = kmt()?
        .query_video_memory_info
        .ok_or_else(|| Error::Unsupported("D3DKMTQueryVideoMemoryInfo".into()))?;
    let mut q = QueryVideoMemoryInfo {
        process: core::ptr::null_mut(),
        adapter: h,
        group,
        budget: 0,
        usage: 0,
        reservation: 0,
        available_for_reservation: 0,
        physical_adapter: 0,
    };
    // SAFETY: a null process handle is the calling process; no other pointers.
    kmt::check(unsafe { f.call(&mut q) })?;
    Ok(Budget {
        budget: q.budget,
        usage: q.usage,
        reservation: q.reservation,
        available_for_reservation: q.available_for_reservation,
    })
}

/// Node metadata by ordinal until the kernel rejects one (it has no count
/// of its own outside the driver caps).
fn nodes(h: Handle) -> Vec<Node> {
    (0..64)
        .map_while(|ordinal| {
            let m = query_value(
                h,
                qai::NODEMETADATA,
                NodeMetadata {
                    node_and_adapter: ordinal,
                    engine: 0,
                    name: [0; 32],
                    flags: 0,
                    gpu_mmu: 0,
                    io_mmu: 0,
                },
            )
            .ok()?;
            let name = m.name;
            Some(Node {
                ordinal,
                engine: NodeEngine::from_raw(m.engine),
                name: wide(&name),
                gpu_mmu: m.gpu_mmu != 0,
                io_mmu: m.io_mmu != 0,
            })
        })
        .collect()
}

fn umd(h: Handle) -> Option<PathBuf> {
    let mut f = UmdFileName {
        version: types::umd::DX12,
        name: [0; 260],
    };
    query(h, qai::UMDRIVERNAME, &mut f).ok()?;
    let name = wide(&f.name);
    (!name.is_empty()).then(|| PathBuf::from(name))
}

/// PCI ids, as the graphics kernel reports them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PciIds {
    pub vendor: u32,
    pub device: u32,
    pub subsystem_vendor: u32,
    pub subsystem: u32,
    pub revision: u32,
}

impl From<DeviceIds> for PciIds {
    fn from(i: DeviceIds) -> Self {
        PciIds {
            vendor: i.vendor,
            device: i.device,
            subsystem_vendor: i.sub_vendor,
            subsystem: i.sub_system,
            revision: i.revision,
        }
    }
}

/// What kind of adapter (`D3DKMT_ADAPTERTYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AdapterKind(pub u32);

impl AdapterKind {
    /// Runs rendering (and compute) work.
    #[must_use]
    pub fn render(self) -> bool {
        self.0 & adapter_type::RENDER_SUPPORTED != 0
    }
    /// Drives displays.
    #[must_use]
    pub fn display(self) -> bool {
        self.0 & adapter_type::DISPLAY_SUPPORTED != 0
    }
    /// A software adapter (the Basic Render Driver, WARP).
    #[must_use]
    pub fn software(self) -> bool {
        self.0 & adapter_type::SOFTWARE_DEVICE != 0
    }
    /// The discrete GPU of a hybrid laptop.
    #[must_use]
    pub fn hybrid_discrete(self) -> bool {
        self.0 & adapter_type::HYBRID_DISCRETE != 0
    }
    /// The integrated GPU of a hybrid laptop.
    #[must_use]
    pub fn hybrid_integrated(self) -> bool {
        self.0 & adapter_type::HYBRID_INTEGRATED != 0
    }
    /// A GPU a virtual machine sees through the host (GPU-PV).
    #[must_use]
    pub fn paravirtualized(self) -> bool {
        self.0 & adapter_type::PARAVIRTUALIZED != 0
    }
    /// A compute-only (MCDM) adapter: an NPU or compute accelerator.
    #[must_use]
    pub fn compute_only(self) -> bool {
        self.0 & adapter_type::COMPUTE_ONLY != 0
    }
}

impl fmt::Display for AdapterKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = [
            (self.render(), "render"),
            (self.display(), "display"),
            (self.software(), "software"),
            (self.hybrid_discrete(), "hybrid discrete"),
            (self.hybrid_integrated(), "hybrid integrated"),
            (self.paravirtualized(), "paravirtualized"),
            (self.compute_only(), "compute only"),
        ];
        let set: Vec<&str> = names
            .iter()
            .filter(|(on, _)| *on)
            .map(|(_, n)| *n)
            .collect();
        if set.is_empty() {
            f.write_str("none")
        } else {
            f.write_str(&set.join(", "))
        }
    }
}

/// Hardware-accelerated GPU scheduling (HAGS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Hags {
    /// The driver can schedule on the GPU.
    pub supported: bool,
    /// It does now (the Windows setting).
    pub enabled: bool,
    /// Windows turns it on for this driver by default.
    pub enabled_by_default: bool,
}

/// Memory segment sizes, in bytes (`D3DKMT_SEGMENTSIZEINFO`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Segments {
    /// The adapter's own memory (VRAM; an integrated GPU's carve-out).
    pub dedicated_video: u64,
    /// System memory reserved for the adapter at boot.
    pub dedicated_system: u64,
    /// System memory the adapter may share.
    pub shared_system: u64,
}

/// This process's video memory budget in one segment group, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Budget {
    /// What the OS lets this process use now.
    pub budget: u64,
    pub usage: u64,
    pub reservation: u64,
    pub available_for_reservation: u64,
}

/// One engine (node) of the adapter.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Node {
    /// The node ordinal work is submitted to.
    pub ordinal: u32,
    pub engine: NodeEngine,
    /// The driver's name for it (`"Compute_0"`, `"Copy"`, …).
    pub name: String,
    /// Works with GPU virtual addresses.
    pub gpu_mmu: bool,
    /// Translates through the IOMMU.
    pub io_mmu: bool,
}

/// What an engine is for (`DXGK_ENGINE_TYPE`). Compute engines have no
/// type of their own: drivers list them as [`Other`](Self::Other) or
/// [`ThreeD`](Self::ThreeD), the name tells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeEngine {
    Other,
    ThreeD,
    VideoDecode,
    VideoEncode,
    VideoProcessing,
    SceneAssembly,
    Copy,
    Overlay,
    Crypto,
    /// A value newer than this list.
    Unknown(u32),
}

impl NodeEngine {
    fn from_raw(v: u32) -> NodeEngine {
        match v {
            engine::OTHER => NodeEngine::Other,
            engine::THREE_D => NodeEngine::ThreeD,
            engine::VIDEO_DECODE => NodeEngine::VideoDecode,
            engine::VIDEO_ENCODE => NodeEngine::VideoEncode,
            engine::VIDEO_PROCESSING => NodeEngine::VideoProcessing,
            engine::SCENE_ASSEMBLY => NodeEngine::SceneAssembly,
            engine::COPY => NodeEngine::Copy,
            engine::OVERLAY => NodeEngine::Overlay,
            engine::CRYPTO => NodeEngine::Crypto,
            v => NodeEngine::Unknown(v),
        }
    }
}

impl fmt::Display for NodeEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NodeEngine::Other => f.write_str("other"),
            NodeEngine::ThreeD => f.write_str("3D"),
            NodeEngine::VideoDecode => f.write_str("video decode"),
            NodeEngine::VideoEncode => f.write_str("video encode"),
            NodeEngine::VideoProcessing => f.write_str("video processing"),
            NodeEngine::SceneAssembly => f.write_str("scene assembly"),
            NodeEngine::Copy => f.write_str("copy"),
            NodeEngine::Overlay => f.write_str("overlay"),
            NodeEngine::Crypto => f.write_str("crypto"),
            NodeEngine::Unknown(v) => write!(f, "engine type {v}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_versions_read_like_device_manager() {
        let v = (32u64 << 48) | (101 << 16) | 0x1AE1; // 6881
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
    fn adapter_kinds_name_their_bits() {
        let k = AdapterKind(adapter_type::RENDER_SUPPORTED | adapter_type::DISPLAY_SUPPORTED);
        assert_eq!(k.to_string(), "render, display");
        assert_eq!(AdapterKind(0).to_string(), "none");
    }

    /// Every Windows has at least one adapter: the GPU, or else the Basic
    /// Render Driver. Each can be opened again by its LUID.
    #[test]
    fn every_adapter_lists_and_reopens() {
        let all = adapters().expect("D3DKMT");
        assert!(
            !all.is_empty(),
            "no adapter, not even the Basic Render Driver"
        );
        for a in &all {
            OpenAdapter::from_luid(a.luid).expect("open by LUID");
            assert_eq!(adapter(a.luid).map(|b| b.luid), Ok(a.luid));
        }
        assert_eq!(adapter(u64::MAX).map(|a| a.luid), Err(Error::NoDevice));
    }

    /// Vulkan's `deviceLUID` finds the same GPU among the WDDM adapters,
    /// with the same PCI ids.
    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_luids_name_wddm_adapters() {
        let all = adapters().expect("D3DKMT");
        let loader = crate::vulkan::loader::probe();
        // Every Vulkan 1.1 driver on Windows reports a valid LUID.
        assert!(
            loader.devices().is_empty() || loader.devices().iter().any(|d| d.luid.is_some()),
            "Vulkan devices without a LUID: {loader}"
        );
        for d in loader.devices() {
            let Some(luid) = d.luid else { continue };
            let a = all
                .iter()
                .find(|a| a.matches_vulkan(luid))
                .unwrap_or_else(|| panic!("Vulkan device {} has no WDDM adapter", d.name));
            if let Some(ids) = a.ids {
                assert_eq!(
                    (ids.vendor, ids.device),
                    (d.vendor_id, d.device_id),
                    "{}",
                    d.name
                );
            }
        }
    }
}
