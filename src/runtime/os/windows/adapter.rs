//! The adapters WDDM's graphics kernel knows, as it describes them: LUID,
//! PCI ids and location, kind, WDDM and driver versions, hardware
//! scheduling, segment sizes, the physical adapters with this process's
//! memory budgets, the engines (nodes) and the user-mode drivers.
//! Vendor-neutral: the same queries on every GPU.
//!
//! - here: opening ([`OpenAdapter`]), listing ([`adapters`]) and the
//!   [`Adapter`] they add up to;
//! - [`read`]: one reader per query;
//! - [`kinds`]: the public values.
//!
//! The LUID is the key to the other views of the same adapter: DXGI's
//! `luid` and Vulkan's `deviceLUID` hold the same value
//! ([`Adapter::matches_vulkan`]); the PCI location leads to
//! [`pci::bar`](crate::pci::bar) ([`Adapter::bar`]).

use super::kmt::{self, kmt, status};
use super::types::{
    AdapterInfo, CloseAdapter, EnumAdapters2, EnumAdapters3, Handle, Luid, OpenAdapterFromLuid,
    filter,
};
use crate::pci::{self, DriverVersion, PciAddress};
use crate::runtime::error::{Error, Result};

pub(crate) mod kinds;
mod read;

pub use kinds::{
    AdapterKind, Budget, Hags, MemoryModel, Node, NodeEngine, NodeFlags, PciIds, Physical,
    Segments, UmdApi, UserModeDriver,
};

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
        kmt::check(unsafe { kmt()?.adapter.open_adapter_from_luid.call(&mut open) })?;
        Ok(OpenAdapter(open.adapter))
    }

    pub(crate) fn handle(&self) -> Handle {
        self.0
    }

    /// [`Adapter::memory_model`] of this adapter.
    pub(crate) fn memory_model(&self) -> Option<MemoryModel> {
        read::memory_model(self.0)
    }
}

impl Drop for OpenAdapter {
    fn drop(&mut self) {
        if let Ok(k) = kmt() {
            let mut close = CloseAdapter { adapter: self.0 };
            // SAFETY: a plain struct; the handle is ours and closed once.
            let _ = unsafe { k.adapter.close_adapter.call(&mut close) };
        }
    }
}

/// One listing call: `count` in (entries at `out`, or 0 with `out` null to
/// count), the number listed out. `EnumAdapters3` where there is one, so
/// that compute-only and display-only adapters are listed too.
fn list(count: &mut u32, out: *mut AdapterInfo) -> Result<i32> {
    let k = &kmt()?.adapter;
    let status = if let Some(e3) = k.enum_adapters3 {
        let mut e = EnumAdapters3 {
            filter: filter::INCLUDE_COMPUTE_ONLY | filter::INCLUDE_DISPLAY_ONLY,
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
    };
    Ok(status)
}

/// The adapters, each opened. An adapter can arrive between counting and
/// listing: then it counts again.
fn enumerate() -> Result<Vec<(OpenAdapter, AdapterInfo)>> {
    for _ in 0..4 {
        let mut count = 0;
        kmt::check(list(&mut count, core::ptr::null_mut())?)?;
        let mut infos = vec![AdapterInfo::default(); count as usize];
        let s = list(&mut count, infos.as_mut_ptr())?;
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
/// compute-only (MCDM) and display-only ones where Windows can list them
/// (Windows 10 2004 and later), and software adapters such as the Basic
/// Render Driver.
///
/// # Errors
///
/// [`Error::Unsupported`] without the `D3DKMT` thunks, [`Error::NtStatus`]
/// when listing fails. A query that fails for one adapter leaves its field
/// `None` (or empty) instead.
pub fn adapters() -> Result<Vec<Adapter>> {
    Ok(enumerate()?
        .iter()
        .map(|(open, info)| Adapter::read(open.handle(), info))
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
    /// Where it sits on PCI (domain 0: WDDM does not report the segment).
    pub address: Option<PciAddress>,
    pub kind: AdapterKind,
    /// The WDDM version the kernel-mode driver implements, `(major, minor)`.
    pub wddm: Option<(u32, u32)>,
    /// The kernel-mode driver's version, as Device Manager shows it.
    pub driver: Option<DriverVersion>,
    /// Hardware-accelerated GPU scheduling (WDDM 2.7 and later).
    pub hags: Option<Hags>,
    /// `GpuMmu` or `IoMmu` (WDDM 2.0 and later).
    pub memory_model: Option<MemoryModel>,
    pub segments: Option<Segments>,
    /// The physical adapters (one, unless GPUs are linked).
    pub physical: Vec<Physical>,
    /// The engines of every physical adapter, by node ordinal.
    pub nodes: Vec<Node>,
    /// Video present sources (0: no display).
    pub sources: u32,
    /// The user-mode drivers, oldest API first.
    pub umd: Vec<UserModeDriver>,
}

impl Adapter {
    fn read(h: Handle, info: &AdapterInfo) -> Adapter {
        let count = read::physical_count(h);
        Adapter {
            luid: info.luid.to_u64(),
            name: read::name(h),
            address: read::address(h),
            kind: read::kind(h),
            wddm: read::wddm(h),
            driver: read::driver(h),
            hags: read::hags(h),
            memory_model: read::memory_model(h),
            segments: read::segments(h),
            physical: read::physical(h, count),
            nodes: read::nodes(h, count),
            sources: info.sources,
            umd: read::umds(h),
        }
    }

    /// The PCI ids of the first physical adapter.
    #[must_use]
    pub fn ids(&self) -> Option<PciIds> {
        self.physical.first()?.ids
    }

    /// The user-mode driver for `api`.
    #[must_use]
    pub fn umd(&self, api: UmdApi) -> Option<&std::path::Path> {
        self.umd
            .iter()
            .find(|u| u.api == api)
            .map(|u| u.path.as_path())
    }

    /// [`driver`](Self::driver) as the vendor's tools count it (NVIDIA
    /// `621.47`, Intel `101.9175`); `None` where it does not follow from the
    /// INF numbering.
    #[must_use]
    pub fn vendor_driver(&self) -> Option<DriverVersion> {
        let vendor = pci::Vendor::from_pci(self.ids()?.vendor);
        pci::vendor_driver_version(vendor, self.driver?)
    }

    /// Vendor and architecture by the PCI ids.
    #[must_use]
    pub fn gpu(&self) -> Option<pci::Gpu> {
        self.ids().map(|i| pci::Gpu::from_pci(i.vendor, i.device))
    }

    /// The same GPU as [`pci::bar`](crate::pci::bar) scanned it (BARs,
    /// link, resizable BAR), found by PCI location, else by ids.
    #[must_use]
    pub fn bar(&self) -> Option<&'static pci::bar::Gpu> {
        let ids = self.ids()?;
        pci::bar::find(ids.vendor, ids.device, self.address)
    }

    /// Whether Vulkan's `VkPhysicalDeviceIDProperties::deviceLUID` names
    /// this adapter.
    #[must_use]
    pub fn matches_vulkan(&self, device_luid: [u8; 8]) -> bool {
        Luid::from_bytes(device_luid).to_u64() == self.luid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Each physical adapter is listed once, in order, and every node names
    /// one of them.
    #[test]
    fn nodes_belong_to_listed_physical_adapters() {
        for a in adapters().expect("D3DKMT") {
            let indices: Vec<u32> = a.physical.iter().map(|p| p.index).collect();
            assert!(!indices.is_empty(), "{:?}", a.name);
            assert!(indices.iter().enumerate().all(|(i, &p)| p as usize == i));
            assert!(a.nodes.iter().all(|n| indices.contains(&n.physical)));
        }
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
            if let Some(ids) = a.ids() {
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
