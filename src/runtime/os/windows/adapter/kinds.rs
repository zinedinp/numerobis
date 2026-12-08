//! The public values an [`Adapter`](super::Adapter) is made of, each
//! from the raw form the kernel reports.

use std::fmt;
use std::path::PathBuf;

use crate::runtime::os::windows::types::{
    DeviceIds, EngineType, UmdVersion, adapter_type, node_flags, wddm_2_0, wddm_2_7,
};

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
    fn has(self, bit: u32) -> bool {
        self.0 & bit != 0
    }

    /// Runs rendering (and compute) work.
    #[must_use]
    pub fn render(self) -> bool {
        self.has(adapter_type::RENDER_SUPPORTED)
    }
    /// Drives displays.
    #[must_use]
    pub fn display(self) -> bool {
        self.has(adapter_type::DISPLAY_SUPPORTED)
    }
    /// A software adapter (the Basic Render Driver, WARP).
    #[must_use]
    pub fn software(self) -> bool {
        self.has(adapter_type::SOFTWARE_DEVICE)
    }
    /// The discrete GPU of a hybrid system.
    #[must_use]
    pub fn hybrid_discrete(self) -> bool {
        self.has(adapter_type::HYBRID_DISCRETE)
    }
    /// The integrated GPU of a hybrid system.
    #[must_use]
    pub fn hybrid_integrated(self) -> bool {
        self.has(adapter_type::HYBRID_INTEGRATED)
    }
    /// A GPU a virtual machine sees through the host (GPU-PV).
    #[must_use]
    pub fn paravirtualized(self) -> bool {
        self.has(adapter_type::PARAVIRTUALIZED)
    }
    /// A compute-only (MCDM) adapter: an NPU or compute accelerator.
    #[must_use]
    pub fn compute_only(self) -> bool {
        self.has(adapter_type::COMPUTE_ONLY)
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

impl Hags {
    pub(crate) fn from_raw(v: u32) -> Hags {
        Hags {
            supported: v & wddm_2_7::HW_SCH_SUPPORTED != 0,
            enabled: v & wddm_2_7::HW_SCH_ENABLED != 0,
            enabled_by_default: v & wddm_2_7::HW_SCH_ENABLED_BY_DEFAULT != 0,
        }
    }
}

/// How the GPU addresses memory (`D3DKMT_WDDM_2_0_CAPS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryModel {
    /// `GpuMmu`: the GPU translates its own virtual addresses, and a process
    /// reserves and maps GPU VA ranges (discrete GPUs).
    pub gpu_mmu: bool,
    /// `IoMmu`: the GPU uses the CPU's addresses through the IOMMU.
    pub io_mmu: bool,
    /// 64-bit atomics in GPU memory.
    pub atomics_64bit: bool,
}

impl MemoryModel {
    pub(crate) fn from_raw(v: u32) -> MemoryModel {
        MemoryModel {
            gpu_mmu: v & wddm_2_0::GPU_MMU_SUPPORTED != 0,
            io_mmu: v & wddm_2_0::IO_MMU_SUPPORTED != 0,
            atomics_64bit: v & wddm_2_0::SUPPORT_64BIT_ATOMICS != 0,
        }
    }
}

impl fmt::Display for MemoryModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let model = match (self.gpu_mmu, self.io_mmu) {
            (true, true) => "GpuMmu and IoMmu",
            (true, false) => "GpuMmu",
            (false, true) => "IoMmu",
            (false, false) => "no GPU virtual memory",
        };
        f.write_str(model)?;
        if self.atomics_64bit {
            f.write_str(", 64-bit atomics")?;
        }
        Ok(())
    }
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

/// One physical adapter behind an adapter (more than one: linked GPUs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Physical {
    /// The physical adapter index.
    pub index: u32,
    pub ids: Option<PciIds>,
    /// This process's budget in its own memory (VRAM).
    pub local: Option<Budget>,
    /// This process's budget in system memory it reaches.
    pub non_local: Option<Budget>,
}

/// One engine (node) of the adapter.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Node {
    /// The physical adapter it belongs to.
    pub physical: u32,
    /// The node ordinal work is submitted to.
    pub ordinal: u32,
    pub engine: NodeEngine,
    /// The driver's name for it (`"Compute"`, `"GSC"`, …); often empty.
    pub name: String,
    pub flags: NodeFlags,
    /// Works with GPU virtual addresses.
    pub gpu_mmu: bool,
    /// Translates through the IOMMU.
    pub io_mmu: bool,
}

/// What a node can do (`DXGK_NODEMETADATA_FLAGS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NodeFlags(pub u32);

impl NodeFlags {
    fn has(self, bit: u32) -> bool {
        self.0 & bit != 0
    }

    /// The engine schedules contexts itself.
    #[must_use]
    pub fn context_scheduling(self) -> bool {
        self.has(node_flags::CONTEXT_SCHEDULING_SUPPORTED)
    }
    #[must_use]
    pub fn ring_buffer_fence_release(self) -> bool {
        self.has(node_flags::RING_BUFFER_FENCE_RELEASE)
    }
    #[must_use]
    pub fn tracked_workload(self) -> bool {
        self.has(node_flags::SUPPORT_TRACKED_WORKLOAD)
    }
    /// Hardware queues on it take user-mode submission.
    #[must_use]
    pub fn user_mode_submission(self) -> bool {
        self.has(node_flags::USER_MODE_SUBMISSION)
    }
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
    pub(crate) fn from_raw(v: u32) -> NodeEngine {
        let Some(t) = EngineType::from_raw(v) else {
            return NodeEngine::Unknown(v);
        };
        match t {
            EngineType::Other => NodeEngine::Other,
            EngineType::ThreeD => NodeEngine::ThreeD,
            EngineType::VideoDecode => NodeEngine::VideoDecode,
            EngineType::VideoEncode => NodeEngine::VideoEncode,
            EngineType::VideoProcessing => NodeEngine::VideoProcessing,
            EngineType::SceneAssembly => NodeEngine::SceneAssembly,
            EngineType::Copy => NodeEngine::Copy,
            EngineType::Overlay => NodeEngine::Overlay,
            EngineType::Crypto => NodeEngine::Crypto,
        }
    }
}

impl fmt::Display for NodeEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            NodeEngine::Other => "other",
            NodeEngine::ThreeD => "3D",
            NodeEngine::VideoDecode => "video decode",
            NodeEngine::VideoEncode => "video encode",
            NodeEngine::VideoProcessing => "video processing",
            NodeEngine::SceneAssembly => "scene assembly",
            NodeEngine::Copy => "copy",
            NodeEngine::Overlay => "overlay",
            NodeEngine::Crypto => "crypto",
            NodeEngine::Unknown(v) => return write!(f, "engine type {v}"),
        })
    }
}

/// The Direct3D version a user-mode driver serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UmdApi {
    D3D9,
    D3D10,
    D3D11,
    D3D12,
}

impl UmdApi {
    pub(crate) fn from_version(v: UmdVersion) -> UmdApi {
        match v {
            UmdVersion::Dx9 => UmdApi::D3D9,
            UmdVersion::Dx10 => UmdApi::D3D10,
            UmdVersion::Dx11 => UmdApi::D3D11,
            UmdVersion::Dx12 => UmdApi::D3D12,
        }
    }
}

impl fmt::Display for UmdApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            UmdApi::D3D9 => "D3D9",
            UmdApi::D3D10 => "D3D10",
            UmdApi::D3D11 => "D3D11",
            UmdApi::D3D12 => "D3D12",
        })
    }
}

/// A user-mode driver of the adapter (in the driver store).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UserModeDriver {
    pub api: UmdApi,
    pub path: PathBuf,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_kinds_name_their_bits() {
        let k = AdapterKind(adapter_type::RENDER_SUPPORTED | adapter_type::DISPLAY_SUPPORTED);
        assert_eq!(k.to_string(), "render, display");
        assert_eq!(AdapterKind(0).to_string(), "none");
    }

    #[test]
    fn raw_bits_become_named_flags() {
        let h = Hags::from_raw(wddm_2_7::HW_SCH_SUPPORTED | wddm_2_7::HW_SCH_ENABLED);
        assert!(h.supported && h.enabled && !h.enabled_by_default);
        let n = NodeFlags(node_flags::USER_MODE_SUBMISSION);
        assert!(n.user_mode_submission() && !n.context_scheduling());
    }

    #[test]
    fn engines_read_back_or_stay_unknown() {
        assert_eq!(NodeEngine::from_raw(6), NodeEngine::Copy);
        assert_eq!(NodeEngine::from_raw(42).to_string(), "engine type 42");
    }
}
