//! Listing, opening and querying adapters: `EnumAdapters2/3`,
//! `OpenAdapterFromLuid`, `CloseAdapter`, `QueryAdapterInfo` with the
//! payloads used here, and `QueryVideoMemoryInfo`.

use core::ffi::c_void;

use super::{Handle, Luid, Plain};

/// `D3DKMT_ADAPTERINFO`, one entry of [`EnumAdapters2`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AdapterInfo {
    /// `hAdapter`, open until [`CloseAdapter`].
    pub(crate) adapter: Handle,
    pub(crate) luid: Luid,
    /// `NumOfSources`: video present sources (0 on a compute-only adapter).
    pub(crate) sources: u32,
    /// `bPrecisePresentRegionsPreferred` (`BOOL`).
    pub(crate) precise_present_regions: i32,
}

/// `D3DKMT_ENUMADAPTERS2`: with `adapters` null the thunk only counts.
/// Lists neither compute-only nor display-only adapters.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct EnumAdapters2 {
    pub(crate) count: u32,
    pub(crate) adapters: *mut AdapterInfo,
}

/// `D3DKMT_ENUMADAPTERS3`: [`EnumAdapters2`] with a filter that adds
/// compute-only (MCDM) and display-only adapters.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct EnumAdapters3 {
    /// `D3DKMT_ENUMADAPTERS_FILTER`, [`filter`] bits.
    pub(crate) filter: u64,
    pub(crate) count: u32,
    pub(crate) adapters: *mut AdapterInfo,
}

/// Bits of `D3DKMT_ENUMADAPTERS_FILTER`.
pub(crate) mod filter {
    pub(crate) const INCLUDE_COMPUTE_ONLY: u64 = 1 << 0;
    pub(crate) const INCLUDE_DISPLAY_ONLY: u64 = 1 << 1;
}

/// `D3DKMT_OPENADAPTERFROMLUID`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct OpenAdapterFromLuid {
    pub(crate) luid: Luid,
    /// `hAdapter`, out.
    pub(crate) adapter: Handle,
}

/// `D3DKMT_CLOSEADAPTER`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct CloseAdapter {
    pub(crate) adapter: Handle,
}

/// `D3DKMT_QUERYADAPTERINFO`: `data` points at the payload [`Qai`] names.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct QueryAdapterInfo {
    pub(crate) adapter: Handle,
    /// `Type`, a [`Qai`].
    pub(crate) kind: u32,
    pub(crate) data: *mut c_void,
    pub(crate) size: u32,
}

/// `KMTQUERYADAPTERINFOTYPE` values used here, each with its payload. The
/// enum has gaps, so the values are spelled out, not counted.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qai {
    /// The kernel-mode driver's own data (layout is the vendor's).
    UmDriverPrivate = 0,
    /// [`UmdFileName`].
    UmDriverName = 1,
    /// [`SegmentSizeInfo`].
    GetSegmentSize = 3,
    /// [`AdapterAddress`].
    AdapterAddress = 6,
    /// `D3DKMT_DRIVERVERSION`, a `u32` ([`wddm`]).
    DriverVersion = 13,
    /// `D3DKMT_ADAPTERTYPE`, a `u32` of [`adapter_type`] bits.
    AdapterType = 15,
    /// `D3DKMT_WDDM_2_0_CAPS`, a `u32` of [`wddm_2_0`] bits.
    Wddm20Caps = 24,
    /// [`NodeMetadata`].
    NodeMetadata = 25,
    /// `D3DKMT_PHYSICAL_ADAPTER_COUNT`, a `u32`.
    PhysicalAdapterCount = 30,
    /// [`QueryDeviceIds`].
    PhysicalAdapterDeviceIds = 31,
    /// `D3DKMT_KMD_DRIVER_VERSION`, a `u64` (four 16-bit parts, as in `32.0.101.6881`).
    KmdDriverVersion = 49,
    /// [`DriverDescription`].
    DriverDescription = 65,
    /// `D3DKMT_WDDM_2_7_CAPS`, a `u32` of [`wddm_2_7`] bits.
    Wddm27Caps = 70,
}

impl Qai {
    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// `KMTUMDVERSION`: which user-mode driver [`Qai::UmDriverName`] names.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UmdVersion {
    Dx9 = 0,
    Dx10 = 1,
    Dx11 = 2,
    Dx12 = 3,
}

impl UmdVersion {
    pub(crate) const ALL: [UmdVersion; 4] = [Self::Dx9, Self::Dx10, Self::Dx11, Self::Dx12];

    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// `D3DKMT_UMDFILENAMEINFO`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct UmdFileName {
    /// `Version`, an [`UmdVersion`].
    pub(crate) version: u32,
    /// `UmdFileName`, NUL-terminated (`MAX_PATH`).
    pub(crate) name: [u16; 260],
}

/// `D3DKMT_SEGMENTSIZEINFO`, in bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SegmentSizeInfo {
    pub(crate) dedicated_video: u64,
    pub(crate) dedicated_system: u64,
    pub(crate) shared_system: u64,
}

/// `D3DKMT_ADAPTERADDRESS`: the PCI location.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct AdapterAddress {
    pub(crate) bus: u32,
    pub(crate) device: u32,
    pub(crate) function: u32,
}

/// `D3DKMT_DEVICE_IDS`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DeviceIds {
    pub(crate) vendor: u32,
    pub(crate) device: u32,
    pub(crate) sub_vendor: u32,
    pub(crate) sub_system: u32,
    pub(crate) revision: u32,
    /// `BusType`.
    pub(crate) bus: u32,
}

/// `D3DKMT_QUERY_DEVICE_IDS`: the PCI ids of one physical adapter of a
/// (possibly linked) adapter.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct QueryDeviceIds {
    /// `PhysicalAdapterIndex`, in.
    pub(crate) physical_adapter: u32,
    pub(crate) ids: DeviceIds,
}

/// `D3DKMT_DRIVER_DESCRIPTION`: the adapter's name as the driver gives it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DriverDescription {
    /// NUL-terminated.
    pub(crate) text: [u16; 4096],
}

/// `DXGK_ENGINE_TYPE`, in [`NodeMetadata`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngineType {
    Other = 0,
    ThreeD = 1,
    VideoDecode = 2,
    VideoEncode = 3,
    VideoProcessing = 4,
    SceneAssembly = 5,
    Copy = 6,
    Overlay = 7,
    Crypto = 8,
}

impl EngineType {
    const ALL: [EngineType; 9] = [
        Self::Other,
        Self::ThreeD,
        Self::VideoDecode,
        Self::VideoEncode,
        Self::VideoProcessing,
        Self::SceneAssembly,
        Self::Copy,
        Self::Overlay,
        Self::Crypto,
    ];

    /// The engine type the kernel wrote, `None` for one newer than this list.
    pub(crate) fn from_raw(v: u32) -> Option<EngineType> {
        Self::ALL.into_iter().find(|e| *e as u32 == v)
    }
}

/// `D3DKMT_NODEMETADATA` with its `DXGK_NODEMETADATA` inlined: what one
/// engine (node) of the adapter is. Both are byte-packed in the SDK (78
/// bytes, no tail padding), which the documentation does not say.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NodeMetadata {
    /// `NodeOrdinalAndAdapterIndex`, in: node ordinal in the low 16 bits,
    /// physical adapter index in the high 16.
    pub(crate) node_and_adapter: u32,
    /// `EngineType`, an [`EngineType`].
    pub(crate) engine: u32,
    /// `FriendlyName`, NUL-terminated.
    pub(crate) name: [u16; 32],
    /// `DXGK_NODEMETADATA_FLAGS`, [`node_flags`] bits.
    pub(crate) flags: u32,
    /// `GpuMmuSupported` (`BOOLEAN`).
    pub(crate) gpu_mmu: u8,
    /// `IoMmuSupported` (`BOOLEAN`).
    pub(crate) io_mmu: u8,
}

impl NodeMetadata {
    /// The query for node `ordinal` of physical adapter `physical`.
    pub(crate) fn ask(ordinal: u32, physical: u32) -> NodeMetadata {
        NodeMetadata {
            node_and_adapter: (physical << 16) | (ordinal & 0xFFFF),
            engine: 0,
            name: [0; 32],
            flags: 0,
            gpu_mmu: 0,
            io_mmu: 0,
        }
    }
}

/// Bits of `DXGK_NODEMETADATA_FLAGS`.
pub(crate) mod node_flags {
    /// The engine schedules contexts itself (no software scheduler).
    pub(crate) const CONTEXT_SCHEDULING_SUPPORTED: u32 = 1 << 0;
    pub(crate) const RING_BUFFER_FENCE_RELEASE: u32 = 1 << 1;
    pub(crate) const SUPPORT_TRACKED_WORKLOAD: u32 = 1 << 2;
    /// Hardware queues on the engine take user-mode submission.
    pub(crate) const USER_MODE_SUBMISSION: u32 = 1 << 3;
}

/// Bits of `D3DKMT_ADAPTERTYPE` (the order of the documented bit-fields).
pub(crate) mod adapter_type {
    pub(crate) const RENDER_SUPPORTED: u32 = 1 << 0;
    pub(crate) const DISPLAY_SUPPORTED: u32 = 1 << 1;
    pub(crate) const SOFTWARE_DEVICE: u32 = 1 << 2;
    pub(crate) const POST_DEVICE: u32 = 1 << 3;
    pub(crate) const HYBRID_DISCRETE: u32 = 1 << 4;
    pub(crate) const HYBRID_INTEGRATED: u32 = 1 << 5;
    pub(crate) const INDIRECT_DISPLAY_DEVICE: u32 = 1 << 6;
    pub(crate) const PARAVIRTUALIZED: u32 = 1 << 7;
    pub(crate) const ACG_SUPPORTED: u32 = 1 << 8;
    pub(crate) const SUPPORT_SET_TIMINGS_FROM_VIDPN: u32 = 1 << 9;
    pub(crate) const DETACHABLE: u32 = 1 << 10;
    pub(crate) const COMPUTE_ONLY: u32 = 1 << 11;
    pub(crate) const PROTOTYPE: u32 = 1 << 12;
    pub(crate) const RUNTIME_POWER_MANAGEMENT: u32 = 1 << 13;
}

/// Bits of `D3DKMT_WDDM_2_0_CAPS`: the memory model and a few features.
pub(crate) mod wddm_2_0 {
    pub(crate) const SUPPORT_64BIT_ATOMICS: u32 = 1 << 0;
    /// The GPU translates its own virtual addresses: processes reserve and
    /// map GPU VA ranges.
    pub(crate) const GPU_MMU_SUPPORTED: u32 = 1 << 1;
    /// The GPU uses the CPU's addresses through the IOMMU.
    pub(crate) const IO_MMU_SUPPORTED: u32 = 1 << 2;
    pub(crate) const FLIP_OVERWRITE_SUPPORTED: u32 = 1 << 3;
    pub(crate) const SUPPORT_CONTEXTLESS_PRESENT: u32 = 1 << 4;
    pub(crate) const SUPPORT_SURPRISE_REMOVAL: u32 = 1 << 5;
}

/// Bits of `D3DKMT_WDDM_2_7_CAPS`: hardware-accelerated GPU scheduling (HAGS).
pub(crate) mod wddm_2_7 {
    pub(crate) const HW_SCH_SUPPORTED: u32 = 1 << 0;
    pub(crate) const HW_SCH_ENABLED: u32 = 1 << 1;
    pub(crate) const HW_SCH_ENABLED_BY_DEFAULT: u32 = 1 << 2;
    pub(crate) const INDEPENDENT_VIDPN_VSYNC_CONTROL: u32 = 1 << 3;
}

/// `D3DKMT_DRIVERVERSION` (`KMT_DRIVERVERSION_WDDM_2_7` is 2700) as
/// `(major, minor)`; `WDDM_1_1_PRERELEASE` (1102) reads as 1.1.
pub(crate) fn wddm(version: u32) -> (u32, u32) {
    (version / 1000, version % 1000 / 100)
}

/// `D3DKMT_MEMORY_SEGMENT_GROUP`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SegmentGroup {
    /// Memory on the adapter (VRAM).
    Local = 0,
    /// System memory the adapter reaches over the bus.
    NonLocal = 1,
}

impl SegmentGroup {
    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// `D3DKMT_QUERYVIDEOMEMORYINFO`: this process's budget in one segment group.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct QueryVideoMemoryInfo {
    /// `hProcess`; null is the calling process.
    pub(crate) process: *mut c_void,
    pub(crate) adapter: Handle,
    /// `MemorySegmentGroup`, a [`SegmentGroup`].
    pub(crate) group: u32,
    pub(crate) budget: u64,
    pub(crate) usage: u64,
    pub(crate) reservation: u64,
    pub(crate) available_for_reservation: u64,
    pub(crate) physical_adapter: u32,
}

impl QueryVideoMemoryInfo {
    /// The query for this process on `adapter`.
    pub(crate) fn ask(adapter: Handle, group: SegmentGroup, physical: u32) -> Self {
        QueryVideoMemoryInfo {
            process: core::ptr::null_mut(),
            adapter,
            group: group.raw(),
            budget: 0,
            usage: 0,
            reservation: 0,
            available_for_reservation: 0,
            physical_adapter: physical,
        }
    }
}

// SAFETY: integers and integer arrays only.
unsafe impl Plain for UmdFileName {}
// SAFETY: integers only.
unsafe impl Plain for SegmentSizeInfo {}
// SAFETY: integers only.
unsafe impl Plain for AdapterAddress {}
// SAFETY: integers only.
unsafe impl Plain for QueryDeviceIds {}
// SAFETY: an integer array.
unsafe impl Plain for DriverDescription {}
// SAFETY: integers and integer arrays only.
unsafe impl Plain for NodeMetadata {}

const _: () = {
    let w64 = cfg!(target_pointer_width = "64");
    assert!(size_of::<AdapterInfo>() == 20);
    assert!(size_of::<EnumAdapters2>() == if w64 { 16 } else { 8 });
    assert!(size_of::<EnumAdapters3>() == if w64 { 24 } else { 16 });
    assert!(size_of::<OpenAdapterFromLuid>() == 12);
    assert!(size_of::<CloseAdapter>() == 4);
    assert!(size_of::<QueryAdapterInfo>() == if w64 { 24 } else { 16 });
    assert!(size_of::<UmdFileName>() == 524);
    assert!(size_of::<SegmentSizeInfo>() == 24);
    assert!(size_of::<AdapterAddress>() == 12);
    assert!(size_of::<QueryDeviceIds>() == 28);
    assert!(size_of::<DriverDescription>() == 8192);
    assert!(size_of::<NodeMetadata>() == 78);
    assert!(size_of::<QueryVideoMemoryInfo>() == 56);
};

#[cfg(test)]
mod tests {
    use super::super::HEADERS;
    use super::*;
    use crate::runtime::os::abi::{abi_bits, abi_check, check_constants};

    #[test]
    fn structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_ADAPTERINFO" => AdapterInfo {
                adapter = "hAdapter",
                luid = "AdapterLuid",
                sources = "NumOfSources",
                precise_present_regions = "bPrecisePresentRegionsPreferred",
            },
            "D3DKMT_ENUMADAPTERS2" => EnumAdapters2 {
                count = "NumAdapters",
                adapters = "pAdapters",
            },
            "D3DKMT_ENUMADAPTERS3" => EnumAdapters3 {
                filter = "Filter",
                count = "NumAdapters",
                adapters = "pAdapters",
            },
            "D3DKMT_OPENADAPTERFROMLUID" => OpenAdapterFromLuid {
                luid = "AdapterLuid",
                adapter = "hAdapter",
            },
            "D3DKMT_CLOSEADAPTER" => CloseAdapter { adapter = "hAdapter" },
            "D3DKMT_QUERYADAPTERINFO" => QueryAdapterInfo {
                adapter = "hAdapter",
                kind = "Type",
                data = "pPrivateDriverData",
                size = "PrivateDriverDataSize",
            },
            "D3DKMT_UMDFILENAMEINFO" => UmdFileName {
                version = "Version",
                name = "UmdFileName",
            },
            "D3DKMT_SEGMENTSIZEINFO" => SegmentSizeInfo {
                dedicated_video = "DedicatedVideoMemorySize",
                dedicated_system = "DedicatedSystemMemorySize",
                shared_system = "SharedSystemMemorySize",
            },
            "D3DKMT_ADAPTERADDRESS" => AdapterAddress {
                bus = "BusNumber",
                device = "DeviceNumber",
                function = "FunctionNumber",
            },
            "D3DKMT_DEVICE_IDS" => DeviceIds {
                vendor = "VendorID",
                device = "DeviceID",
                sub_vendor = "SubVendorID",
                sub_system = "SubSystemID",
                revision = "RevisionID",
                bus = "BusType",
            },
            "D3DKMT_QUERY_DEVICE_IDS" => QueryDeviceIds {
                physical_adapter = "PhysicalAdapterIndex",
                ids = "DeviceIds",
            },
            "D3DKMT_DRIVER_DESCRIPTION" => DriverDescription {
                text = "DriverDescription",
            },
            "D3DKMT_NODEMETADATA" => NodeMetadata {
                node_and_adapter = "NodeOrdinalAndAdapterIndex",
                engine = "NodeData.EngineType",
                name = "NodeData.FriendlyName",
                flags = "NodeData.Flags",
                gpu_mmu = "NodeData.GpuMmuSupported",
                io_mmu = "NodeData.IoMmuSupported",
            },
            "D3DKMT_QUERYVIDEOMEMORYINFO" => QueryVideoMemoryInfo {
                process = "hProcess",
                adapter = "hAdapter",
                group = "MemorySegmentGroup",
                budget = "Budget",
                usage = "CurrentUsage",
                reservation = "CurrentReservation",
                available_for_reservation = "AvailableForReservation",
                physical_adapter = "PhysicalAdapterIndex",
            },
        );
    }

    #[test]
    fn payload_sizes_match_the_sdk() {
        let pairs = [
            ("sizeof(D3DKMT_ENUMADAPTERS_FILTER)", 8),
            ("sizeof(D3DKMT_DRIVERVERSION)", 4),
            ("sizeof(D3DKMT_ADAPTERTYPE)", 4),
            ("sizeof(D3DKMT_PHYSICAL_ADAPTER_COUNT)", 4),
            ("sizeof(D3DKMT_KMD_DRIVER_VERSION)", 8),
            ("sizeof(D3DKMT_WDDM_2_7_CAPS)", 4),
            ("sizeof(DXGK_NODEMETADATA_FLAGS)", 4),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn enum_values_match_the_sdk() {
        let q = |v: Qai| u64::from(v.raw());
        let e = |v: EngineType| u64::from(v as u32);
        let pairs = [
            ("KMTQAITYPE_UMDRIVERPRIVATE", q(Qai::UmDriverPrivate)),
            ("KMTQAITYPE_UMDRIVERNAME", q(Qai::UmDriverName)),
            ("KMTQAITYPE_GETSEGMENTSIZE", q(Qai::GetSegmentSize)),
            ("KMTQAITYPE_ADAPTERADDRESS", q(Qai::AdapterAddress)),
            ("KMTQAITYPE_DRIVERVERSION", q(Qai::DriverVersion)),
            ("KMTQAITYPE_ADAPTERTYPE", q(Qai::AdapterType)),
            ("KMTQAITYPE_NODEMETADATA", q(Qai::NodeMetadata)),
            (
                "KMTQAITYPE_PHYSICALADAPTERCOUNT",
                q(Qai::PhysicalAdapterCount),
            ),
            (
                "KMTQAITYPE_PHYSICALADAPTERDEVICEIDS",
                q(Qai::PhysicalAdapterDeviceIds),
            ),
            ("KMTQAITYPE_KMD_DRIVER_VERSION", q(Qai::KmdDriverVersion)),
            ("KMTQAITYPE_DRIVER_DESCRIPTION", q(Qai::DriverDescription)),
            ("KMTQAITYPE_WDDM_2_0_CAPS", q(Qai::Wddm20Caps)),
            ("KMTQAITYPE_WDDM_2_7_CAPS", q(Qai::Wddm27Caps)),
            ("sizeof(D3DKMT_WDDM_2_0_CAPS)", 4),
            ("KMTUMDVERSION_DX9", UmdVersion::Dx9.raw().into()),
            ("KMTUMDVERSION_DX10", UmdVersion::Dx10.raw().into()),
            ("KMTUMDVERSION_DX11", UmdVersion::Dx11.raw().into()),
            ("KMTUMDVERSION_DX12", UmdVersion::Dx12.raw().into()),
            ("DXGK_ENGINE_TYPE_OTHER", e(EngineType::Other)),
            ("DXGK_ENGINE_TYPE_3D", e(EngineType::ThreeD)),
            ("DXGK_ENGINE_TYPE_VIDEO_DECODE", e(EngineType::VideoDecode)),
            ("DXGK_ENGINE_TYPE_VIDEO_ENCODE", e(EngineType::VideoEncode)),
            (
                "DXGK_ENGINE_TYPE_VIDEO_PROCESSING",
                e(EngineType::VideoProcessing),
            ),
            (
                "DXGK_ENGINE_TYPE_SCENE_ASSEMBLY",
                e(EngineType::SceneAssembly),
            ),
            ("DXGK_ENGINE_TYPE_COPY", e(EngineType::Copy)),
            ("DXGK_ENGINE_TYPE_OVERLAY", e(EngineType::Overlay)),
            ("DXGK_ENGINE_TYPE_CRYPTO", e(EngineType::Crypto)),
            (
                "D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL",
                SegmentGroup::Local.raw().into(),
            ),
            (
                "D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL",
                SegmentGroup::NonLocal.raw().into(),
            ),
            ("KMT_DRIVERVERSION_WDDM_2_7", 2700),
            ("KMT_DRIVERVERSION_WDDM_1_1_PRERELEASE", 1102),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn bit_fields_match_the_sdk() {
        use adapter_type as t;
        abi_bits!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_ADAPTERTYPE" => {
                RenderSupported = t::RENDER_SUPPORTED,
                DisplaySupported = t::DISPLAY_SUPPORTED,
                SoftwareDevice = t::SOFTWARE_DEVICE,
                PostDevice = t::POST_DEVICE,
                HybridDiscrete = t::HYBRID_DISCRETE,
                HybridIntegrated = t::HYBRID_INTEGRATED,
                IndirectDisplayDevice = t::INDIRECT_DISPLAY_DEVICE,
                Paravirtualized = t::PARAVIRTUALIZED,
                ACGSupported = t::ACG_SUPPORTED,
                SupportSetTimingsFromVidPn = t::SUPPORT_SET_TIMINGS_FROM_VIDPN,
                Detachable = t::DETACHABLE,
                ComputeOnly = t::COMPUTE_ONLY,
                Prototype = t::PROTOTYPE,
                RuntimePowerManagement = t::RUNTIME_POWER_MANAGEMENT,
            },
            "D3DKMT_WDDM_2_0_CAPS" => {
                Support64BitAtomics = wddm_2_0::SUPPORT_64BIT_ATOMICS,
                GpuMmuSupported = wddm_2_0::GPU_MMU_SUPPORTED,
                IoMmuSupported = wddm_2_0::IO_MMU_SUPPORTED,
                FlipOverwriteSupported = wddm_2_0::FLIP_OVERWRITE_SUPPORTED,
                SupportContextlessPresent = wddm_2_0::SUPPORT_CONTEXTLESS_PRESENT,
                SupportSurpriseRemoval = wddm_2_0::SUPPORT_SURPRISE_REMOVAL,
            },
            "D3DKMT_WDDM_2_7_CAPS" => {
                HwSchSupported = wddm_2_7::HW_SCH_SUPPORTED,
                HwSchEnabled = wddm_2_7::HW_SCH_ENABLED,
                HwSchEnabledByDefault = wddm_2_7::HW_SCH_ENABLED_BY_DEFAULT,
                IndependentVidPnVSyncControl = wddm_2_7::INDEPENDENT_VIDPN_VSYNC_CONTROL,
            },
            "D3DKMT_ENUMADAPTERS_FILTER" => {
                IncludeComputeOnly = filter::INCLUDE_COMPUTE_ONLY,
                IncludeDisplayOnly = filter::INCLUDE_DISPLAY_ONLY,
            },
            "DXGK_NODEMETADATA_FLAGS" => {
                ContextSchedulingSupported = node_flags::CONTEXT_SCHEDULING_SUPPORTED,
                RingBufferFenceRelease = node_flags::RING_BUFFER_FENCE_RELEASE,
                SupportTrackedWorkload = node_flags::SUPPORT_TRACKED_WORKLOAD,
                UserModeSubmission = node_flags::USER_MODE_SUBMISSION,
            },
        );
    }

    #[test]
    fn wddm_versions_read_as_major_minor() {
        assert_eq!(wddm(2700), (2, 7));
        assert_eq!(wddm(3200), (3, 2));
        assert_eq!(wddm(1102), (1, 1));
    }

    #[test]
    fn engine_types_read_back_or_are_none() {
        assert_eq!(EngineType::from_raw(6), Some(EngineType::Copy));
        assert_eq!(EngineType::from_raw(99), None);
    }

    #[test]
    fn node_queries_put_the_adapter_on_top() {
        let n = NodeMetadata::ask(5, 1);
        assert_eq!({ n.node_and_adapter }, 0x0001_0005);
    }
}
