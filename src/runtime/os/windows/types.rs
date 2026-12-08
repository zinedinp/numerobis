//! The `D3DKMT_*` structs and constants the thunks in [`super::kmt`] take,
//! written by hand from Microsoft's documentation of `d3dkmthk.h` and
//! `d3dukmdt.h` (learn.microsoft.com, `windows-hardware/drivers/ddi`). The
//! SDK headers only check them (the test below), field by field, for the
//! target the tests run on; the `const` asserts pin the sizes for both
//! pointer widths.
//!
//! The Rust fields have Rust names; the test names the C field each stands
//! for.

use core::ffi::c_void;

/// `D3DKMT_HANDLE`: a kernel-mode handle (adapter, device, allocation, …).
pub(crate) type Handle = u32;

/// # Safety
///
/// Plain data: every bit pattern is a valid value, and nothing in it points
/// anywhere, so the kernel may fill it with whatever the query returns.
pub(crate) unsafe trait Plain: Sized {}

// SAFETY: integers.
unsafe impl Plain for u32 {}
// SAFETY: integers.
unsafe impl Plain for u64 {}

/// `LUID`: the locally unique id of an adapter, the key DXGI, Vulkan
/// (`deviceLUID`) and D3DKMT share.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Luid {
    /// `LowPart`.
    pub(crate) low: u32,
    /// `HighPart`.
    pub(crate) high: i32,
}

impl Luid {
    /// The 64-bit value (`HighPart` on top), as DXGI and the registry show it.
    pub(crate) fn to_u64(self) -> u64 {
        (u64::from(self.high.cast_unsigned()) << 32) | u64::from(self.low)
    }

    pub(crate) fn from_u64(v: u64) -> Luid {
        #[allow(clippy::cast_possible_truncation, reason = "the halves")]
        Luid {
            low: v as u32,
            high: ((v >> 32) as u32).cast_signed(),
        }
    }

    /// Vulkan's `deviceLUID` (`VK_LUID_SIZE` bytes, the struct in memory).
    pub(crate) fn from_bytes(b: [u8; 8]) -> Luid {
        Luid::from_u64(u64::from_le_bytes(b))
    }
}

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
#[repr(C)]
#[derive(Debug)]
pub(crate) struct EnumAdapters2 {
    pub(crate) count: u32,
    pub(crate) adapters: *mut AdapterInfo,
}

/// `D3DKMT_ENUMADAPTERS3`: [`EnumAdapters2`] with a filter, so that
/// compute-only (MCDM) adapters are listed as well.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct EnumAdapters3 {
    /// `D3DKMT_ENUMADAPTERS_FILTER` (a `ULONGLONG` of [`filter`] bits).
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

/// `D3DKMT_QUERYADAPTERINFO`: `data` points at the payload [`qai`] names.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct QueryAdapterInfo {
    pub(crate) adapter: Handle,
    /// `KMTQUERYADAPTERINFOTYPE`, one of [`qai`].
    pub(crate) kind: u32,
    pub(crate) data: *mut c_void,
    pub(crate) size: u32,
}

/// `KMTQUERYADAPTERINFOTYPE` values used here, with their payloads. The
/// enum has gaps, so the values are spelled out, not counted.
pub(crate) mod qai {
    /// The kernel-mode driver's own data (layout is the vendor's).
    pub(crate) const UMDRIVERPRIVATE: u32 = 0;
    /// [`UmdFileName`](super::UmdFileName).
    pub(crate) const UMDRIVERNAME: u32 = 1;
    /// [`SegmentSizeInfo`](super::SegmentSizeInfo).
    pub(crate) const GETSEGMENTSIZE: u32 = 3;
    /// [`AdapterAddress`](super::AdapterAddress).
    pub(crate) const ADAPTERADDRESS: u32 = 6;
    /// `D3DKMT_DRIVERVERSION`, a `u32` ([`wddm`](super::wddm)).
    pub(crate) const DRIVERVERSION: u32 = 13;
    /// `D3DKMT_ADAPTERTYPE`, a `u32` of [`adapter_type`](super::adapter_type) bits.
    pub(crate) const ADAPTERTYPE: u32 = 15;
    /// [`NodeMetadata`](super::NodeMetadata).
    pub(crate) const NODEMETADATA: u32 = 25;
    /// `D3DKMT_PHYSICAL_ADAPTER_COUNT`, a `u32`.
    pub(crate) const PHYSICALADAPTERCOUNT: u32 = 30;
    /// [`QueryDeviceIds`](super::QueryDeviceIds).
    pub(crate) const PHYSICALADAPTERDEVICEIDS: u32 = 31;
    /// `D3DKMT_KMD_DRIVER_VERSION`, a `u64` (four 16-bit parts, as in `32.0.101.6881`).
    pub(crate) const KMD_DRIVER_VERSION: u32 = 49;
    /// [`DriverDescription`](super::DriverDescription).
    pub(crate) const DRIVER_DESCRIPTION: u32 = 65;
    /// `D3DKMT_WDDM_2_7_CAPS`, a `u32` of [`wddm_2_7`](super::wddm_2_7) bits.
    pub(crate) const WDDM_2_7_CAPS: u32 = 70;
}

/// `KMTUMDVERSION`: which user-mode driver [`qai::UMDRIVERNAME`] names.
pub(crate) mod umd {
    pub(crate) const DX9: u32 = 0;
    pub(crate) const DX10: u32 = 1;
    pub(crate) const DX11: u32 = 2;
    pub(crate) const DX12: u32 = 3;
}

/// `D3DKMT_UMDFILENAMEINFO`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct UmdFileName {
    /// `Version`, one of [`umd`].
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
pub(crate) mod engine {
    pub(crate) const OTHER: u32 = 0;
    pub(crate) const THREE_D: u32 = 1;
    pub(crate) const VIDEO_DECODE: u32 = 2;
    pub(crate) const VIDEO_ENCODE: u32 = 3;
    pub(crate) const VIDEO_PROCESSING: u32 = 4;
    pub(crate) const SCENE_ASSEMBLY: u32 = 5;
    pub(crate) const COPY: u32 = 6;
    pub(crate) const OVERLAY: u32 = 7;
    pub(crate) const CRYPTO: u32 = 8;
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
    /// `EngineType`, one of [`engine`].
    pub(crate) engine: u32,
    /// `FriendlyName`, NUL-terminated.
    pub(crate) name: [u16; 32],
    /// `DXGK_NODEMETADATA_FLAGS`.
    pub(crate) flags: u32,
    /// `GpuMmuSupported` (`BOOLEAN`).
    pub(crate) gpu_mmu: u8,
    /// `IoMmuSupported` (`BOOLEAN`).
    pub(crate) io_mmu: u8,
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
pub(crate) mod segment_group {
    /// Memory on the adapter (VRAM).
    pub(crate) const LOCAL: u32 = 0;
    /// System memory the adapter reaches over the bus.
    pub(crate) const NON_LOCAL: u32 = 1;
}

/// `D3DKMT_QUERYVIDEOMEMORYINFO`: this process's budget in one segment group.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct QueryVideoMemoryInfo {
    /// `hProcess`; null is the calling process.
    pub(crate) process: *mut c_void,
    pub(crate) adapter: Handle,
    /// `MemorySegmentGroup`, one of [`segment_group`].
    pub(crate) group: u32,
    pub(crate) budget: u64,
    pub(crate) usage: u64,
    pub(crate) reservation: u64,
    pub(crate) available_for_reservation: u64,
    pub(crate) physical_adapter: u32,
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
    assert!(size_of::<Luid>() == 8);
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
    use super::*;
    use crate::runtime::os::abi::{abi_check, check_constants};

    const HEADERS: [&str; 2] = ["windows.h", "d3dkmthk.h"];

    #[test]
    fn structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "LUID" => Luid { low = "LowPart", high = "HighPart" },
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
            ("sizeof(D3DKMT_HANDLE)", 4),
            ("sizeof(D3DKMT_ENUMADAPTERS_FILTER)", 8),
            ("sizeof(D3DKMT_DRIVERVERSION)", 4),
            ("sizeof(D3DKMT_ADAPTERTYPE)", 4),
            ("sizeof(D3DKMT_PHYSICAL_ADAPTER_COUNT)", 4),
            ("sizeof(D3DKMT_KMD_DRIVER_VERSION)", 8),
            ("sizeof(D3DKMT_WDDM_2_7_CAPS)", 4),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn enum_values_match_the_sdk() {
        let pairs = [
            (
                "KMTQAITYPE_UMDRIVERPRIVATE",
                u64::from(qai::UMDRIVERPRIVATE),
            ),
            ("KMTQAITYPE_UMDRIVERNAME", qai::UMDRIVERNAME.into()),
            ("KMTQAITYPE_GETSEGMENTSIZE", qai::GETSEGMENTSIZE.into()),
            ("KMTQAITYPE_ADAPTERADDRESS", qai::ADAPTERADDRESS.into()),
            ("KMTQAITYPE_DRIVERVERSION", qai::DRIVERVERSION.into()),
            ("KMTQAITYPE_ADAPTERTYPE", qai::ADAPTERTYPE.into()),
            ("KMTQAITYPE_NODEMETADATA", qai::NODEMETADATA.into()),
            (
                "KMTQAITYPE_PHYSICALADAPTERCOUNT",
                qai::PHYSICALADAPTERCOUNT.into(),
            ),
            (
                "KMTQAITYPE_PHYSICALADAPTERDEVICEIDS",
                qai::PHYSICALADAPTERDEVICEIDS.into(),
            ),
            (
                "KMTQAITYPE_KMD_DRIVER_VERSION",
                qai::KMD_DRIVER_VERSION.into(),
            ),
            (
                "KMTQAITYPE_DRIVER_DESCRIPTION",
                qai::DRIVER_DESCRIPTION.into(),
            ),
            ("KMTQAITYPE_WDDM_2_7_CAPS", qai::WDDM_2_7_CAPS.into()),
            ("KMTUMDVERSION_DX9", umd::DX9.into()),
            ("KMTUMDVERSION_DX10", umd::DX10.into()),
            ("KMTUMDVERSION_DX11", umd::DX11.into()),
            ("KMTUMDVERSION_DX12", umd::DX12.into()),
            ("DXGK_ENGINE_TYPE_OTHER", engine::OTHER.into()),
            ("DXGK_ENGINE_TYPE_3D", engine::THREE_D.into()),
            ("DXGK_ENGINE_TYPE_VIDEO_DECODE", engine::VIDEO_DECODE.into()),
            ("DXGK_ENGINE_TYPE_VIDEO_ENCODE", engine::VIDEO_ENCODE.into()),
            (
                "DXGK_ENGINE_TYPE_VIDEO_PROCESSING",
                engine::VIDEO_PROCESSING.into(),
            ),
            (
                "DXGK_ENGINE_TYPE_SCENE_ASSEMBLY",
                engine::SCENE_ASSEMBLY.into(),
            ),
            ("DXGK_ENGINE_TYPE_COPY", engine::COPY.into()),
            ("DXGK_ENGINE_TYPE_OVERLAY", engine::OVERLAY.into()),
            ("DXGK_ENGINE_TYPE_CRYPTO", engine::CRYPTO.into()),
            (
                "D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL",
                segment_group::LOCAL.into(),
            ),
            (
                "D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL",
                segment_group::NON_LOCAL.into(),
            ),
            ("KMT_DRIVERVERSION_WDDM_2_7", 2700),
            ("KMT_DRIVERVERSION_WDDM_1_1_PRERELEASE", 1102),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn wddm_versions_read_as_major_minor() {
        assert_eq!(wddm(2700), (2, 7));
        assert_eq!(wddm(3200), (3, 2));
        assert_eq!(wddm(1102), (1, 1));
    }

    #[test]
    fn luids_round_trip_through_every_form() {
        let l = Luid {
            low: 0x0001_2345,
            high: -2,
        };
        assert_eq!(l.to_u64(), 0xFFFF_FFFE_0001_2345);
        assert_eq!(Luid::from_u64(l.to_u64()), l);
        assert_eq!(Luid::from_bytes(l.to_u64().to_le_bytes()), l);
    }
}
