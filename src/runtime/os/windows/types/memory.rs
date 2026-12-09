//! Memory: allocations (`CreateAllocation2`, `DestroyAllocation2`), CPU
//! access (`Lock2`, `Unlock2`), GPU virtual addresses
//! (`ReserveGpuVirtualAddress`, `MapGpuVirtualAddress`,
//! `FreeGpuVirtualAddress`) and residency (`MakeResident`, `Evict`).
//!
//! The order a buffer takes: create, reserve VA, map, make resident (wait
//! for the paging fence), lock for the CPU.

use core::ffi::c_void;

use super::{GpuVa, Handle};

/// `D3DKMT_CREATEALLOCATION` as `CreateAllocation2` takes it: the
/// allocations are [`AllocationInfo2`].
#[repr(C)]
#[derive(Debug)]
pub(crate) struct CreateAllocation {
    pub(crate) device: Handle,
    /// `hResource`, in/out with [`alloc_flags::CREATE_RESOURCE`]; else 0.
    pub(crate) resource: Handle,
    /// `hGlobalShare`, out for a shared resource.
    pub(crate) global_share: Handle,
    pub(crate) runtime_data: *const c_void,
    pub(crate) runtime_data_size: u32,
    /// The union of `pStandardAllocation` and `pPrivateDriverData`: the
    /// resource's driver data (the vendor's format).
    pub(crate) driver_data: *const c_void,
    pub(crate) driver_data_size: u32,
    /// `NumAllocations`.
    pub(crate) count: u32,
    /// The union of `pAllocationInfo` and `pAllocationInfo2`.
    pub(crate) allocations: *mut AllocationInfo2,
    /// `D3DKMT_CREATEALLOCATIONFLAGS`, [`alloc_flags`] bits.
    pub(crate) flags: u32,
    /// `hPrivateRuntimeResourceHandle`.
    pub(crate) runtime_resource: *mut c_void,
}

/// Bits of `D3DKMT_CREATEALLOCATIONFLAGS`.
pub(crate) mod alloc_flags {
    pub(crate) const CREATE_RESOURCE: u32 = 1 << 0;
    pub(crate) const CREATE_SHARED: u32 = 1 << 1;
    pub(crate) const NON_SECURE: u32 = 1 << 2;
    pub(crate) const CREATE_PROTECTED: u32 = 1 << 3;
    pub(crate) const RESTRICT_SHARED_ACCESS: u32 = 1 << 4;
    /// The allocations wrap system memory the caller owns (`system_mem`).
    pub(crate) const EXISTING_SYS_MEM: u32 = 1 << 5;
    pub(crate) const NT_SECURITY_SHARING: u32 = 1 << 6;
    pub(crate) const READ_ONLY: u32 = 1 << 7;
    pub(crate) const CREATE_WRITE_COMBINED: u32 = 1 << 8;
    pub(crate) const CREATE_CACHED: u32 = 1 << 9;
    pub(crate) const SWAP_CHAIN_BACK_BUFFER: u32 = 1 << 10;
    pub(crate) const CROSS_ADAPTER: u32 = 1 << 11;
    pub(crate) const OPEN_CROSS_ADAPTER: u32 = 1 << 12;
    pub(crate) const PARTIAL_SHARED_CREATION: u32 = 1 << 13;
    pub(crate) const ZEROED: u32 = 1 << 14;
    pub(crate) const WRITE_WATCH: u32 = 1 << 15;
    pub(crate) const STANDARD_ALLOCATION: u32 = 1 << 16;
    pub(crate) const EXISTING_SECTION: u32 = 1 << 17;
}

/// `D3DDDI_ALLOCATIONINFO2`: one allocation of a [`CreateAllocation`].
#[repr(C)]
#[derive(Debug)]
pub(crate) struct AllocationInfo2 {
    /// `hAllocation`, out.
    pub(crate) allocation: Handle,
    /// The union of `hSection` and `pSystemMem`.
    pub(crate) system_mem: *const c_void,
    /// `pPrivateDriverData`: the allocation's driver data (vendor format).
    pub(crate) driver_data: *const c_void,
    pub(crate) driver_data_size: u32,
    /// `VidPnSourceId` (displays only).
    pub(crate) vidpn_source: u32,
    /// `Flags` (`Primary`, `Stereo`, `OverridePriority`; none for compute).
    pub(crate) flags: u32,
    /// `GpuVirtualAddress`, out where the driver maps at creation.
    pub(crate) gpu_va: GpuVa,
    /// The union of `Priority` and `ULONG_PTR Unused`.
    pub(crate) priority: usize,
    pub(crate) reserved: [usize; 5],
}

impl AllocationInfo2 {
    /// An allocation described by `driver_data` (vendor format).
    pub(crate) fn with_driver_data(driver_data: &[u8]) -> AllocationInfo2 {
        AllocationInfo2 {
            allocation: 0,
            system_mem: core::ptr::null(),
            driver_data: driver_data.as_ptr().cast(),
            driver_data_size: u32::try_from(driver_data.len()).unwrap_or(u32::MAX),
            vidpn_source: 0,
            flags: 0,
            gpu_va: 0,
            priority: 0,
            reserved: [0; 5],
        }
    }
}

/// `D3DKMT_STANDARDALLOCATIONTYPE`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StandardAllocationType {
    /// Over system memory the process allocated (D3D12's existing heap).
    ExistingHeap = 1,
    InternalBackingStore = 2,
}

impl StandardAllocationType {
    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// `D3DKMT_CREATESTANDARDALLOCATION`: an allocation the kernel describes
/// for the driver, in place of the vendor's driver data. Goes in
/// [`CreateAllocation::driver_data`] with [`alloc_flags::STANDARD_ALLOCATION`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CreateStandardAllocation {
    /// `Type`, a [`StandardAllocationType`].
    pub(crate) kind: u32,
    /// The union holding `ExistingHeapData`, whose one member is `Size`:
    /// the heap's bytes, a `SIZE_T` (12 bytes in all on 32-bit).
    pub(crate) existing_heap_size: usize,
    /// `D3DKMT_CREATESTANDARDALLOCATIONFLAGS` (all reserved).
    pub(crate) flags: u32,
}

impl CreateStandardAllocation {
    /// An existing heap of `size` bytes.
    pub(crate) fn existing_heap(size: usize) -> CreateStandardAllocation {
        CreateStandardAllocation {
            kind: StandardAllocationType::ExistingHeap.raw(),
            existing_heap_size: size,
            flags: 0,
        }
    }
}

/// `D3DKMT_DESTROYALLOCATION2`.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct DestroyAllocation2 {
    pub(crate) device: Handle,
    pub(crate) resource: Handle,
    /// `phAllocationList`.
    pub(crate) allocations: *const Handle,
    pub(crate) count: u32,
    /// `D3DDDICB_DESTROYALLOCATION2FLAGS`, [`destroy_flags`] bits.
    pub(crate) flags: u32,
}

/// Bits of `D3DDDICB_DESTROYALLOCATION2FLAGS`.
pub(crate) mod destroy_flags {
    /// The caller knows the GPU is done with it: no wait.
    pub(crate) const ASSUME_NOT_IN_USE: u32 = 1 << 0;
    pub(crate) const SYNCHRONOUS_DESTROY: u32 = 1 << 1;
}

/// `D3DKMT_LOCK2`: maps an allocation for the CPU.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Lock2 {
    pub(crate) device: Handle,
    pub(crate) allocation: Handle,
    /// `D3DDDICB_LOCK2FLAGS` (all reserved).
    pub(crate) flags: u32,
    /// `pData`, out.
    pub(crate) data: *mut c_void,
}

/// `D3DKMT_UNLOCK2`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct Unlock2 {
    pub(crate) device: Handle,
    pub(crate) allocation: Handle,
}

/// `D3DDDI_RESERVEGPUVIRTUALADDRESS`: a range of the process's GPU VA space.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct ReserveGpuVa {
    /// The union of `hPagingQueue` and `hAdapter`.
    pub(crate) paging_queue: Handle,
    /// `BaseAddress`: where it must start, 0 to let the kernel choose.
    pub(crate) base: GpuVa,
    /// `MinimumAddress`/`MaximumAddress`: where it may lie (0: anywhere).
    pub(crate) minimum: GpuVa,
    pub(crate) maximum: GpuVa,
    pub(crate) size: GpuVa,
    /// The union of the obsolete `ReservationType` and `Reserved0`: 0.
    pub(crate) reserved0: u32,
    /// The union of `DriverProtection` and `Reserved1`.
    pub(crate) driver_protection: u64,
    /// `VirtualAddress`, out.
    pub(crate) va: GpuVa,
    /// The union of `PagingFenceValue` and `Reserved2`, out.
    pub(crate) paging_fence: u64,
}

/// `D3DDDI_MAPGPUVIRTUALADDRESS`: an allocation's pages at a GPU VA.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct MapGpuVa {
    pub(crate) paging_queue: Handle,
    /// `BaseAddress`: in a reserved range, or 0 to let the kernel choose.
    pub(crate) base: GpuVa,
    pub(crate) minimum: GpuVa,
    pub(crate) maximum: GpuVa,
    pub(crate) allocation: Handle,
    /// `OffsetInPages` and `SizeInPages` (4 KiB pages) of the allocation.
    pub(crate) offset_pages: u64,
    pub(crate) size_pages: u64,
    /// `D3DDDIGPUVIRTUALADDRESS_PROTECTION_TYPE`, [`protection`] bits.
    pub(crate) protection: u64,
    pub(crate) driver_protection: u64,
    pub(crate) reserved0: u32,
    pub(crate) reserved1: u64,
    /// `VirtualAddress`, out.
    pub(crate) va: GpuVa,
    /// `PagingFenceValue`, out: wait for it on the paging queue's fence.
    pub(crate) paging_fence: u64,
}

/// Bits of `D3DDDIGPUVIRTUALADDRESS_PROTECTION_TYPE`.
pub(crate) mod protection {
    pub(crate) const WRITE: u64 = 1 << 0;
    pub(crate) const EXECUTE: u64 = 1 << 1;
    pub(crate) const ZERO: u64 = 1 << 2;
    pub(crate) const NO_ACCESS: u64 = 1 << 3;
    pub(crate) const SYSTEM_USE_ONLY: u64 = 1 << 4;
}

/// `D3DKMT_FREEGPUVIRTUALADDRESS`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct FreeGpuVa {
    pub(crate) adapter: Handle,
    pub(crate) base: GpuVa,
    pub(crate) size: GpuVa,
}

/// `D3DDDI_MAKERESIDENT`: allocations into GPU-reachable memory.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct MakeResident {
    pub(crate) paging_queue: Handle,
    /// `NumAllocations`.
    pub(crate) count: u32,
    /// `AllocationList`.
    pub(crate) allocations: *const Handle,
    /// `PriorityList`, null for normal priority.
    pub(crate) priorities: *const u32,
    /// `D3DDDI_MAKERESIDENT_FLAGS`, [`resident_flags`] bits.
    pub(crate) flags: u32,
    /// `PagingFenceValue`, out: with `STATUS_PENDING`, wait for it.
    pub(crate) paging_fence: u64,
    /// `NumBytesToTrim`, out: over budget by this much.
    pub(crate) bytes_to_trim: u64,
}

/// Bits of `D3DDDI_MAKERESIDENT_FLAGS`.
pub(crate) mod resident_flags {
    pub(crate) const CANT_TRIM_FURTHER: u32 = 1 << 0;
    pub(crate) const MUST_SUCCEED: u32 = 1 << 1;
}

/// `D3DKMT_EVICT`.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Evict {
    pub(crate) device: Handle,
    pub(crate) count: u32,
    pub(crate) allocations: *const Handle,
    /// `D3DDDI_EVICT_FLAGS`, [`evict_flags`] bits.
    pub(crate) flags: u32,
    /// `NumBytesToTrim`, out.
    pub(crate) bytes_to_trim: u64,
}

/// Bits of `D3DDDI_EVICT_FLAGS`.
pub(crate) mod evict_flags {
    pub(crate) const EVICT_ONLY_IF_NECESSARY: u32 = 1 << 0;
    pub(crate) const NOT_WRITTEN_TO: u32 = 1 << 1;
}

const _: () = {
    let w64 = cfg!(target_pointer_width = "64");
    assert!(size_of::<CreateAllocation>() == if w64 { 72 } else { 44 });
    assert!(size_of::<AllocationInfo2>() == if w64 { 96 } else { 56 });
    assert!(size_of::<CreateStandardAllocation>() == if w64 { 24 } else { 12 });
    assert!(size_of::<DestroyAllocation2>() == if w64 { 24 } else { 20 });
    assert!(size_of::<Lock2>() == if w64 { 24 } else { 16 });
    assert!(size_of::<Unlock2>() == 8);
    assert!(size_of::<ReserveGpuVa>() == 72);
    assert!(size_of::<MapGpuVa>() == 104);
    assert!(size_of::<FreeGpuVa>() == 24);
    assert!(size_of::<MakeResident>() == if w64 { 48 } else { 40 });
    assert!(size_of::<Evict>() == if w64 { 32 } else { 24 });
};

#[cfg(test)]
mod tests {
    use super::super::HEADERS;
    use super::*;
    use crate::runtime::os::abi::{abi_bits, abi_check, check_constants};

    #[test]
    fn allocation_structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_CREATEALLOCATION" => CreateAllocation {
                device = "hDevice",
                resource = "hResource",
                global_share = "hGlobalShare",
                runtime_data = "pPrivateRuntimeData",
                runtime_data_size = "PrivateRuntimeDataSize",
                driver_data = "pPrivateDriverData",
                driver_data_size = "PrivateDriverDataSize",
                count = "NumAllocations",
                allocations = "pAllocationInfo2",
                flags = "Flags",
                runtime_resource = "hPrivateRuntimeResourceHandle",
            },
            "D3DDDI_ALLOCATIONINFO2" => AllocationInfo2 {
                allocation = "hAllocation",
                system_mem = "pSystemMem",
                driver_data = "pPrivateDriverData",
                driver_data_size = "PrivateDriverDataSize",
                vidpn_source = "VidPnSourceId",
                flags = "Flags",
                gpu_va = "GpuVirtualAddress",
                priority = "Priority",
                reserved = "Reserved",
            },
            "D3DKMT_CREATESTANDARDALLOCATION" => CreateStandardAllocation {
                kind = "Type",
                existing_heap_size = "ExistingHeapData.Size",
                flags = "Flags",
            },
            "D3DKMT_DESTROYALLOCATION2" => DestroyAllocation2 {
                device = "hDevice",
                resource = "hResource",
                allocations = "phAllocationList",
                count = "AllocationCount",
                flags = "Flags",
            },
            "D3DKMT_LOCK2" => Lock2 {
                device = "hDevice",
                allocation = "hAllocation",
                flags = "Flags",
                data = "pData",
            },
            "D3DKMT_UNLOCK2" => Unlock2 {
                device = "hDevice",
                allocation = "hAllocation",
            },
        );
    }

    #[test]
    fn address_and_residency_structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DDDI_RESERVEGPUVIRTUALADDRESS" => ReserveGpuVa {
                paging_queue = "hPagingQueue",
                base = "BaseAddress",
                minimum = "MinimumAddress",
                maximum = "MaximumAddress",
                size = "Size",
                reserved0 = "Reserved0",
                driver_protection = "DriverProtection",
                va = "VirtualAddress",
                paging_fence = "PagingFenceValue",
            },
            "D3DDDI_MAPGPUVIRTUALADDRESS" => MapGpuVa {
                paging_queue = "hPagingQueue",
                base = "BaseAddress",
                minimum = "MinimumAddress",
                maximum = "MaximumAddress",
                allocation = "hAllocation",
                offset_pages = "OffsetInPages",
                size_pages = "SizeInPages",
                protection = "Protection",
                driver_protection = "DriverProtection",
                reserved0 = "Reserved0",
                reserved1 = "Reserved1",
                va = "VirtualAddress",
                paging_fence = "PagingFenceValue",
            },
            "D3DKMT_FREEGPUVIRTUALADDRESS" => FreeGpuVa {
                adapter = "hAdapter",
                base = "BaseAddress",
                size = "Size",
            },
            "D3DDDI_MAKERESIDENT" => MakeResident {
                paging_queue = "hPagingQueue",
                count = "NumAllocations",
                allocations = "AllocationList",
                priorities = "PriorityList",
                flags = "Flags",
                paging_fence = "PagingFenceValue",
                bytes_to_trim = "NumBytesToTrim",
            },
            "D3DKMT_EVICT" => Evict {
                device = "hDevice",
                count = "NumAllocations",
                allocations = "AllocationList",
                flags = "Flags",
                bytes_to_trim = "NumBytesToTrim",
            },
        );
    }

    #[test]
    fn flag_sizes_match_the_sdk() {
        let pairs = [
            ("sizeof(D3DKMT_CREATEALLOCATIONFLAGS)", 4),
            ("sizeof(D3DDDIGPUVIRTUALADDRESS_PROTECTION_TYPE)", 8),
            ("sizeof(D3DKMT_CREATESTANDARDALLOCATIONFLAGS)", 4),
            (
                "D3DKMT_STANDARDALLOCATIONTYPE_EXISTINGHEAP",
                StandardAllocationType::ExistingHeap.raw().into(),
            ),
            (
                "D3DKMT_STANDARDALLOCATIONTYPE_INTERNALBACKINGSTORE",
                StandardAllocationType::InternalBackingStore.raw().into(),
            ),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn bit_fields_match_the_sdk() {
        use alloc_flags as a;
        abi_bits!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_CREATEALLOCATIONFLAGS" => {
                CreateResource = a::CREATE_RESOURCE,
                CreateShared = a::CREATE_SHARED,
                NonSecure = a::NON_SECURE,
                CreateProtected = a::CREATE_PROTECTED,
                RestrictSharedAccess = a::RESTRICT_SHARED_ACCESS,
                ExistingSysMem = a::EXISTING_SYS_MEM,
                NtSecuritySharing = a::NT_SECURITY_SHARING,
                ReadOnly = a::READ_ONLY,
                CreateWriteCombined = a::CREATE_WRITE_COMBINED,
                CreateCached = a::CREATE_CACHED,
                SwapChainBackBuffer = a::SWAP_CHAIN_BACK_BUFFER,
                CrossAdapter = a::CROSS_ADAPTER,
                OpenCrossAdapter = a::OPEN_CROSS_ADAPTER,
                PartialSharedCreation = a::PARTIAL_SHARED_CREATION,
                Zeroed = a::ZEROED,
                WriteWatch = a::WRITE_WATCH,
                StandardAllocation = a::STANDARD_ALLOCATION,
                ExistingSection = a::EXISTING_SECTION,
            },
            "D3DDDICB_DESTROYALLOCATION2FLAGS" => {
                AssumeNotInUse = destroy_flags::ASSUME_NOT_IN_USE,
                SynchronousDestroy = destroy_flags::SYNCHRONOUS_DESTROY,
            },
            "D3DDDIGPUVIRTUALADDRESS_PROTECTION_TYPE" => {
                Write = protection::WRITE,
                Execute = protection::EXECUTE,
                Zero = protection::ZERO,
                NoAccess = protection::NO_ACCESS,
                SystemUseOnly = protection::SYSTEM_USE_ONLY,
            },
            "D3DDDI_MAKERESIDENT_FLAGS" => {
                CantTrimFurther = resident_flags::CANT_TRIM_FURTHER,
                MustSucceed = resident_flags::MUST_SUCCEED,
            },
            "D3DDDI_EVICT_FLAGS" => {
                EvictOnlyIfNecessary = evict_flags::EVICT_ONLY_IF_NECESSARY,
                NotWrittenTo = evict_flags::NOT_WRITTEN_TO,
            },
        );
    }
}
