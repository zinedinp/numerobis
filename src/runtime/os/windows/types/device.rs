//! Devices, paging queues and escapes: `CreateDevice`/`DestroyDevice`,
//! `CreatePagingQueue`/`DestroyPagingQueue`, `Escape`.
//!
//! A device owns allocations, contexts and synchronization objects; a
//! paging queue is where `MakeResident` and GPU VA mapping run, with a
//! monitored fence that says when they are done.

use core::ffi::c_void;

use super::Handle;

/// `D3DKMT_CREATEDEVICE`. Without a command buffer and lists (all null and
/// 0): the WDDM 2 form, where work goes through contexts and queues.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct CreateDevice {
    /// The union of `hAdapter` and `pAdapter`; the handle sits in the low
    /// bits.
    pub(crate) adapter: usize,
    /// `D3DKMT_CREATEDEVICEFLAGS`, [`device_flags`] bits.
    pub(crate) flags: u32,
    /// `hDevice`, out.
    pub(crate) device: Handle,
    /// `pCommandBuffer`, out (pre-WDDM 2 only).
    pub(crate) command_buffer: *mut c_void,
    pub(crate) command_buffer_size: u32,
    /// `pAllocationList`, out (pre-WDDM 2 only).
    pub(crate) allocation_list: *mut c_void,
    pub(crate) allocation_list_size: u32,
    /// `pPatchLocationList`, out (pre-WDDM 2 only).
    pub(crate) patch_location_list: *mut c_void,
    pub(crate) patch_location_list_size: u32,
}

impl CreateDevice {
    /// A device on `adapter` with `flags`.
    pub(crate) fn on(adapter: Handle, flags: u32) -> CreateDevice {
        CreateDevice {
            adapter: adapter as usize,
            flags,
            device: 0,
            command_buffer: core::ptr::null_mut(),
            command_buffer_size: 0,
            allocation_list: core::ptr::null_mut(),
            allocation_list_size: 0,
            patch_location_list: core::ptr::null_mut(),
            patch_location_list_size: 0,
        }
    }
}

/// Bits of `D3DKMT_CREATEDEVICEFLAGS`.
pub(crate) mod device_flags {
    pub(crate) const LEGACY_MODE: u32 = 1 << 0;
    pub(crate) const REQUEST_VSYNC: u32 = 1 << 1;
    pub(crate) const DISABLE_GPU_TIMEOUT: u32 = 1 << 2;
}

/// `D3DKMT_DESTROYDEVICE`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct DestroyDevice {
    pub(crate) device: Handle,
}

/// `D3DDDI_PAGINGQUEUE_PRIORITY`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PagingQueuePriority {
    BelowNormal = -1,
    Normal = 0,
    AboveNormal = 1,
}

impl PagingQueuePriority {
    pub(crate) const fn raw(self) -> i32 {
        self as i32
    }
}

/// `D3DKMT_CREATEPAGINGQUEUE`.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct CreatePagingQueue {
    pub(crate) device: Handle,
    /// `Priority`, a [`PagingQueuePriority`].
    pub(crate) priority: i32,
    /// `hPagingQueue`, out.
    pub(crate) paging_queue: Handle,
    /// `hSyncObject`, out: the queue's monitored fence.
    pub(crate) fence: Handle,
    /// `FenceValueCPUVirtualAddress`, out: where the CPU reads that fence's
    /// value (a `u64`, read-only).
    pub(crate) fence_cpu_va: *mut c_void,
    pub(crate) physical_adapter: u32,
}

impl CreatePagingQueue {
    /// A paging queue of `device` on physical adapter 0.
    pub(crate) fn on(device: Handle, priority: PagingQueuePriority) -> CreatePagingQueue {
        CreatePagingQueue {
            device,
            priority: priority.raw(),
            paging_queue: 0,
            fence: 0,
            fence_cpu_va: core::ptr::null_mut(),
            physical_adapter: 0,
        }
    }
}

/// `D3DDDI_DESTROYPAGINGQUEUE`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct DestroyPagingQueue {
    pub(crate) paging_queue: Handle,
}

/// `D3DKMT_ESCAPETYPE` (only the one a vendor transport needs).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EscapeType {
    /// To the kernel-mode driver, in its own format.
    DriverPrivate = 0,
}

impl EscapeType {
    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// `D3DKMT_ESCAPE`: data for the kernel-mode driver, passed through.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Escape {
    pub(crate) adapter: Handle,
    /// `hDevice`, 0 for none.
    pub(crate) device: Handle,
    /// `Type`, an [`EscapeType`].
    pub(crate) kind: u32,
    /// `D3DDDI_ESCAPEFLAGS`, [`escape_flags`] bits.
    pub(crate) flags: u32,
    pub(crate) data: *mut c_void,
    pub(crate) size: u32,
    /// `hContext`, 0 for none.
    pub(crate) context: Handle,
}

/// Bits of `D3DDDI_ESCAPEFLAGS`.
pub(crate) mod escape_flags {
    /// The escape touches the hardware (the kernel synchronizes first).
    pub(crate) const HARDWARE_ACCESS: u32 = 1 << 0;
    pub(crate) const DEVICE_STATUS_QUERY: u32 = 1 << 1;
    pub(crate) const CHANGE_FRAME_LATENCY: u32 = 1 << 2;
    pub(crate) const NO_ADAPTER_SYNCHRONIZATION: u32 = 1 << 3;
    pub(crate) const VIRTUAL_MACHINE_DATA: u32 = 1 << 5;
    pub(crate) const DRIVER_KNOWN_ESCAPE: u32 = 1 << 6;
    pub(crate) const DRIVER_COMMON_ESCAPE: u32 = 1 << 7;
}

const _: () = {
    let w64 = cfg!(target_pointer_width = "64");
    assert!(size_of::<CreateDevice>() == if w64 { 64 } else { 36 });
    assert!(size_of::<DestroyDevice>() == 4);
    assert!(size_of::<CreatePagingQueue>() == if w64 { 32 } else { 24 });
    assert!(size_of::<DestroyPagingQueue>() == 4);
    assert!(size_of::<Escape>() == if w64 { 32 } else { 28 });
};

#[cfg(test)]
mod tests {
    use super::super::HEADERS;
    use super::*;
    use crate::runtime::os::abi::{abi_bits, abi_check, check_constants};

    #[test]
    fn structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_CREATEDEVICE" => CreateDevice {
                adapter = "hAdapter",
                flags = "Flags",
                device = "hDevice",
                command_buffer = "pCommandBuffer",
                command_buffer_size = "CommandBufferSize",
                allocation_list = "pAllocationList",
                allocation_list_size = "AllocationListSize",
                patch_location_list = "pPatchLocationList",
                patch_location_list_size = "PatchLocationListSize",
            },
            "D3DKMT_DESTROYDEVICE" => DestroyDevice { device = "hDevice" },
            "D3DKMT_CREATEPAGINGQUEUE" => CreatePagingQueue {
                device = "hDevice",
                priority = "Priority",
                paging_queue = "hPagingQueue",
                fence = "hSyncObject",
                fence_cpu_va = "FenceValueCPUVirtualAddress",
                physical_adapter = "PhysicalAdapterIndex",
            },
            "D3DDDI_DESTROYPAGINGQUEUE" => DestroyPagingQueue {
                paging_queue = "hPagingQueue",
            },
            "D3DKMT_ESCAPE" => Escape {
                adapter = "hAdapter",
                device = "hDevice",
                kind = "Type",
                flags = "Flags",
                data = "pPrivateDriverData",
                size = "PrivateDriverDataSize",
                context = "hContext",
            },
        );
    }

    #[test]
    fn enum_values_match_the_sdk() {
        let p = |v: PagingQueuePriority| i64::from(v.raw()).cast_unsigned();
        let pairs = [
            ("sizeof(D3DKMT_CREATEDEVICEFLAGS)", 4),
            ("sizeof(D3DDDI_ESCAPEFLAGS)", 4),
            (
                "D3DDDI_PAGINGQUEUE_PRIORITY_BELOW_NORMAL",
                p(PagingQueuePriority::BelowNormal),
            ),
            (
                "D3DDDI_PAGINGQUEUE_PRIORITY_NORMAL",
                p(PagingQueuePriority::Normal),
            ),
            (
                "D3DDDI_PAGINGQUEUE_PRIORITY_ABOVE_NORMAL",
                p(PagingQueuePriority::AboveNormal),
            ),
            (
                "D3DKMT_ESCAPE_DRIVERPRIVATE",
                EscapeType::DriverPrivate.raw().into(),
            ),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn bit_fields_match_the_sdk() {
        use escape_flags as e;
        abi_bits!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_CREATEDEVICEFLAGS" => {
                LegacyMode = device_flags::LEGACY_MODE,
                RequestVSync = device_flags::REQUEST_VSYNC,
                DisableGpuTimeout = device_flags::DISABLE_GPU_TIMEOUT,
            },
            "D3DDDI_ESCAPEFLAGS" => {
                HardwareAccess = e::HARDWARE_ACCESS,
                DeviceStatusQuery = e::DEVICE_STATUS_QUERY,
                ChangeFrameLatency = e::CHANGE_FRAME_LATENCY,
                NoAdapterSynchronization = e::NO_ADAPTER_SYNCHRONIZATION,
                VirtualMachineData = e::VIRTUAL_MACHINE_DATA,
                DriverKnownEscape = e::DRIVER_KNOWN_ESCAPE,
                DriverCommonEscape = e::DRIVER_COMMON_ESCAPE,
            },
        );
    }
}
