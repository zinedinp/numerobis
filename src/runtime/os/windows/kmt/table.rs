//! The thunk tables, one per area (as [`types`](super::super::types) is
//! split). A group loads whole or not at all: the adapter group is what
//! every WDDM Windows has, the others are WDDM 2 (Windows 10), hardware
//! queues WDDM 2.2 (Windows 10 1709).

use super::{Module, Thunk};
use crate::runtime::error::{Error, Result};
use crate::runtime::os::windows::types::{
    CloseAdapter, CreateAllocation, CreateContextVirtual, CreateDevice, CreateHwQueue,
    CreatePagingQueue, CreateSyncObject2, DestroyAllocation2, DestroyContext, DestroyDevice,
    DestroyHwQueue, DestroyPagingQueue, DestroySyncObject, EnumAdapters2, EnumAdapters3, Escape,
    Evict, FreeGpuVa, Lock2, MakeResident, MapGpuVa, OpenAdapterFromLuid, QueryAdapterInfo,
    QueryVideoMemoryInfo, ReserveGpuVa, SignalFromCpu, SignalFromGpu, SubmitCommand,
    SubmitToHwQueue, Unlock2, WaitFromCpu, WaitFromGpu,
};

/// Every thunk this crate uses, by area.
#[derive(Debug)]
pub(crate) struct Kmt {
    pub(crate) adapter: AdapterThunks,
    device: Option<DeviceThunks>,
    memory: Option<MemoryThunks>,
    sync: Option<SyncThunks>,
    submit: Option<SubmitThunks>,
    hw_queue: Option<HwQueueThunks>,
}

impl Kmt {
    /// # Safety
    ///
    /// `m` is `gdi32.dll` (whose `D3DKMT*` exports have the signatures the
    /// tables name), loaded for the rest of the process.
    pub(crate) unsafe fn load(m: &Module) -> Option<Kmt> {
        // SAFETY: the caller's promise, passed on.
        unsafe {
            Some(Kmt {
                adapter: AdapterThunks::load(m)?,
                device: DeviceThunks::load(m),
                memory: MemoryThunks::load(m),
                sync: SyncThunks::load(m),
                submit: SubmitThunks::load(m),
                hw_queue: HwQueueThunks::load(m),
            })
        }
    }

    pub(crate) fn device(&self) -> Result<&DeviceThunks> {
        need(self.device.as_ref(), "device")
    }

    pub(crate) fn memory(&self) -> Result<&MemoryThunks> {
        need(self.memory.as_ref(), "memory")
    }

    pub(crate) fn sync(&self) -> Result<&SyncThunks> {
        need(self.sync.as_ref(), "synchronization")
    }

    pub(crate) fn submit(&self) -> Result<&SubmitThunks> {
        need(self.submit.as_ref(), "context")
    }

    pub(crate) fn hw_queue(&self) -> Result<&HwQueueThunks> {
        need(self.hw_queue.as_ref(), "hardware queue")
    }
}

fn need<'a, T>(group: Option<&'a T>, what: &str) -> Result<&'a T> {
    group.ok_or_else(|| Error::Unsupported(format!("gdi32.dll without the D3DKMT {what} thunks")))
}

/// Listing, opening and querying adapters (every WDDM Windows; the two
/// `Option`s are newer).
#[derive(Debug)]
pub(crate) struct AdapterThunks {
    pub(crate) enum_adapters2: Thunk<EnumAdapters2>,
    pub(crate) open_adapter_from_luid: Thunk<OpenAdapterFromLuid>,
    pub(crate) close_adapter: Thunk<CloseAdapter>,
    pub(crate) query_adapter_info: Thunk<QueryAdapterInfo>,
    /// Windows 10 2004 and later.
    pub(crate) enum_adapters3: Option<Thunk<EnumAdapters3>>,
    /// Windows 10 1607 and later.
    pub(crate) query_video_memory_info: Option<Thunk<QueryVideoMemoryInfo>>,
}

impl AdapterThunks {
    unsafe fn load(m: &Module) -> Option<Self> {
        // SAFETY (each `get`): see `Kmt::load`.
        unsafe {
            Some(AdapterThunks {
                enum_adapters2: m.get(c"D3DKMTEnumAdapters2")?,
                open_adapter_from_luid: m.get(c"D3DKMTOpenAdapterFromLuid")?,
                close_adapter: m.get(c"D3DKMTCloseAdapter")?,
                query_adapter_info: m.get(c"D3DKMTQueryAdapterInfo")?,
                enum_adapters3: m.get(c"D3DKMTEnumAdapters3"),
                query_video_memory_info: m.get(c"D3DKMTQueryVideoMemoryInfo"),
            })
        }
    }
}

/// Devices, paging queues, escapes.
#[derive(Debug)]
pub(crate) struct DeviceThunks {
    pub(crate) create_device: Thunk<CreateDevice>,
    pub(crate) destroy_device: Thunk<DestroyDevice>,
    pub(crate) create_paging_queue: Thunk<CreatePagingQueue>,
    pub(crate) destroy_paging_queue: Thunk<DestroyPagingQueue>,
    pub(crate) escape: Thunk<Escape>,
}

impl DeviceThunks {
    unsafe fn load(m: &Module) -> Option<Self> {
        // SAFETY (each `get`): see `Kmt::load`.
        unsafe {
            Some(DeviceThunks {
                create_device: m.get(c"D3DKMTCreateDevice")?,
                destroy_device: m.get(c"D3DKMTDestroyDevice")?,
                create_paging_queue: m.get(c"D3DKMTCreatePagingQueue")?,
                destroy_paging_queue: m.get(c"D3DKMTDestroyPagingQueue")?,
                escape: m.get(c"D3DKMTEscape")?,
            })
        }
    }
}

/// Allocations, CPU locks, GPU virtual addresses, residency.
#[derive(Debug)]
pub(crate) struct MemoryThunks {
    pub(crate) create_allocation2: Thunk<CreateAllocation>,
    pub(crate) destroy_allocation2: Thunk<DestroyAllocation2>,
    pub(crate) lock2: Thunk<Lock2>,
    pub(crate) unlock2: Thunk<Unlock2>,
    pub(crate) reserve_gpu_va: Thunk<ReserveGpuVa>,
    pub(crate) map_gpu_va: Thunk<MapGpuVa>,
    pub(crate) free_gpu_va: Thunk<FreeGpuVa>,
    pub(crate) make_resident: Thunk<MakeResident>,
    pub(crate) evict: Thunk<Evict>,
}

impl MemoryThunks {
    unsafe fn load(m: &Module) -> Option<Self> {
        // SAFETY (each `get`): see `Kmt::load`.
        unsafe {
            Some(MemoryThunks {
                create_allocation2: m.get(c"D3DKMTCreateAllocation2")?,
                destroy_allocation2: m.get(c"D3DKMTDestroyAllocation2")?,
                lock2: m.get(c"D3DKMTLock2")?,
                unlock2: m.get(c"D3DKMTUnlock2")?,
                reserve_gpu_va: m.get(c"D3DKMTReserveGpuVirtualAddress")?,
                map_gpu_va: m.get(c"D3DKMTMapGpuVirtualAddress")?,
                free_gpu_va: m.get(c"D3DKMTFreeGpuVirtualAddress")?,
                make_resident: m.get(c"D3DKMTMakeResident")?,
                evict: m.get(c"D3DKMTEvict")?,
            })
        }
    }
}

/// Synchronization objects, signal and wait.
#[derive(Debug)]
pub(crate) struct SyncThunks {
    pub(crate) create: Thunk<CreateSyncObject2>,
    pub(crate) destroy: Thunk<DestroySyncObject>,
    pub(crate) wait_from_cpu: Thunk<WaitFromCpu>,
    pub(crate) signal_from_cpu: Thunk<SignalFromCpu>,
    pub(crate) wait_from_gpu: Thunk<WaitFromGpu>,
    pub(crate) signal_from_gpu: Thunk<SignalFromGpu>,
}

impl SyncThunks {
    unsafe fn load(m: &Module) -> Option<Self> {
        // SAFETY (each `get`): see `Kmt::load`.
        unsafe {
            Some(SyncThunks {
                create: m.get(c"D3DKMTCreateSynchronizationObject2")?,
                destroy: m.get(c"D3DKMTDestroySynchronizationObject")?,
                wait_from_cpu: m.get(c"D3DKMTWaitForSynchronizationObjectFromCpu")?,
                signal_from_cpu: m.get(c"D3DKMTSignalSynchronizationObjectFromCpu")?,
                wait_from_gpu: m.get(c"D3DKMTWaitForSynchronizationObjectFromGpu")?,
                signal_from_gpu: m.get(c"D3DKMTSignalSynchronizationObjectFromGpu")?,
            })
        }
    }
}

/// Contexts and submission to them.
#[derive(Debug)]
pub(crate) struct SubmitThunks {
    pub(crate) create_context_virtual: Thunk<CreateContextVirtual>,
    pub(crate) destroy_context: Thunk<DestroyContext>,
    pub(crate) submit_command: Thunk<SubmitCommand>,
}

impl SubmitThunks {
    unsafe fn load(m: &Module) -> Option<Self> {
        // SAFETY (each `get`): see `Kmt::load`.
        unsafe {
            Some(SubmitThunks {
                create_context_virtual: m.get(c"D3DKMTCreateContextVirtual")?,
                destroy_context: m.get(c"D3DKMTDestroyContext")?,
                submit_command: m.get(c"D3DKMTSubmitCommand")?,
            })
        }
    }
}

/// Hardware queues (hardware scheduling).
#[derive(Debug)]
pub(crate) struct HwQueueThunks {
    pub(crate) create: Thunk<CreateHwQueue>,
    pub(crate) destroy: Thunk<DestroyHwQueue>,
    pub(crate) submit: Thunk<SubmitToHwQueue>,
}

impl HwQueueThunks {
    unsafe fn load(m: &Module) -> Option<Self> {
        // SAFETY (each `get`): see `Kmt::load`.
        unsafe {
            Some(HwQueueThunks {
                create: m.get(c"D3DKMTCreateHwQueue")?,
                destroy: m.get(c"D3DKMTDestroyHwQueue")?,
                submit: m.get(c"D3DKMTSubmitCommandToHwQueue")?,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::kmt;

    /// The Windows this runs on (Windows 11) has every group.
    #[test]
    fn every_group_loads_here() {
        let k = kmt().expect("gdi32.dll with D3DKMT");
        assert!(k.adapter.enum_adapters3.is_some(), "Windows 10 2004+");
        assert!(
            k.adapter.query_video_memory_info.is_some(),
            "Windows 10 1607+"
        );
        k.device().unwrap();
        k.memory().unwrap();
        k.sync().unwrap();
        k.submit().unwrap();
        k.hw_queue().unwrap();
    }
}
