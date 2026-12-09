//! The backend's entry points ([`calls`](super::calls)), loaded with the
//! detection ones.

use core::ffi::c_void;

use super::calls::{
    CtxSetCurrent, EventCreate, EventDestroy, EventElapsedTime, EventQuery, EventRecord,
    FuncGetParamInfo, LaunchKernel, MemAlloc, MemFree, MemFreeHost, MemHostAlloc,
    MemHostGetDevicePointer, MemcpyAsync, ModuleGetFunction, ModuleLoadData, ModuleUnload,
    PrimaryCtxRelease, PrimaryCtxRetain, StreamCreate, StreamDestroy, StreamSynchronize,
};
use super::library::get;

/// Everything the backend calls; [`func_get_param_info`](Self::func_get_param_info)
/// is newer (CUDA 12.4) and only checks arguments.
#[derive(Debug)]
pub(crate) struct Run {
    pub(crate) primary_ctx_retain: PrimaryCtxRetain,
    pub(crate) primary_ctx_release: PrimaryCtxRelease,
    pub(crate) ctx_set_current: CtxSetCurrent,
    pub(crate) stream_create: StreamCreate,
    pub(crate) stream_destroy: StreamDestroy,
    pub(crate) stream_synchronize: StreamSynchronize,
    pub(crate) mem_alloc: MemAlloc,
    pub(crate) mem_free: MemFree,
    pub(crate) mem_host_alloc: MemHostAlloc,
    pub(crate) mem_free_host: MemFreeHost,
    pub(crate) mem_host_get_device_pointer: MemHostGetDevicePointer,
    pub(crate) memcpy_async: MemcpyAsync,
    pub(crate) module_load_data: ModuleLoadData,
    pub(crate) module_unload: ModuleUnload,
    pub(crate) module_get_function: ModuleGetFunction,
    pub(crate) func_get_param_info: Option<FuncGetParamInfo>,
    pub(crate) launch_kernel: LaunchKernel,
    pub(crate) event_create: EventCreate,
    pub(crate) event_record: EventRecord,
    pub(crate) event_query: EventQuery,
    pub(crate) event_elapsed_time: EventElapsedTime,
    pub(crate) event_destroy: EventDestroy,
}

impl Run {
    /// # Safety
    ///
    /// `m` is the loaded CUDA driver library.
    pub(super) unsafe fn load(m: *mut c_void) -> Option<Run> {
        // SAFETY: each name is the export with the signature its field's
        // type spells (`calls`, checked against `cuda.h`).
        unsafe {
            Some(Run {
                primary_ctx_retain: get(m, c"cuDevicePrimaryCtxRetain")?,
                primary_ctx_release: get(m, c"cuDevicePrimaryCtxRelease_v2")?,
                ctx_set_current: get(m, c"cuCtxSetCurrent")?,
                stream_create: get(m, c"cuStreamCreate")?,
                stream_destroy: get(m, c"cuStreamDestroy_v2")?,
                stream_synchronize: get(m, c"cuStreamSynchronize")?,
                mem_alloc: get(m, c"cuMemAlloc_v2")?,
                mem_free: get(m, c"cuMemFree_v2")?,
                mem_host_alloc: get(m, c"cuMemHostAlloc")?,
                mem_free_host: get(m, c"cuMemFreeHost")?,
                mem_host_get_device_pointer: get(m, c"cuMemHostGetDevicePointer_v2")?,
                memcpy_async: get(m, c"cuMemcpyAsync")?,
                module_load_data: get(m, c"cuModuleLoadData")?,
                module_unload: get(m, c"cuModuleUnload")?,
                module_get_function: get(m, c"cuModuleGetFunction")?,
                func_get_param_info: get(m, c"cuFuncGetParamInfo"),
                launch_kernel: get(m, c"cuLaunchKernel")?,
                event_create: get(m, c"cuEventCreate")?,
                event_record: get(m, c"cuEventRecord")?,
                event_query: get(m, c"cuEventQuery")?,
                event_elapsed_time: get(m, c"cuEventElapsedTime_v2")
                    .or_else(|| get(m, c"cuEventElapsedTime"))?,
                event_destroy: get(m, c"cuEventDestroy_v2")?,
            })
        }
    }
}
