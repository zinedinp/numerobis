//! The Driver API calls the `cuda` backend makes (contexts, streams,
//! memory, modules, launches, events), declared by hand from NVIDIA's
//! reference like [`api`](super::api), and checked against `cuda.h` where
//! a toolkit is installed. 64-bit only: `CUdeviceptr` is 32 bits wide on
//! a 32-bit build.

use core::ffi::{c_char, c_void};

use super::api::CuDevice;

/// `CUdeviceptr` on a 64-bit build.
pub(crate) type DevicePtr = u64;
/// `CUcontext`, `CUstream`, `CUmodule`, `CUfunction`, `CUevent`: opaque
/// pointers.
pub(crate) type Handle = *mut c_void;

/// More `CUresult` values the backend tells apart.
pub(crate) mod status {
    pub(crate) const OUT_OF_MEMORY: i32 = 2;
    /// `cuModuleGetFunction`: no such entry point.
    pub(crate) const NOT_FOUND: i32 = 500;
    /// `cuEventQuery`: recorded work not done yet.
    pub(crate) const NOT_READY: i32 = 600;
    /// A kernel touched memory it may not: the context is lost.
    pub(crate) const ILLEGAL_ADDRESS: i32 = 700;
    /// First and last of the other errors that lose the context
    /// (hardware stack error ... launch failed).
    pub(crate) const STICKY: core::ops::RangeInclusive<i32> = 714..=719;
}

/// `cuMemHostAlloc` flags.
pub(crate) mod host_alloc {
    /// Pinned for every context, not only the current one.
    pub(crate) const PORTABLE: u32 = 0x01;
    /// Mapped into the device's address space.
    pub(crate) const DEVICEMAP: u32 = 0x02;
}

/// `CU_STREAM_NON_BLOCKING`: no implicit sync with the legacy default
/// stream.
pub(crate) const STREAM_NON_BLOCKING: u32 = 0x1;

/// `cuDevicePrimaryCtxRetain(CUcontext *, CUdevice)`.
pub(crate) type PrimaryCtxRetain = unsafe extern "system" fn(*mut Handle, CuDevice) -> i32;
/// `cuDevicePrimaryCtxRelease_v2(CUdevice)`.
pub(crate) type PrimaryCtxRelease = unsafe extern "system" fn(CuDevice) -> i32;
/// `cuCtxSetCurrent(CUcontext)`.
pub(crate) type CtxSetCurrent = unsafe extern "system" fn(Handle) -> i32;
/// `cuStreamCreate(CUstream *, unsigned int Flags)`.
pub(crate) type StreamCreate = unsafe extern "system" fn(*mut Handle, u32) -> i32;
/// `cuStreamDestroy_v2(CUstream)`.
pub(crate) type StreamDestroy = unsafe extern "system" fn(Handle) -> i32;
/// `cuStreamSynchronize(CUstream)`.
pub(crate) type StreamSynchronize = unsafe extern "system" fn(Handle) -> i32;
/// `cuMemAlloc_v2(CUdeviceptr *, size_t)`.
pub(crate) type MemAlloc = unsafe extern "system" fn(*mut DevicePtr, usize) -> i32;
/// `cuMemFree_v2(CUdeviceptr)`.
pub(crate) type MemFree = unsafe extern "system" fn(DevicePtr) -> i32;
/// `cuMemHostAlloc(void **, size_t, unsigned int Flags)`.
pub(crate) type MemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32;
/// `cuMemFreeHost(void *)`.
pub(crate) type MemFreeHost = unsafe extern "system" fn(*mut c_void) -> i32;
/// `cuMemHostGetDevicePointer_v2(CUdeviceptr *, void *, unsigned int)`.
pub(crate) type MemHostGetDevicePointer =
    unsafe extern "system" fn(*mut DevicePtr, *mut c_void, u32) -> i32;
/// `cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t, CUstream)`:
/// either side may be mapped host memory (unified addressing).
pub(crate) type MemcpyAsync = unsafe extern "system" fn(DevicePtr, DevicePtr, usize, Handle) -> i32;
/// `cuModuleLoadData(CUmodule *, const void *image)`: a cubin, or PTX text
/// ending in NUL (the driver compiles it).
pub(crate) type ModuleLoadData = unsafe extern "system" fn(*mut Handle, *const c_void) -> i32;
/// `cuModuleUnload(CUmodule)`.
pub(crate) type ModuleUnload = unsafe extern "system" fn(Handle) -> i32;
/// `cuModuleGetFunction(CUfunction *, CUmodule, const char *)`.
pub(crate) type ModuleGetFunction =
    unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> i32;
/// `cuFuncGetParamInfo(CUfunction, size_t index, size_t *offset, size_t
/// *size)`: CUDA 12.4 and later.
pub(crate) type FuncGetParamInfo =
    unsafe extern "system" fn(Handle, usize, *mut usize, *mut usize) -> i32;
/// `cuLaunchKernel(f, grid x y z, block x y z, sharedMemBytes, stream,
/// kernelParams, extra)`.
pub(crate) type LaunchKernel = unsafe extern "system" fn(
    Handle,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    Handle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
/// `cuEventCreate(CUevent *, unsigned int Flags)`.
pub(crate) type EventCreate = unsafe extern "system" fn(*mut Handle, u32) -> i32;
/// `cuEventRecord(CUevent, CUstream)`.
pub(crate) type EventRecord = unsafe extern "system" fn(Handle, Handle) -> i32;
/// `cuEventQuery(CUevent)`: `CUDA_SUCCESS` or `CUDA_ERROR_NOT_READY`.
pub(crate) type EventQuery = unsafe extern "system" fn(Handle) -> i32;
/// `cuEventElapsedTime_v2(float *ms, CUevent start, CUevent end)`.
pub(crate) type EventElapsedTime = unsafe extern "system" fn(*mut f32, Handle, Handle) -> i32;
/// `cuEventDestroy_v2(CUevent)`.
pub(crate) type EventDestroy = unsafe extern "system" fn(Handle) -> i32;

#[cfg(all(test, target_pointer_width = "64", any(target_os = "linux", windows)))]
mod tests {
    use super::*;
    use crate::runtime::os::abi::check_constants_in;

    /// The names are `cuda.h`'s macros, so that the check takes the
    /// function the header maps each to (`cuMemAlloc` → `cuMemAlloc_v2`).
    #[test]
    fn calls_match_cuda_h() {
        let same = |f: &str, ty: &str| {
            format!("__builtin_types_compatible_p(__typeof__(&{f}), CUresult (CUDAAPI *){ty})")
        };
        let signatures = [
            same("cuDevicePrimaryCtxRetain", "(CUcontext *, CUdevice)"),
            same("cuDevicePrimaryCtxRelease", "(CUdevice)"),
            same("cuCtxSetCurrent", "(CUcontext)"),
            same("cuStreamCreate", "(CUstream *, unsigned int)"),
            same("cuStreamDestroy", "(CUstream)"),
            same("cuStreamSynchronize", "(CUstream)"),
            same("cuMemAlloc", "(CUdeviceptr *, size_t)"),
            same("cuMemFree", "(CUdeviceptr)"),
            same("cuMemHostAlloc", "(void **, size_t, unsigned int)"),
            same("cuMemFreeHost", "(void *)"),
            same(
                "cuMemHostGetDevicePointer",
                "(CUdeviceptr *, void *, unsigned int)",
            ),
            same(
                "cuMemcpyAsync",
                "(CUdeviceptr, CUdeviceptr, size_t, CUstream)",
            ),
            same("cuModuleLoadData", "(CUmodule *, const void *)"),
            same("cuModuleUnload", "(CUmodule)"),
            same(
                "cuModuleGetFunction",
                "(CUfunction *, CUmodule, const char *)",
            ),
            same(
                "cuFuncGetParamInfo",
                "(CUfunction, size_t, size_t *, size_t *)",
            ),
            same(
                "cuLaunchKernel",
                "(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, \
                 unsigned int, unsigned int, unsigned int, CUstream, void **, void **)",
            ),
            same("cuEventCreate", "(CUevent *, unsigned int)"),
            same("cuEventRecord", "(CUevent, CUstream)"),
            same("cuEventQuery", "(CUevent)"),
            same("cuEventElapsedTime", "(float *, CUevent, CUevent)"),
            same("cuEventDestroy", "(CUevent)"),
        ];
        let mut want: Vec<(&str, u64)> = signatures.iter().map(|s| (s.as_str(), 1)).collect();
        want.extend([
            ("sizeof(CUdeviceptr)", size_of::<DevicePtr>() as u64),
            ("sizeof(CUcontext)", size_of::<Handle>() as u64),
            ("CUDA_ERROR_OUT_OF_MEMORY", status::OUT_OF_MEMORY as u64),
            ("CUDA_ERROR_NOT_FOUND", status::NOT_FOUND as u64),
            ("CUDA_ERROR_NOT_READY", status::NOT_READY as u64),
            ("CUDA_ERROR_ILLEGAL_ADDRESS", status::ILLEGAL_ADDRESS as u64),
            (
                "CUDA_ERROR_HARDWARE_STACK_ERROR",
                status::STICKY.start().unsigned_abs().into(),
            ),
            (
                "CUDA_ERROR_LAUNCH_FAILED",
                status::STICKY.end().unsigned_abs().into(),
            ),
            ("CU_MEMHOSTALLOC_PORTABLE", host_alloc::PORTABLE.into()),
            ("CU_MEMHOSTALLOC_DEVICEMAP", host_alloc::DEVICEMAP.into()),
            ("CU_STREAM_NON_BLOCKING", STREAM_NON_BLOCKING.into()),
        ]);
        check_constants_in(super::super::toolkit::include(), &["cuda.h"], &want);
    }
}
