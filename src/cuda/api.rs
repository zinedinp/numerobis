//! The CUDA Driver API calls detection makes, declared by hand from
//! NVIDIA's Driver API reference (`CUresult`, `CUdevice`,
//! `CUdevice_attribute`), not from `cuda.h`. `CUDAAPI` is `__stdcall` on
//! 32-bit Windows and the C convention elsewhere: `extern "system"`.

use core::ffi::c_char;

/// `CUdevice`: an ordinal handle.
pub(crate) type CuDevice = i32;

/// `CUresult` values detection tells apart; any other is shown with
/// `cuGetErrorName`.
pub(crate) mod result {
    pub(crate) const SUCCESS: i32 = 0;
    pub(crate) const NO_DEVICE: i32 = 100;
}

/// `CUdevice_attribute` values read here.
pub(crate) mod attribute {
    pub(crate) const WARP_SIZE: i32 = 10;
    pub(crate) const MULTIPROCESSOR_COUNT: i32 = 16;
    pub(crate) const INTEGRATED: i32 = 18;
    pub(crate) const PCI_BUS_ID: i32 = 33;
    pub(crate) const PCI_DEVICE_ID: i32 = 34;
    /// Windows: the device runs the TCC driver (compute only), not WDDM.
    pub(crate) const TCC_DRIVER: i32 = 35;
    pub(crate) const L2_CACHE_SIZE: i32 = 38;
    pub(crate) const PCI_DOMAIN_ID: i32 = 50;
    pub(crate) const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    pub(crate) const COMPUTE_CAPABILITY_MINOR: i32 = 76;
}

/// `cuInit(unsigned int Flags)`; `Flags` must be 0.
pub(crate) type Init = unsafe extern "system" fn(u32) -> i32;
/// `cuDriverGetVersion(int *)`: `1000 * major + 10 * minor`.
pub(crate) type DriverGetVersion = unsafe extern "system" fn(*mut i32) -> i32;
/// `cuDeviceGetCount(int *)`.
pub(crate) type DeviceGetCount = unsafe extern "system" fn(*mut i32) -> i32;
/// `cuDeviceGet(CUdevice *, int ordinal)`.
pub(crate) type DeviceGet = unsafe extern "system" fn(*mut CuDevice, i32) -> i32;
/// `cuDeviceGetName(char *name, int len, CUdevice)`.
pub(crate) type DeviceGetName = unsafe extern "system" fn(*mut c_char, i32, CuDevice) -> i32;
/// `cuDeviceGetAttribute(int *, CUdevice_attribute, CUdevice)`.
pub(crate) type DeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, CuDevice) -> i32;
/// `cuDeviceTotalMem_v2(size_t *, CUdevice)`.
pub(crate) type DeviceTotalMem = unsafe extern "system" fn(*mut usize, CuDevice) -> i32;
/// `cuDeviceGetLuid(char luid[8], unsigned int *deviceNodeMask, CUdevice)`:
/// Windows only, `CUDA_ERROR_NOT_SUPPORTED` under TCC.
pub(crate) type DeviceGetLuid = unsafe extern "system" fn(*mut c_char, *mut u32, CuDevice) -> i32;
/// `cuDeviceGetUuid_v2(CUuuid *, CUdevice)`; `CUuuid` is 16 bytes.
pub(crate) type DeviceGetUuid = unsafe extern "system" fn(*mut [u8; 16], CuDevice) -> i32;
/// `cuGetErrorName(CUresult, const char **)`.
pub(crate) type GetErrorName = unsafe extern "system" fn(i32, *mut *const c_char) -> i32;

#[cfg(all(test, any(target_os = "linux", windows)))]
mod tests {
    use super::*;
    use crate::runtime::os::abi::check_constants_in;

    /// Each hand-written value and signature against the installed
    /// toolkit's `cuda.h`; skipped without one. A signature is spelled
    /// once more in C from the Rust type above it and must be the
    /// header's (`__builtin_types_compatible_p`).
    #[test]
    fn declarations_match_cuda_h() {
        let same = |f: &str, ty: &str| {
            format!("__builtin_types_compatible_p(__typeof__(&{f}), CUresult (CUDAAPI *){ty})")
        };
        let signatures = [
            same("cuInit", "(unsigned int)"),
            same("cuDriverGetVersion", "(int *)"),
            same("cuDeviceGetCount", "(int *)"),
            same("cuDeviceGet", "(CUdevice *, int)"),
            same("cuDeviceGetName", "(char *, int, CUdevice)"),
            same(
                "cuDeviceGetAttribute",
                "(int *, CUdevice_attribute, CUdevice)",
            ),
            same("cuDeviceTotalMem_v2", "(size_t *, CUdevice)"),
            same("cuDeviceGetUuid_v2", "(CUuuid *, CUdevice)"),
            same("cuGetErrorName", "(CUresult, const char **)"),
        ];
        let mut want: Vec<(&str, u64)> = signatures.iter().map(|s| (s.as_str(), 1)).collect();
        if cfg!(windows) {
            want.push((
                "__builtin_types_compatible_p(__typeof__(&cuDeviceGetLuid), \
                 CUresult (CUDAAPI *)(char *, unsigned int *, CUdevice))",
                1,
            ));
        }
        let size = |n: usize| n as u64;
        want.extend([
            ("sizeof(CUresult)", size(size_of::<i32>())),
            ("sizeof(CUdevice)", size(size_of::<CuDevice>())),
            ("sizeof(CUuuid)", 16),
            ("CUDA_SUCCESS", result::SUCCESS.cast_unsigned().into()),
            (
                "CUDA_ERROR_NO_DEVICE",
                result::NO_DEVICE.cast_unsigned().into(),
            ),
        ]);
        let a = |v: i32| u64::from(v.cast_unsigned());
        want.extend([
            ("CU_DEVICE_ATTRIBUTE_WARP_SIZE", a(attribute::WARP_SIZE)),
            (
                "CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT",
                a(attribute::MULTIPROCESSOR_COUNT),
            ),
            ("CU_DEVICE_ATTRIBUTE_INTEGRATED", a(attribute::INTEGRATED)),
            ("CU_DEVICE_ATTRIBUTE_PCI_BUS_ID", a(attribute::PCI_BUS_ID)),
            (
                "CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID",
                a(attribute::PCI_DEVICE_ID),
            ),
            ("CU_DEVICE_ATTRIBUTE_TCC_DRIVER", a(attribute::TCC_DRIVER)),
            (
                "CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE",
                a(attribute::L2_CACHE_SIZE),
            ),
            (
                "CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID",
                a(attribute::PCI_DOMAIN_ID),
            ),
            (
                "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR",
                a(attribute::COMPUTE_CAPABILITY_MAJOR),
            ),
            (
                "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR",
                a(attribute::COMPUTE_CAPABILITY_MINOR),
            ),
        ]);
        check_constants_in(super::super::toolkit::include(), &["cuda.h"], &want);
    }
}
