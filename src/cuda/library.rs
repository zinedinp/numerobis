//! The CUDA driver library (`nvcuda.dll`, `libcuda.so.1`), loaded at first
//! use and never unloaded, and the entry points detection calls.

use core::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

use super::api::{
    DeviceGet, DeviceGetAttribute, DeviceGetCount, DeviceGetLuid, DeviceGetName, DeviceGetUuid,
    DeviceTotalMem, DriverGetVersion, GetErrorName, Init,
};

type Void = unsafe extern "system" fn();

/// The entry points; the `Option`s are missing from older drivers (or,
/// the LUID, outside Windows).
#[derive(Debug)]
pub(crate) struct Driver {
    pub(crate) init: Init,
    pub(crate) get_version: DriverGetVersion,
    pub(crate) device_get_count: DeviceGetCount,
    pub(crate) device_get: DeviceGet,
    pub(crate) device_get_name: DeviceGetName,
    pub(crate) device_get_attribute: DeviceGetAttribute,
    pub(crate) device_total_mem: DeviceTotalMem,
    pub(crate) device_get_luid: Option<DeviceGetLuid>,
    pub(crate) device_get_uuid: Option<DeviceGetUuid>,
    pub(crate) get_error_name: Option<GetErrorName>,
    /// What the backend calls ([`Run`](super::table::Run)); `None` from a
    /// driver without every one of them.
    #[cfg(target_pointer_width = "64")]
    pub(crate) run: Option<super::table::Run>,
}

/// The driver library, loaded once; `None` without one.
pub(crate) fn driver() -> Option<&'static Driver> {
    static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();
    DRIVER.get_or_init(load).as_ref()
}

fn load() -> Option<Driver> {
    let m = open()?;
    // SAFETY: each name is the Driver API function whose signature the
    // field's type spells (see `api`); the library stays loaded.
    unsafe {
        Some(Driver {
            init: get(m, c"cuInit")?,
            get_version: get(m, c"cuDriverGetVersion")?,
            device_get_count: get(m, c"cuDeviceGetCount")?,
            device_get: get(m, c"cuDeviceGet")?,
            device_get_name: get(m, c"cuDeviceGetName")?,
            device_get_attribute: get(m, c"cuDeviceGetAttribute")?,
            device_total_mem: get(m, c"cuDeviceTotalMem_v2")?,
            device_get_luid: get(m, c"cuDeviceGetLuid"),
            device_get_uuid: get(m, c"cuDeviceGetUuid_v2").or_else(|| get(m, c"cuDeviceGetUuid")),
            get_error_name: get(m, c"cuGetErrorName"),
            #[cfg(target_pointer_width = "64")]
            run: super::table::Run::load(m),
        })
    }
}

/// The export `name` as `F`.
///
/// # Safety
///
/// `F` is a function pointer type with the export's real signature.
pub(super) unsafe fn get<F: Copy>(m: *mut c_void, name: &CStr) -> Option<F> {
    const { assert!(size_of::<F>() == size_of::<Void>()) };
    // SAFETY: a loaded module and a NUL-terminated name.
    let f = unsafe { symbol(m, name.as_ptr()) }?;
    // SAFETY: the caller's promise; both are function pointers.
    Some(unsafe { core::mem::transmute_copy::<Void, F>(&f) })
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    // The same signature as in `vulkan::loader` and `os::windows::kmt`.
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> Option<Void>;
}

#[cfg(windows)]
fn open() -> Option<*mut c_void> {
    // SAFETY: a NUL-terminated name; the library stays loaded.
    let m = unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) };
    (!m.is_null()).then_some(m)
}

#[cfg(windows)]
unsafe fn symbol(m: *mut c_void, name: *const c_char) -> Option<Void> {
    // SAFETY: the caller's module and name.
    unsafe { GetProcAddress(m, name) }
}

#[cfg(unix)]
fn open() -> Option<*mut c_void> {
    [c"libcuda.so.1", c"libcuda.so"].iter().find_map(|name| {
        // SAFETY: a NUL-terminated name; the library stays loaded.
        let m = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        (!m.is_null()).then_some(m)
    })
}

#[cfg(unix)]
unsafe fn symbol(m: *mut c_void, name: *const c_char) -> Option<Void> {
    // SAFETY: the caller's module and name.
    let f = unsafe { libc::dlsym(m, name) };
    // SAFETY: a non-null export is a function here.
    (!f.is_null()).then(|| unsafe { core::mem::transmute::<*mut c_void, Void>(f) })
}

#[cfg(not(any(windows, unix)))]
fn open() -> Option<*mut c_void> {
    None
}

#[cfg(not(any(windows, unix)))]
unsafe fn symbol(_: *mut c_void, _: *const c_char) -> Option<Void> {
    None
}
