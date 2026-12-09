//! Whether Vulkan is there at all: the loader, its version, and the devices
//! its drivers list, read through a short-lived instance. For a launcher
//! that picks the graphics API before the game starts; the game itself goes
//! through [`Instance`] and [`Probe`](super::Probe).
//!
//! This is the one place numerobis calls Vulkan itself: it opens the loader
//! (`vulkan-1.dll`, `libvulkan.so.1`, `libvulkan.1.dylib`), creates an
//! instance without layers or surfaces, lists the devices and destroys it.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;

use super::device::{DeviceInfo, PropertiesQuery, PropertyChain};
use super::{ApiVersion, Instance};

/// What the loader says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Loader {
    /// No Vulkan loader could be opened.
    Missing,
    /// A loader, but `vkCreateInstance` failed (`VkResult` as given): no
    /// driver (ICD) installed, or a broken one.
    NoInstance { version: ApiVersion, result: i32 },
    /// A loader and an instance: its version and every device listed.
    Found {
        version: ApiVersion,
        devices: Vec<DeviceInfo>,
    },
}

impl Loader {
    /// The devices listed; empty without a loader or instance.
    #[must_use]
    pub fn devices(&self) -> &[DeviceInfo] {
        match self {
            Self::Found { devices, .. } => devices,
            _ => &[],
        }
    }
}

impl fmt::Display for Loader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => f.write_str("no Vulkan loader"),
            Self::NoInstance { version, result } => {
                write!(
                    f,
                    "Vulkan {version} loader, vkCreateInstance failed ({result})"
                )
            }
            Self::Found { version, devices } => {
                write!(f, "Vulkan {version} loader, {} device(s)", devices.len())
            }
        }
    }
}

type Void = unsafe extern "system" fn();
type GetInstanceProcAddr = unsafe extern "system" fn(*mut c_void, *const c_char) -> Option<Void>;
type EnumerateInstanceVersion = unsafe extern "system" fn(*mut u32) -> i32;
type EnumerateInstanceExtensionProperties =
    unsafe extern "system" fn(*const c_char, *mut u32, *mut ExtensionProperties) -> i32;
type EnumerateDeviceExtensionProperties = unsafe extern "system" fn(
    *mut c_void,
    *const c_char,
    *mut u32,
    *mut ExtensionProperties,
) -> i32;
type CreateInstance =
    unsafe extern "system" fn(*const InstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
type DestroyInstance = unsafe extern "system" fn(*mut c_void, *const c_void);
type EnumeratePhysicalDevices =
    unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
type GetPhysicalDeviceProperties = unsafe extern "system" fn(*mut c_void, *mut c_void);

const SUCCESS: i32 = 0;
const INCOMPLETE: i32 = 5;
const APPLICATION_INFO: i32 = 0;
const INSTANCE_CREATE_INFO: i32 = 1;
/// `sizeof(VkPhysicalDeviceProperties)` on every target, rounded up.
const PROPERTIES_BYTES: usize = 1024;

#[repr(C)]
struct ExtensionProperties {
    name: [c_char; 256],
    spec_version: u32,
}

#[repr(C)]
struct ApplicationInfo {
    s_type: i32,
    p_next: *const c_void,
    application_name: *const c_char,
    application_version: u32,
    engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct InstanceCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    application_info: *const ApplicationInfo,
    layer_count: u32,
    layers: *const *const c_char,
    extension_count: u32,
    extensions: *const *const c_char,
}

/// Opens the loader and reads it; the library stays loaded.
#[must_use]
pub fn probe() -> Loader {
    let Some(gipa) = open() else {
        return Loader::Missing;
    };
    // SAFETY: `gipa` is the loader's `vkGetInstanceProcAddr`; every function
    // is cast to its documented signature, called with live pointers, and
    // the instance is destroyed before returning.
    unsafe { read(gipa) }
}

/// # Safety
///
/// `gipa` is a Vulkan loader's `vkGetInstanceProcAddr`.
unsafe fn read(gipa: GetInstanceProcAddr) -> Loader {
    // SAFETY: the caller's promise; each name's signature is the spec's.
    unsafe {
        let global = |name: &CStr| gipa(std::ptr::null_mut(), name.as_ptr());
        let version = match global(c"vkEnumerateInstanceVersion") {
            Some(f) => {
                let f = std::mem::transmute::<Void, EnumerateInstanceVersion>(f);
                let mut raw = 0;
                (f(&raw mut raw) == SUCCESS)
                    .then(|| ApiVersion::from_raw(raw))
                    .flatten()
            }
            None => None,
        };
        let loader_version = version.unwrap_or(ApiVersion::V1_0);
        let available = match global(c"vkEnumerateInstanceExtensionProperties") {
            Some(f) => extensions(std::mem::transmute::<
                Void,
                EnumerateInstanceExtensionProperties,
            >(f)),
            None => Vec::new(),
        };
        let names: Vec<&CStr> = available
            .iter()
            .map(|e| CStr::from_ptr(e.name.as_ptr()))
            .collect();
        let instance = Instance::new(version, ApiVersion::V1_1, names.iter().copied());
        let Some(create) = global(c"vkCreateInstance") else {
            return Loader::NoInstance {
                version: loader_version,
                result: -1,
            };
        };
        let create = std::mem::transmute::<Void, CreateInstance>(create);
        let app = ApplicationInfo {
            s_type: APPLICATION_INFO,
            p_next: std::ptr::null(),
            application_name: c"numerobis probe".as_ptr(),
            application_version: 0,
            engine_name: std::ptr::null(),
            engine_version: 0,
            api_version: instance.api.raw(),
        };
        let ext_ptrs: Vec<*const c_char> =
            instance.extensions().iter().map(|e| e.as_ptr()).collect();
        let info = InstanceCreateInfo {
            s_type: INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: instance.flags,
            application_info: &raw const app,
            layer_count: 0,
            layers: std::ptr::null(),
            extension_count: u32::try_from(ext_ptrs.len()).unwrap_or(0),
            extensions: ext_ptrs.as_ptr(),
        };
        let mut handle = std::ptr::null_mut();
        let result = create(&raw const info, std::ptr::null(), &raw mut handle);
        if result != SUCCESS || handle.is_null() {
            return Loader::NoInstance {
                version: loader_version,
                result,
            };
        }
        let devices = list(gipa, handle, instance.api);
        if let Some(destroy) = gipa(handle, c"vkDestroyInstance".as_ptr()) {
            std::mem::transmute::<Void, DestroyInstance>(destroy)(handle, std::ptr::null());
        }
        Loader::Found {
            version: loader_version,
            devices,
        }
    }
}

/// # Safety
///
/// `f` is `vkEnumerateInstanceExtensionProperties`.
unsafe fn extensions(f: EnumerateInstanceExtensionProperties) -> Vec<ExtensionProperties> {
    // SAFETY: the caller's promise; `two_call` passes a buffer of `count`.
    two_call(|count, out| unsafe { f(std::ptr::null(), count, out) })
}

/// Does `device` offer the device extension `name`?
///
/// # Safety
///
/// `f` is `vkEnumerateDeviceExtensionProperties`, `device` a live physical
/// device of its instance.
unsafe fn device_offers(
    f: EnumerateDeviceExtensionProperties,
    device: *mut c_void,
    name: &CStr,
) -> bool {
    // SAFETY: the caller's promise; `two_call` passes a buffer of `count`.
    two_call(|count, out| unsafe { f(device, std::ptr::null(), count, out) })
        .iter()
        .any(|e| {
            // SAFETY: drivers NUL-terminate the 256-byte name.
            name == unsafe { CStr::from_ptr(e.name.as_ptr()) }
        })
}

/// The two-call idiom: `f(count, null)`, then `f(count, buffer)` with a
/// buffer of the reported length. `f` is an extension enumeration with
/// live arguments bound; it writes at most `count` entries.
fn two_call(
    mut f: impl FnMut(*mut u32, *mut ExtensionProperties) -> i32,
) -> Vec<ExtensionProperties> {
    let mut count = 0;
    if f(&raw mut count, std::ptr::null_mut()) != SUCCESS {
        return Vec::new();
    }
    let mut out: Vec<ExtensionProperties> = (0..count)
        .map(|_| ExtensionProperties {
            name: [0; 256],
            spec_version: 0,
        })
        .collect();
    let r = f(&raw mut count, out.as_mut_ptr());
    if r != SUCCESS && r != INCOMPLETE {
        return Vec::new();
    }
    out.truncate(count as usize);
    out
}

/// # Safety
///
/// `instance` is live and was created through `gipa` at version `api`.
unsafe fn list(
    gipa: GetInstanceProcAddr,
    instance: *mut c_void,
    api: ApiVersion,
) -> Vec<DeviceInfo> {
    // SAFETY: the caller's promise; the two-call idiom; property buffers
    // larger than the structs drivers write.
    unsafe {
        let Some(enumerate) = gipa(instance, c"vkEnumeratePhysicalDevices".as_ptr()) else {
            return Vec::new();
        };
        let enumerate = std::mem::transmute::<Void, EnumeratePhysicalDevices>(enumerate);
        let mut count = 0;
        if enumerate(instance, &raw mut count, std::ptr::null_mut()) != SUCCESS {
            return Vec::new();
        }
        let mut physical = vec![std::ptr::null_mut(); count as usize];
        let r = enumerate(instance, &raw mut count, physical.as_mut_ptr());
        if r != SUCCESS && r != INCOMPLETE {
            return Vec::new();
        }
        physical.truncate(count as usize);
        let Some(props) = gipa(instance, c"vkGetPhysicalDeviceProperties".as_ptr()) else {
            return Vec::new();
        };
        let props = std::mem::transmute::<Void, GetPhysicalDeviceProperties>(props);
        let props2 = (api >= ApiVersion::V1_1)
            .then(|| gipa(instance, c"vkGetPhysicalDeviceProperties2".as_ptr()))
            .flatten()
            .map(|f| std::mem::transmute::<Void, GetPhysicalDeviceProperties>(f));
        let device_extensions = gipa(instance, c"vkEnumerateDeviceExtensionProperties".as_ptr())
            .map(|f| std::mem::transmute::<Void, EnumerateDeviceExtensionProperties>(f));
        physical
            .into_iter()
            .filter_map(|device| {
                let mut header = [0u64; PROPERTIES_BYTES / 8];
                props(device, header.as_mut_ptr().cast());
                let basic = DeviceInfo::from_properties(header.as_ptr().cast())?;
                let Some(props2) = props2 else {
                    return Some(basic);
                };
                let device_api = basic.api.unwrap_or(ApiVersion::V1_0);
                if device_api < ApiVersion::V1_1 {
                    return Some(basic);
                }
                let mut query = PropertiesQuery::new();
                let head = query.link(PropertyChain {
                    core11: true,
                    driver: device_api >= ApiVersion::V1_2,
                    pci: device_extensions.is_some_and(|f| {
                        device_offers(f, device, crate::vulkan::device::PCI_BUS_INFO)
                    }),
                });
                props2(device, head);
                query.device().or(Some(basic))
            })
            .collect()
    }
}

#[cfg(windows)]
fn open() -> Option<GetInstanceProcAddr> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> Option<Void>;
    }
    // SAFETY: NUL-terminated names; the library stays loaded.
    unsafe {
        let module = LoadLibraryA(c"vulkan-1.dll".as_ptr());
        if module.is_null() {
            return None;
        }
        let f = GetProcAddress(module, c"vkGetInstanceProcAddr".as_ptr())?;
        Some(std::mem::transmute::<Void, GetInstanceProcAddr>(f))
    }
}

#[cfg(unix)]
fn open() -> Option<GetInstanceProcAddr> {
    let names: &[&CStr] = if cfg!(target_vendor = "apple") {
        &[
            c"libvulkan.1.dylib",
            c"libvulkan.dylib",
            c"libMoltenVK.dylib",
        ]
    } else {
        &[c"libvulkan.so.1", c"libvulkan.so"]
    };
    names.iter().find_map(|name| {
        // SAFETY: NUL-terminated names; the library stays loaded.
        unsafe {
            let module = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if module.is_null() {
                return None;
            }
            let f = libc::dlsym(module, c"vkGetInstanceProcAddr".as_ptr());
            (!f.is_null()).then(|| std::mem::transmute::<*mut c_void, GetInstanceProcAddr>(f))
        }
    })
}

#[cfg(not(any(windows, unix)))]
fn open() -> Option<GetInstanceProcAddr> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaders_read_as_one_line() {
        assert_eq!(Loader::Missing.to_string(), "no Vulkan loader");
        let none = Loader::NoInstance {
            version: ApiVersion::V1_3,
            result: -9,
        };
        assert_eq!(
            none.to_string(),
            "Vulkan 1.3 loader, vkCreateInstance failed (-9)"
        );
        assert_eq!(none.devices(), &[]);
    }

    /// Runs against whatever is installed: no loader is a valid answer.
    #[test]
    fn the_installed_loader_answers() {
        let loader = probe();
        if let Loader::Found { devices, .. } = &loader {
            assert!(devices.iter().all(|d| d.api.is_some()));
        }
        println!("{loader}");
        for d in loader.devices() {
            println!("  {}", d.describe(crate::platform::Os::HOST));
        }
    }
}
