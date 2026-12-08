//! The Windows scan: `cfgmgr32` and `advapi32`, declared by hand (no bindings crate).

use std::ffi::c_void;
use std::io;

use super::{
    Bar, Date, Driver, Gpu, Link, in_virtual_machine, is_root_bus, parse_acpi_instance,
    placement_by, root_complex,
};
use crate::pci::{self, DriverVersion, PciAddress};

const CR_SUCCESS: u32 = 0;
const CR_BUFFER_SMALL: u32 = 0x1A;
/// What the resource calls return to a 32-bit process under WOW64.
const CR_CALL_NOT_IMPLEMENTED: u32 = 0x34;
const CM_GETIDLIST_FILTER_ENUMERATOR: u32 = 0x1;
const CM_GETIDLIST_FILTER_PRESENT: u32 = 0x100;
const ALLOC_LOG_CONF: u32 = 0x2;
const RES_TYPE_ALL: u32 = 0;
const RES_TYPE_MEM: u32 = 1;
const RES_TYPE_MEM_LARGE: u32 = 7;
const DEVPROP_TYPE_UINT32: u32 = 7;
const DEVPROP_TYPE_STRING: u32 = 0x12;
const DEVPROP_TYPE_GUID: u32 = 0x0D;
const DEVPROP_TYPE_FILETIME: u32 = 0x10;
const RRF_RT_ANY: u32 = 0xFFFF;
/// `HKEY_LOCAL_MACHINE`: `(HKEY)(ULONG_PTR)(LONG)0x80000002`, sign-extended.
const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32.cast_signed() as isize;

#[repr(C)]
struct DevPropKey {
    fmtid: [u8; 16],
    pid: u32,
}

/// A GUID's bytes as Windows lays it out (the first three fields little-endian).
const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> [u8; 16] {
    let a = d1.to_le_bytes();
    let b = d2.to_le_bytes();
    let c = d3.to_le_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d4[0], d4[1], d4[2], d4[3], d4[4], d4[5],
        d4[6], d4[7],
    ]
}

/// `DEVPKEY_Device_*`.
const DEVICE: [u8; 16] = guid(
    0xa45c_254e,
    0xdf1c,
    0x4efd,
    [0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0],
);
/// `DEVPKEY_Device_Driver*` (the driver package).
const DRIVER_PACKAGE: [u8; 16] = guid(
    0xa8b8_65dd,
    0x2e3d,
    0x4094,
    [0xad, 0x97, 0xe5, 0x93, 0xa7, 0x0c, 0x75, 0xd6],
);
const DRIVER_DATE: DevPropKey = DevPropKey {
    fmtid: DRIVER_PACKAGE,
    pid: 2,
};
const DRIVER_VERSION: DevPropKey = DevPropKey {
    fmtid: DRIVER_PACKAGE,
    pid: 3,
};
/// `DEVPKEY_PciDevice_*`.
const PCI: [u8; 16] = guid(
    0x3ab2_2e31,
    0x8264,
    0x4b4e,
    [0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62],
);
const DEVICE_DESC: DevPropKey = DevPropKey {
    fmtid: DEVICE,
    pid: 2,
};
const DEVICE_DRIVER: DevPropKey = DevPropKey {
    fmtid: DEVICE,
    pid: 11,
};
const DEVICE_CLASS_GUID: DevPropKey = DevPropKey {
    fmtid: DEVICE,
    pid: 10,
};
/// `GUID_DEVCLASS_DISPLAY`.
const DISPLAY_CLASS: [u8; 16] = guid(
    0x4d36_e968,
    0xe325,
    0x11ce,
    [0xbf, 0xc1, 0x08, 0x00, 0x2b, 0xe1, 0x03, 0x18],
);
const DEVICE_BUS_NUMBER: DevPropKey = DevPropKey {
    fmtid: DEVICE,
    pid: 23,
};
const DEVICE_ADDRESS: DevPropKey = DevPropKey {
    fmtid: DEVICE,
    pid: 30,
};
/// `DEVPKEY_PciDevice_DeviceType`: the PCIe device/port type.
const PCI_DEVICE_TYPE: DevPropKey = DevPropKey { fmtid: PCI, pid: 1 };
/// `DevProp_PciDevice_DeviceType_PciExpressRootComplexIntegratedEndpoint`.
const RC_INTEGRATED_ENDPOINT: u32 = 4;
const PCI_BASE_CLASS: DevPropKey = DevPropKey { fmtid: PCI, pid: 3 };
const PCI_CURRENT_LINK_SPEED: DevPropKey = DevPropKey { fmtid: PCI, pid: 9 };
const PCI_CURRENT_LINK_WIDTH: DevPropKey = DevPropKey {
    fmtid: PCI,
    pid: 10,
};
const PCI_MAX_LINK_SPEED: DevPropKey = DevPropKey {
    fmtid: PCI,
    pid: 11,
};
const PCI_MAX_LINK_WIDTH: DevPropKey = DevPropKey {
    fmtid: PCI,
    pid: 12,
};

#[link(name = "cfgmgr32")]
unsafe extern "system" {
    fn CM_Get_Device_ID_List_SizeW(len: *mut u32, filter: *const u16, flags: u32) -> u32;
    fn CM_Get_Device_ID_ListW(filter: *const u16, buf: *mut u16, len: u32, flags: u32) -> u32;
    fn CM_Locate_DevNodeW(inst: *mut u32, id: *const u16, flags: u32) -> u32;
    fn CM_Get_Parent(parent: *mut u32, inst: u32, flags: u32) -> u32;
    fn CM_Get_Device_ID_Size(len: *mut u32, inst: u32, flags: u32) -> u32;
    fn CM_Get_Device_IDW(inst: u32, buf: *mut u16, len: u32, flags: u32) -> u32;
    fn CM_Get_DevNode_PropertyW(
        inst: u32,
        key: *const DevPropKey,
        kind: *mut u32,
        buf: *mut u8,
        size: *mut u32,
        flags: u32,
    ) -> u32;
    fn CM_Get_First_Log_Conf(conf: *mut usize, inst: u32, flags: u32) -> u32;
    fn CM_Get_Next_Res_Des(
        next: *mut usize,
        current: usize,
        for_resource: u32,
        resource: *mut u32,
        flags: u32,
    ) -> u32;
    fn CM_Get_Res_Des_Data_Size(size: *mut u32, des: usize, flags: u32) -> u32;
    fn CM_Get_Res_Des_Data(des: usize, buf: *mut c_void, len: u32, flags: u32) -> u32;
    fn CM_Free_Res_Des_Handle(des: usize) -> u32;
    fn CM_Free_Log_Conf_Handle(conf: usize) -> u32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegGetValueW(
        key: isize,
        subkey: *const u16,
        value: *const u16,
        flags: u32,
        kind: *mut u32,
        data: *mut c_void,
        len: *mut u32,
    ) -> i32;
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn narrow(w: &[u16]) -> String {
    let end = w.iter().position(|&c| c == 0).unwrap_or(w.len());
    String::from_utf16_lossy(&w[..end])
}

fn property(inst: u32, key: &DevPropKey) -> Option<(u32, Vec<u8>)> {
    let (mut kind, mut size) = (0, 0);
    // SAFETY: a size query: no buffer, out pointers alive.
    let cr = unsafe {
        CM_Get_DevNode_PropertyW(
            inst,
            key,
            &raw mut kind,
            std::ptr::null_mut(),
            &raw mut size,
            0,
        )
    };
    if cr != CR_BUFFER_SMALL || size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    // SAFETY: `buf` holds `size` bytes.
    let cr = unsafe {
        CM_Get_DevNode_PropertyW(inst, key, &raw mut kind, buf.as_mut_ptr(), &raw mut size, 0)
    };
    (cr == CR_SUCCESS).then(|| {
        buf.truncate(size as usize);
        (kind, buf)
    })
}

fn u32_property(inst: u32, key: &DevPropKey) -> Option<u32> {
    match property(inst, key)? {
        (DEVPROP_TYPE_UINT32, b) if b.len() == 4 => Some(u32::from_le_bytes(b.try_into().ok()?)),
        // DEVPKEY_PciDevice_BaseClass is documented as a byte.
        (_, b) if b.len() == 1 => Some(u32::from(b[0])),
        _ => None,
    }
}

fn string_property(inst: u32, key: &DevPropKey) -> Option<String> {
    let (kind, b) = property(inst, key)?;
    if kind != DEVPROP_TYPE_STRING {
        return None;
    }
    let w: Vec<u16> = b
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    Some(narrow(&w))
}

/// The installed driver's version (and the vendor's own count of it) and date.
fn driver(inst: u32, vendor: pci::Vendor) -> Driver {
    let date = match property(inst, &DRIVER_DATE) {
        Some((DEVPROP_TYPE_FILETIME, b)) => b
            .try_into()
            .ok()
            .and_then(|b| Date::from_filetime(u64::from_le_bytes(b))),
        _ => None,
    };
    let version = string_property(inst, &DRIVER_VERSION).and_then(|v| DriverVersion::parse(&v));
    Driver {
        module: None,
        version,
        vendor_version: version.and_then(|v| pci::vendor_driver_version(vendor, v)),
        date,
    }
}

fn device_id(inst: u32) -> Option<String> {
    let mut len = 0;
    // SAFETY: out pointer alive.
    if unsafe { CM_Get_Device_ID_Size(&raw mut len, inst, 0) } != CR_SUCCESS {
        return None;
    }
    let mut buf = vec![0u16; len as usize + 1];
    // SAFETY: `buf` holds `len + 1` characters.
    let cr = unsafe { CM_Get_Device_IDW(inst, buf.as_mut_ptr(), len + 1, 0) };
    (cr == CR_SUCCESS).then(|| narrow(&buf))
}

/// `VEN_xxxx` and `DEV_xxxx` of a `PCI\VEN_8086&DEV_E20B&...` instance id.
pub(super) fn ids(instance: &str) -> Option<(u32, u32)> {
    let field = |tag: &str| {
        let at = instance.find(tag)? + tag.len();
        u32::from_str_radix(instance.get(at..at + 4)?, 16).ok()
    };
    Some((field("VEN_")?, field("DEV_")?))
}

fn link(inst: u32, speed: &DevPropKey, width: &DevPropKey) -> Option<Link> {
    Link::from_codes(u32_property(inst, speed)?, u32_property(inst, width)?)
}

/// The topmost PCI bridge of the GPU's own vendor above it (its on-board
/// switch's upstream port).
fn slot_device(inst: u32, vendor: u32) -> u32 {
    let mut top = inst;
    let mut at = inst;
    loop {
        let mut parent = 0;
        // SAFETY: out pointer alive.
        if unsafe { CM_Get_Parent(&raw mut parent, at, 0) } != CR_SUCCESS {
            return top;
        }
        let same_vendor = device_id(parent)
            .and_then(|id| ids(&id))
            .is_some_and(|(v, _)| v == vendor);
        let bridge = u32_property(parent, &PCI_BASE_CLASS) == Some(0x06);
        if !(same_vendor && bridge) {
            return top;
        }
        top = parent;
        at = parent;
    }
}

/// A root-complex integrated endpoint: the PCIe capability says so, or
/// the device's parent is the PCI root bus itself, with no root port
/// between ([`is_root_bus`]).
fn on_root_complex(inst: u32) -> bool {
    if u32_property(inst, &PCI_DEVICE_TYPE) == Some(RC_INTEGRATED_ENDPOINT) {
        return true;
    }
    let mut parent = 0;
    // SAFETY: out pointer alive.
    let found = unsafe { CM_Get_Parent(&raw mut parent, inst, 0) } == CR_SUCCESS;
    found && device_id(parent).is_some_and(|id| is_root_bus(&id))
}

/// The memory ranges the OS assigned (`ALLOC_LOG_CONF`), and whether
/// the OS hides them from this process (WOW64).
fn memory_ranges(inst: u32) -> (Vec<Bar>, bool) {
    let mut bars = Vec::new();
    let mut conf = 0usize;
    // SAFETY: out pointer alive.
    match unsafe { CM_Get_First_Log_Conf(&raw mut conf, inst, ALLOC_LOG_CONF) } {
        CR_SUCCESS => {}
        CR_CALL_NOT_IMPLEMENTED => return (bars, true),
        _ => return (bars, false),
    }
    let mut current = conf;
    loop {
        let (mut next, mut kind) = (0usize, 0u32);
        // SAFETY: `current` is the log conf or a descriptor from the last call.
        let cr =
            unsafe { CM_Get_Next_Res_Des(&raw mut next, current, RES_TYPE_ALL, &raw mut kind, 0) };
        if current != conf {
            // SAFETY: a descriptor handle we own.
            unsafe { CM_Free_Res_Des_Handle(current) };
        }
        if cr != CR_SUCCESS {
            break;
        }
        current = next;
        if (kind == RES_TYPE_MEM || kind == RES_TYPE_MEM_LARGE)
            && let Some(bar) = memory_range(current)
        {
            bars.push(bar);
        }
    }
    // SAFETY: the log conf handle we own.
    unsafe { CM_Free_Log_Conf_Handle(conf) };
    (bars, false)
}

/// `MEM_DES` / `MEM_LARGE_DES`: count, type, `u64` base at 8, `u64`
/// inclusive end at 16.
fn memory_range(des: usize) -> Option<Bar> {
    let mut size = 0;
    // SAFETY: out pointer alive, `des` a live descriptor.
    if unsafe { CM_Get_Res_Des_Data_Size(&raw mut size, des, 0) } != CR_SUCCESS || size < 24 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    // SAFETY: `buf` holds `size` bytes.
    if unsafe { CM_Get_Res_Des_Data(des, buf.as_mut_ptr().cast(), size, 0) } != CR_SUCCESS {
        return None;
    }
    let at = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().expect("8 bytes"));
    let (base, end) = (at(8), at(16));
    (end > base).then(|| Bar {
        index: None,
        base,
        size: end - base + 1,
        prefetchable: None,
        is_64bit: (end >= 1 << 32).then_some(true),
        resizable: Vec::new(),
    })
}

/// `HardwareInformation.qwMemorySize` (or the 32-bit `MemorySize`) of
/// the display driver's key.
fn vram(inst: u32) -> Option<u64> {
    let driver = string_property(inst, &DEVICE_DRIVER)?;
    let key = wide(&format!(r"SYSTEM\CurrentControlSet\Control\Class\{driver}"));
    for name in [
        "HardwareInformation.qwMemorySize",
        "HardwareInformation.MemorySize",
    ] {
        let value = wide(name);
        let (mut kind, mut data, mut len) = (0u32, 0u64, 8u32);
        // SAFETY: `data` holds `len` bytes; strings are NUL-terminated.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                key.as_ptr(),
                value.as_ptr(),
                RRF_RT_ANY,
                &raw mut kind,
                (&raw mut data).cast(),
                &raw mut len,
            )
        };
        // Drivers write a REG_QWORD, older ones a 4-byte DWORD or binary.
        match (status, len) {
            (0, 8) => return Some(data),
            (0, 4) => return Some(data & 0xFFFF_FFFF),
            _ => {}
        }
    }
    None
}

/// The present devices of `enumerator` (`PCI`, `ACPI`): instance id
/// and device node.
fn devices(enumerator: &str) -> io::Result<Vec<(String, u32)>> {
    let filter = wide(enumerator);
    let flags = CM_GETIDLIST_FILTER_ENUMERATOR | CM_GETIDLIST_FILTER_PRESENT;
    let mut len = 0;
    // SAFETY: out pointer alive, filter NUL-terminated.
    let cr = unsafe { CM_Get_Device_ID_List_SizeW(&raw mut len, filter.as_ptr(), flags) };
    if cr != CR_SUCCESS {
        return Err(io::Error::other(format!(
            "CM_Get_Device_ID_List_SizeW: {cr:#x}"
        )));
    }
    let mut list = vec![0u16; len as usize];
    // SAFETY: `list` holds `len` characters.
    let cr = unsafe { CM_Get_Device_ID_ListW(filter.as_ptr(), list.as_mut_ptr(), len, flags) };
    if cr != CR_SUCCESS {
        return Err(io::Error::other(format!("CM_Get_Device_ID_ListW: {cr:#x}")));
    }
    let mut out = Vec::new();
    for id in list.split(|&c| c == 0).filter(|s| !s.is_empty()) {
        let id: Vec<u16> = id.iter().copied().chain([0]).collect();
        let mut inst = 0;
        // SAFETY: NUL-terminated id, out pointer alive.
        if unsafe { CM_Locate_DevNodeW(&raw mut inst, id.as_ptr(), 0) } == CR_SUCCESS {
            out.push((narrow(&id), inst));
        }
    }
    Ok(out)
}

/// The display adapters among the `ACPI` devices: the `SoC`'s own GPU
/// (Qualcomm's Adreno on Windows on Arm).
fn platform_gpus() -> Vec<Gpu> {
    let Ok(list) = devices("ACPI") else {
        return Vec::new();
    };
    list.into_iter()
        .filter(|&(_, inst)| {
            property(inst, &DEVICE_CLASS_GUID)
                .is_some_and(|(kind, b)| kind == DEVPROP_TYPE_GUID && b == DISPLAY_CLASS)
        })
        .filter_map(|(id, inst)| {
            let (vendor, device) = parse_acpi_instance(&id)?;
            Some(Gpu::soc(
                pci::Gpu::from_pci(vendor, device),
                string_property(inst, &DEVICE_DESC),
                vram(inst),
            ))
        })
        .collect()
}

pub(super) fn scan() -> io::Result<Vec<Gpu>> {
    let mut out = Vec::new();
    let virtual_machine = in_virtual_machine();
    for (id, inst) in devices("PCI")? {
        if u32_property(inst, &PCI_BASE_CLASS) != Some(0x03) {
            continue;
        }
        let Some((vendor, device)) = ids(&id) else {
            continue;
        };
        let address = match (
            u32_property(inst, &DEVICE_BUS_NUMBER),
            u32_property(inst, &DEVICE_ADDRESS),
        ) {
            (Some(bus), Some(addr)) => Some(PciAddress {
                domain: 0,
                bus: u8::try_from(bus).unwrap_or(u8::MAX),
                device: u8::try_from(addr >> 16).unwrap_or(u8::MAX),
                function: u8::try_from(addr & 0xFFFF).unwrap_or(u8::MAX),
            }),
            _ => None,
        };
        let slot = slot_device(inst, vendor);
        let (bars, ranges_hidden) = memory_ranges(inst);
        let ids = pci::Gpu::from_pci(vendor, device);
        let aperture = bars.iter().map(|b| b.size).max();
        out.push(Gpu {
            ids,
            address,
            placement: placement_by(
                ids,
                root_complex(on_root_complex(inst), virtual_machine),
                aperture,
                None,
            ),
            name: string_property(inst, &DEVICE_DESC),
            bars,
            link: link(slot, &PCI_CURRENT_LINK_SPEED, &PCI_CURRENT_LINK_WIDTH),
            max_link: link(slot, &PCI_MAX_LINK_SPEED, &PCI_MAX_LINK_WIDTH),
            behind_switch: slot != inst,
            own_link: link(inst, &PCI_CURRENT_LINK_SPEED, &PCI_CURRENT_LINK_WIDTH),
            vram: vram(inst),
            vis_vram: None,
            gtt: None,
            system_ram: None,
            driver: driver(inst, ids.vendor),
            ranges_hidden,
        });
    }
    out.sort_by_key(|g| g.address);
    out.extend(platform_gpus());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_instance_ids_carry_vendor_and_device() {
        assert_eq!(
            ids(r"PCI\VEN_8086&DEV_E20B&SUBSYS_4287172F&REV_00\6&22113E25&0&00080008"),
            Some((0x8086, 0xE20B))
        );
        assert_eq!(ids(r"ROOT\DISPLAY\0000"), None);
    }
}
