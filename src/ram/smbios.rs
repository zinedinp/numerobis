//! The SMBIOS memory devices (structure type 17): one per DIMM slot or
//! soldered channel, with kind, speed and data width.
//!
//! The table comes from Windows `GetSystemFirmwareTable('RSMB')` (an
//! 8-byte `RawSMBIOSData` header before it) or Linux
//! `/sys/firmware/dmi/tables/DMI` (root only).

use super::MemoryKind;

/// One installed memory device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Device {
    pub size: u64,
    /// LPDDR5 above 6400 MT/s reads as [`MemoryKind::Lpddr5x`].
    pub kind: MemoryKind,
    /// MT/s: the configured speed, else the rated one.
    pub speed: Option<u32>,
    /// Data bits (without ECC).
    pub data_width: Option<u16>,
    /// A row of chips or a die on the package rather than a module.
    pub soldered: bool,
}

/// Type 17 field offsets.
mod at {
    pub const DATA_WIDTH: usize = 0x0A;
    pub const SIZE: usize = 0x0C;
    pub const FORM_FACTOR: usize = 0x0E;
    pub const MEMORY_TYPE: usize = 0x12;
    pub const SPEED: usize = 0x15;
    pub const EXTENDED_SIZE: usize = 0x1C;
    pub const CONFIGURED_SPEED: usize = 0x20;
    pub const EXTENDED_SPEED: usize = 0x54;
    pub const EXTENDED_CONFIGURED_SPEED: usize = 0x58;
}

const MEMORY_DEVICE: u8 = 17;
const END_OF_TABLE: u8 = 127;
/// Form factors: row of chips, die.
const SOLDERED: [u8; 2] = [0x0B, 0x10];

/// The SMBIOS memory type code as a [`MemoryKind`].
#[must_use]
pub const fn kind(code: u8) -> MemoryKind {
    match code {
        0x18 => MemoryKind::Ddr3,
        0x1A => MemoryKind::Ddr4,
        0x1D => MemoryKind::Lpddr3,
        0x1E => MemoryKind::Lpddr4,
        0x20 | 0x21 | 0x24 => MemoryKind::Hbm,
        0x22 => MemoryKind::Ddr5,
        0x23 => MemoryKind::Lpddr5,
        other => MemoryKind::Other(other),
    }
}

impl Device {
    /// From a type 17 structure's formatted area; `None` for an empty slot.
    #[must_use]
    pub fn from_structure(s: &[u8]) -> Option<Self> {
        let u16_at = |o: usize| s.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
        let u32_at = |o: usize| {
            s.get(o..o + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let size = match u16_at(at::SIZE)? {
            0 | 0xFFFF => return None,
            0x7FFF => u64::from(u32_at(at::EXTENDED_SIZE)? & 0x7FFF_FFFF) << 20,
            kib if kib & 0x8000 != 0 => u64::from(kib & 0x7FFF) << 10,
            mib => u64::from(mib) << 20,
        };
        // 0 is unknown, 0xFFFF points to the 32-bit field.
        let speed = |short: usize, long: usize| match u16_at(short)? {
            0 => None,
            0xFFFF => u32_at(long).filter(|&v| v != 0),
            v => Some(u32::from(v)),
        };
        let speed = speed(at::CONFIGURED_SPEED, at::EXTENDED_CONFIGURED_SPEED)
            .or_else(|| speed(at::SPEED, at::EXTENDED_SPEED));
        let kind = match kind(*s.get(at::MEMORY_TYPE)?) {
            MemoryKind::Lpddr5 if speed.is_some_and(|v| v > 6400) => MemoryKind::Lpddr5x,
            k => k,
        };
        Some(Self {
            size,
            kind,
            speed,
            data_width: u16_at(at::DATA_WIDTH).filter(|&w| w != 0 && w != 0xFFFF),
            soldered: s.get(at::FORM_FACTOR).is_some_and(|f| SOLDERED.contains(f)),
        })
    }
}

/// The installed memory devices of an SMBIOS structure table.
#[must_use]
pub fn parse(table: &[u8]) -> Vec<Device> {
    let mut out = Vec::new();
    let mut at = 0;
    while let (Some(&kind), Some(&len)) = (table.get(at), table.get(at + 1)) {
        let len = usize::from(len);
        let Some(formatted) = table.get(at..at + len).filter(|_| len >= 4) else {
            break;
        };
        if kind == END_OF_TABLE {
            break;
        }
        if kind == MEMORY_DEVICE
            && let Some(device) = Device::from_structure(formatted)
        {
            out.push(device);
        }
        // The strings follow, ended by two NULs.
        let Some(end) = table[at + len..].windows(2).position(|w| w == [0, 0]) else {
            break;
        };
        at += len + end + 2;
    }
    out
}

/// The machine's memory devices; `None` where the table can't be read.
#[must_use]
pub fn read_devices() -> Option<Vec<Device>> {
    #[cfg(windows)]
    return windows::table().map(|t| parse(&t));
    #[cfg(target_os = "linux")]
    return std::fs::read("/sys/firmware/dmi/tables/DMI")
        .ok()
        .map(|t| parse(&t));
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

#[cfg(windows)]
mod windows {
    /// `'RSMB'`.
    const RSMB: u32 = u32::from_be_bytes(*b"RSMB");
    /// `RawSMBIOSData`: calling method, major, minor, DMI revision, length.
    const HEADER: usize = 8;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemFirmwareTable(provider: u32, id: u32, buf: *mut u8, size: u32) -> u32;
    }

    /// The structure table, without the `RawSMBIOSData` header.
    pub(super) fn table() -> Option<Vec<u8>> {
        // SAFETY: a size query, no buffer.
        let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
        if (size as usize) <= HEADER {
            return None;
        }
        let mut buf = vec![0u8; size as usize];
        // SAFETY: `buf` holds `size` bytes.
        let got = unsafe { GetSystemFirmwareTable(RSMB, 0, buf.as_mut_ptr(), size) };
        if got != size {
            return None;
        }
        let len = u32::from_le_bytes(buf[4..8].try_into().ok()?) as usize;
        buf.get(HEADER..HEADER + len).map(<[u8]>::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A type 17 structure, 0x5C bytes (SMBIOS 3.3), with no strings.
    fn device(size: u16, form: u8, code: u8, speed: u16, configured: u16, width: u16) -> Vec<u8> {
        let mut s = vec![0u8; 0x5C];
        s[0] = MEMORY_DEVICE;
        s[1] = 0x5C;
        s[0x0A..0x0C].copy_from_slice(&width.to_le_bytes());
        s[0x0C..0x0E].copy_from_slice(&size.to_le_bytes());
        s[0x0E] = form;
        s[0x12] = code;
        s[0x15..0x17].copy_from_slice(&speed.to_le_bytes());
        s[0x20..0x22].copy_from_slice(&configured.to_le_bytes());
        s.extend([0, 0]);
        s
    }

    #[test]
    fn memory_devices_are_read_from_the_table() {
        let mut table = Vec::new();
        // A BIOS structure (type 0) with a string, to skip.
        table.extend([0, 4, 0, 0]);
        table.extend(b"Vendor\0\0");
        // LPDDR5 at 8448 MT/s: LPDDR5X. 4 GiB, a row of chips, 16 bits.
        table.extend(device(4096, 0x0B, 0x23, 8448, 8448, 16));
        // An empty slot.
        table.extend(device(0, 0x0D, 0x22, 0, 0, 64));
        // A DDR5 SO-DIMM rated 5600, running at 5200; 16 GiB.
        table.extend(device(16384, 0x0D, 0x22, 5600, 5200, 64));
        // LPDDR5 at 6400 stays LPDDR5; size in KiB.
        table.extend(device(0x8000 | 512, 0x10, 0x23, 6400, 0, 32));
        table.extend([END_OF_TABLE, 4, 0, 0, 0, 0]);
        // Nothing after the end is read.
        table.extend(device(4096, 0x0B, 0x23, 8448, 8448, 16));
        let devices = parse(&table);
        assert_eq!(devices.len(), 3);
        assert_eq!(
            devices[0],
            Device {
                size: 4 << 30,
                kind: MemoryKind::Lpddr5x,
                speed: Some(8448),
                data_width: Some(16),
                soldered: true,
            }
        );
        assert_eq!(
            (devices[1].kind, devices[1].speed, devices[1].soldered),
            (MemoryKind::Ddr5, Some(5200), false)
        );
        assert_eq!(
            (devices[2].size, devices[2].kind, devices[2].speed),
            (512 << 10, MemoryKind::Lpddr5, Some(6400))
        );
    }

    #[test]
    fn extended_sizes_and_speeds_are_followed() {
        let mut s = device(0x7FFF, 0x09, 0x22, 0xFFFF, 0, 64);
        s[0x1C..0x20].copy_from_slice(&(64u32 << 10).to_le_bytes());
        s[0x54..0x58].copy_from_slice(&70_000u32.to_le_bytes());
        let d = Device::from_structure(&s[..0x5C]).unwrap();
        assert_eq!((d.size, d.speed), (64 << 30, Some(70_000)));
        // An old, short structure without speed fields.
        let short = &device(8192, 0x09, 0x1A, 0, 0, 64)[..0x15];
        let d = Device::from_structure(short).unwrap();
        assert_eq!((d.kind, d.speed), (MemoryKind::Ddr4, None));
    }

    #[test]
    fn broken_tables_end_the_scan() {
        assert_eq!(parse(&[]), []);
        assert_eq!(parse(&[17, 2]), []);
        // No string terminator.
        assert_eq!(
            parse(&device(4096, 0x0B, 0x23, 8448, 8448, 16)[..0x5C]).len(),
            1
        );
    }

    #[test]
    fn this_machine_lists_its_memory() {
        if let Some(devices) = read_devices() {
            for d in &devices {
                assert!(d.size > 0);
            }
        }
    }
}
