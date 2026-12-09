//! One CUDA device as the driver describes it, and how it lines up with
//! the other views of the same GPU: the PCI scan ([`pci::bar`]), WDDM
//! (by LUID) and Vulkan (by LUID, else by PCI location).

use core::ffi::c_char;
use std::fmt;

use super::api::{CuDevice, attribute, result};
use super::library::Driver;
use crate::matrix::Engine;
use crate::nvidia::Tier;
use crate::pci::{self, PciAddress};

/// A compute capability, `sm_XY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeCapability {
    pub major: u32,
    pub minor: u32,
}

impl ComputeCapability {
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// The `sm_` number: 75 for 7.5.
    #[must_use]
    pub const fn sm(self) -> u32 {
        self.major * 10 + self.minor
    }

    /// The raw tier whose cubins run here: `sm_80` code on 8.0, 8.6 and
    /// 8.7, the others only on their own capability (`sm_90a`, `sm_100a`
    /// and `sm_120a` are arch-specific). `None` before Ampere.
    #[must_use]
    pub const fn tier(self) -> Option<Tier> {
        Some(match (self.major, self.minor) {
            (8, 0 | 6 | 7) => Tier::Sm80,
            (8, 9) => Tier::Sm89,
            (9, 0) => Tier::Sm90,
            (10, 0) => Tier::Sm100,
            (12, 0) => Tier::Sm120,
            _ => return None,
        })
    }
}

impl fmt::Display for ComputeCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// One device, as `cuDeviceGet*` describe it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CudaDevice {
    /// The CUDA ordinal (after `CUDA_VISIBLE_DEVICES`).
    pub ordinal: i32,
    pub name: String,
    pub compute: ComputeCapability,
    /// Device memory in bytes.
    pub memory: u64,
    pub multiprocessors: u32,
    pub warp: u32,
    pub l2_bytes: u32,
    pub integrated: bool,
    /// Windows: under the TCC driver (compute only, no WDDM adapter).
    pub tcc: bool,
    pub pci: Option<PciAddress>,
    /// The WDDM adapter's LUID (`HighPart << 32 | LowPart`, as DXGI and
    /// [`wddm::Adapter::luid`](crate::wddm::Adapter)); Windows under WDDM
    /// only.
    pub luid: Option<u64>,
    /// `cuDeviceGetUuid`: the GPU's UUID (`nvidia-smi -L` shows it).
    pub uuid: Option<[u8; 16]>,
}

impl CudaDevice {
    /// The same GPU in the PCI scan, by location.
    #[must_use]
    pub fn bar(&self) -> Option<&'static pci::bar::Gpu> {
        let at = self.pci?;
        pci::bar::scan()
            .ok()?
            .iter()
            .find(|g| g.address == Some(at) && g.ids.vendor == pci::Vendor::Nvidia)
    }

    /// The matrix engine, from the PCI device id: the compute capability
    /// alone does not tell (7.5 is `TU10x` with Tensor Cores and `TU11x`
    /// without).
    #[must_use]
    pub fn engine(&self) -> Option<Engine> {
        Engine::from_gpu(self.bar()?.ids)
    }

    /// Whether this is the WDDM adapter `adapter`.
    #[cfg(windows)]
    #[must_use]
    pub fn matches_wddm(&self, adapter: &crate::wddm::Adapter) -> bool {
        self.luid == Some(adapter.luid)
    }

    /// Whether this is the Vulkan device `d`: the same LUID, else (no LUID
    /// on either side) the same PCI location.
    #[cfg(feature = "vulkan")]
    #[must_use]
    pub fn matches_vulkan(&self, d: &crate::vulkan::DeviceInfo) -> bool {
        match (self.luid, d.luid) {
            (Some(own), Some(bytes)) => own == luid(bytes),
            _ => self.pci.is_some() && self.pci == d.pci,
        }
    }
}

/// An 8-byte `LUID` (`LowPart` then `HighPart`, little-endian) as one
/// number, `HighPart` on top.
pub(crate) fn luid(bytes: [u8; 8]) -> u64 {
    u64::from_le_bytes(bytes)
}

/// Reads device `ordinal`; `None` where a call it can't do without fails.
pub(super) fn read(d: &Driver, ordinal: i32) -> Option<CudaDevice> {
    let mut dev: CuDevice = 0;
    // SAFETY: an out pointer to a local.
    ok(unsafe { (d.device_get)(&raw mut dev, ordinal) })?;
    let attr = |a| attribute_of(d, dev, a);
    let mut memory = 0usize;
    // SAFETY: as above.
    ok(unsafe { (d.device_total_mem)(&raw mut memory, dev) })?;
    Some(CudaDevice {
        ordinal,
        name: name(d, dev).unwrap_or_default(),
        compute: ComputeCapability::new(
            attr(attribute::COMPUTE_CAPABILITY_MAJOR)?,
            attr(attribute::COMPUTE_CAPABILITY_MINOR)?,
        ),
        memory: memory as u64,
        multiprocessors: attr(attribute::MULTIPROCESSOR_COUNT).unwrap_or(0),
        warp: attr(attribute::WARP_SIZE).unwrap_or(0),
        l2_bytes: attr(attribute::L2_CACHE_SIZE).unwrap_or(0),
        integrated: attr(attribute::INTEGRATED) == Some(1),
        tcc: attr(attribute::TCC_DRIVER) == Some(1),
        pci: pci_address(&attr),
        luid: device_luid(d, dev),
        uuid: uuid(d, dev),
    })
}

fn ok(r: i32) -> Option<()> {
    (r == result::SUCCESS).then_some(())
}

fn attribute_of(d: &Driver, dev: CuDevice, a: i32) -> Option<u32> {
    let mut v = 0;
    // SAFETY: an out pointer to a local.
    ok(unsafe { (d.device_get_attribute)(&raw mut v, a, dev) })?;
    u32::try_from(v).ok()
}

fn name(d: &Driver, dev: CuDevice) -> Option<String> {
    let mut buf = [0 as c_char; 256];
    // SAFETY: the buffer holds `len` bytes; the driver NUL-terminates.
    ok(unsafe { (d.device_get_name)(buf.as_mut_ptr(), 256, dev) })?;
    let bytes: Vec<u8> = buf
        .iter()
        .map(|&c| byte(c))
        .take_while(|&b| b != 0)
        .collect();
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// A C character's bits, whether `c_char` is signed (x86) or not (Arm).
fn byte(c: c_char) -> u8 {
    u8::from_ne_bytes(c.to_ne_bytes())
}

fn pci_address(attr: &impl Fn(i32) -> Option<u32>) -> Option<PciAddress> {
    Some(PciAddress {
        domain: attr(attribute::PCI_DOMAIN_ID)?,
        bus: u8::try_from(attr(attribute::PCI_BUS_ID)?).ok()?,
        device: u8::try_from(attr(attribute::PCI_DEVICE_ID)?).ok()?,
        function: 0,
    })
}

fn device_luid(d: &Driver, dev: CuDevice) -> Option<u64> {
    let f = d.device_get_luid?;
    let mut bytes = [0 as c_char; 8];
    let mut node_mask = 0;
    // SAFETY: 8 bytes and a `u32` out, as the call writes.
    ok(unsafe { f(bytes.as_mut_ptr(), &raw mut node_mask, dev) })?;
    Some(luid(bytes.map(byte)))
}

fn uuid(d: &Driver, dev: CuDevice) -> Option<[u8; 16]> {
    let f = d.device_get_uuid?;
    let mut u = [0u8; 16];
    // SAFETY: a 16-byte out.
    ok(unsafe { f(&raw mut u, dev) })?;
    Some(u)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_name_their_tier() {
        let cc = ComputeCapability::new;
        assert_eq!(cc(7, 5).sm(), 75);
        assert_eq!(cc(7, 5).to_string(), "7.5");
        assert_eq!(cc(7, 5).tier(), None);
        assert_eq!(cc(8, 6).tier(), Some(Tier::Sm80));
        assert_eq!(cc(8, 9).tier(), Some(Tier::Sm89));
        assert_eq!(cc(9, 0).tier(), Some(Tier::Sm90));
        assert_eq!(cc(12, 0).tier(), Some(Tier::Sm120));
        assert_eq!(cc(10, 3).tier(), None);
        assert!(cc(8, 9) > cc(8, 6));
    }

    #[test]
    fn luids_read_low_part_first() {
        assert_eq!(luid([0x83, 0x39, 0x88, 0, 1, 0, 0, 0]), 0x1_0088_3983);
    }
}
