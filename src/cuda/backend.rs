//! `Backend` over CUDA: the CUDA driver (`driver.rs`) under the shared raw
//! core (`runtime::raw`), one per device and process.

use std::sync::Arc;

use super::device::CudaDevice;
use super::driver::CudaDriver;
use super::probe::{Cuda, CudaVersion, probe as detect};
use crate::pci::PciAddress;
use crate::platform::Support;
use crate::runtime::Device;
use crate::runtime::backend::Backend;
use crate::runtime::error::Result;
use crate::runtime::raw::{RawBackend, delegate_backend, registry};

/// Run on an RTX 2070 SUPER (`sm_75`) under Windows and an RTX 3080
/// (`sm_86`) under Linux, CUDA 13.5 drivers, 64-bit builds.
pub const SUPPORT: Support = Support::TESTED;

/// One NVIDIA GPU through CUDA.
pub struct CudaBackend(RawBackend<CudaDriver>);

delegate_backend!(CudaBackend);

impl CudaBackend {
    /// Opens `device`, loads its Emulated kernels and checks it runs.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`](crate::Error::Unsupported) below compute
    /// capability 7.5, [`Error::BadBinary`](crate::Error::BadBinary) for
    /// kernels that do not load or a device that fails its self-test,
    /// [`Error::Cuda`](crate::Error::Cuda) for other failing calls.
    pub fn open(device: &CudaDevice, version: CudaVersion) -> Result<CudaBackend> {
        let (driver, q) = CudaDriver::open(device, version)?;
        Ok(CudaBackend(RawBackend::new(driver, q)?))
    }

    /// As [`open`](Self::open), from the PTX whatever the device: what a
    /// device without a cubin of its own gets.
    #[cfg(test)]
    pub(crate) fn open_ptx(device: &CudaDevice, version: CudaVersion) -> Result<CudaBackend> {
        let image = super::module::Image::Ptx;
        let (driver, q) = CudaDriver::open_with(device, version, image)?;
        Ok(CudaBackend(RawBackend::new(driver, q)?))
    }
}

/// Tries to open every device CUDA lists; errors are kept for
/// diagnostics (`examples/probe.rs`). Without a driver: nothing.
#[must_use]
pub fn probe() -> Vec<Result<Device>> {
    probe_except(&[])
}

/// As [`probe`], without the devices at the addresses in `skip`.
fn probe_except(skip: &[PciAddress]) -> Vec<Result<Device>> {
    let Cuda::Found { version, devices } = detect() else {
        return Vec::new();
    };
    devices
        .iter()
        .filter(|d| d.pci.is_none_or(|a| !skip.contains(&a)))
        .map(|d| {
            registry::open_once("cuda", d.ordinal.to_string(), || {
                Ok(Arc::new(CudaBackend::open(d, version)?) as Arc<dyn Backend>)
            })
        })
        .collect()
}

/// Every device that opens through CUDA.
#[must_use]
pub fn open_all() -> Vec<Device> {
    open_except(&[])
}

/// Every device that opens through CUDA, but those at the addresses in
/// `skip` (opened by the raw path already): [`Device::all`].
pub(crate) fn open_except(skip: &[PciAddress]) -> Vec<Device> {
    probe_except(skip)
        .into_iter()
        .filter_map(Result::ok)
        .collect()
}
