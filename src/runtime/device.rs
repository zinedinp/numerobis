//! Devices and placement.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::engine::{DeviceClass, Engine, FeatureSet};
use crate::runtime::backend::{Backend, KernelId, KernelKey};
use crate::runtime::error::{Error, Result};
use crate::runtime::stream::Stream;

/// Where work should run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Highest matrix tier; GPUs and accelerator cards before NPUs.
    /// Devices without a matrix engine (whose vector units run the Emulated
    /// tier, such as RDNA 2) only when no device has one.
    Fastest,
    /// NPUs before GPUs: moves GEMM batches off CPU and iGPU. Devices
    /// without a matrix engine last, as for [`Fastest`](Self::Fastest).
    LowPower,
    /// The `n`-th device of [`Device::all`].
    Device(usize),
}

pub(crate) struct Inner {
    pub(crate) backend: Arc<dyn Backend>,
    kernels: Mutex<HashMap<KernelKey, KernelId>>,
}

/// One accelerator. Cheap to clone, `Send + Sync`.
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<Inner>,
}

impl core::fmt::Debug for Device {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let fs = self.features();
        write!(f, "Device({:?} {:?}, {})", fs.class, fs.name, fs.driver)
    }
}

impl Device {
    /// Wraps a backend (used by the built-in probes and by out-of-tree backends).
    pub fn from_backend(backend: Arc<dyn Backend>) -> Device {
        Device {
            inner: Arc::new(Inner {
                backend,
                kernels: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// A host-emulated device for tests (feature `mock`).
    #[cfg(feature = "mock")]
    #[must_use]
    pub fn mock() -> Device {
        Device::from_backend(Arc::new(crate::mock::MockBackend::new(DeviceClass::Gpu)))
    }

    /// Every device the compiled-in backends can open, each once.
    ///
    /// Every raw backend of the enabled features (`nvidia`, `amd`,
    /// `intel`, `tt`),
    /// then the `cuda` comfort backend for the GPUs no raw backend opened.
    /// A device two backends reach at the same
    /// [`pci_address`](Self::pci_address) is kept from the first. Devices
    /// that fail to open are skipped.
    #[must_use]
    pub fn all() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut v: Vec<Device> = Vec::new();
        #[cfg(all(feature = "nvidia", target_os = "linux", target_pointer_width = "64"))]
        v.extend(crate::nvidia::backend::open_all());
        #[cfg(all(feature = "amd", target_os = "linux", target_pointer_width = "64"))]
        v.extend(crate::amd::backend::open_all());
        #[cfg(all(feature = "intel", target_os = "linux", target_pointer_width = "64"))]
        v.extend(crate::intel::backend::open_all());
        #[cfg(all(feature = "tt", target_os = "linux", target_pointer_width = "64"))]
        v.extend(crate::tt::backend::open_all());
        #[cfg(all(feature = "cuda", target_pointer_width = "64"))]
        {
            let raw: Vec<_> = v.iter().filter_map(Device::pci_address).collect();
            v.extend(crate::cuda::backend::open_except(&raw));
        }
        first_per_address(v)
    }

    /// Where the device sits on PCI, if its backend knows it.
    #[must_use]
    pub fn pci_address(&self) -> Option<crate::pci::PciAddress> {
        self.inner.backend.pci_address()
    }

    /// The device `placement` picks among [`Device::all`].
    ///
    /// # Errors
    ///
    /// [`Error::NoDevice`](crate::Error::NoDevice) when no device of [`Device::all`] matches.
    pub fn open(placement: Placement) -> Result<Device> {
        placement.pick(&Device::all()).ok_or(Error::NoDevice)
    }

    #[must_use]
    pub fn features(&self) -> &FeatureSet {
        self.inner.backend.features()
    }

    #[must_use]
    pub fn stream(&self) -> Stream {
        Stream::new(self.clone())
    }

    pub(crate) fn backend(&self) -> &dyn Backend {
        &*self.inner.backend
    }

    pub(crate) fn kernel(&self, key: &KernelKey) -> Result<KernelId> {
        let mut cache = self
            .inner
            .kernels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&k) = cache.get(key) {
            return Ok(k);
        }
        let k = self.inner.backend.load_kernel(key)?;
        cache.insert(key.clone(), k);
        Ok(k)
    }
}

impl Placement {
    /// Picks from `devices` (only those with a matrix engine).
    #[must_use]
    pub fn pick(self, devices: &[Device]) -> Option<Device> {
        match self {
            Placement::Device(n) => devices.get(n).cloned(),
            Placement::Fastest | Placement::LowPower => {
                let rank = |d: &Device| {
                    let class = match (self, d.features().class) {
                        (Placement::LowPower, DeviceClass::Npu) => 2,
                        (Placement::LowPower, _) | (_, DeviceClass::Npu) => 1,
                        _ => 2,
                    };
                    let matrix = d.features().access(Engine::Matrix).is_some();
                    (matrix, class, d.features().tiers.len())
                };
                // max_by_key keeps the last max; reverse so the first device wins ties.
                devices.iter().rev().max_by_key(|d| rank(d)).cloned()
            }
        }
    }
}

/// `devices` without the later ones at an address an earlier one has.
pub(crate) fn first_per_address(devices: Vec<Device>) -> Vec<Device> {
    let mut seen = Vec::new();
    devices
        .into_iter()
        .filter(|d| match d.pci_address() {
            Some(a) if seen.contains(&a) => false,
            Some(a) => {
                seen.push(a);
                true
            }
            None => true,
        })
        .collect()
}
