//! Against whatever driver is installed: no CUDA is a valid answer, but
//! every device it lists must be the same GPU in the other views.

use super::*;

#[test]
fn the_installed_driver_answers() {
    let c = probe();
    println!("{c}");
    for d in c.devices() {
        println!(
            "  [{}] {} sm_{} {} SMs, {} MiB, PCI {:?}, LUID {:?}, engine {:?}",
            d.ordinal,
            d.name,
            d.compute.sm(),
            d.multiprocessors,
            d.memory >> 20,
            d.pci,
            d.luid.map(|l| format!("{l:#x}")),
            d.engine()
        );
        assert_ne!(d.name, "");
        assert!(d.compute.major >= 3, "{d:?}");
        assert_eq!(d.warp, 32, "{d:?}");
        assert!(d.multiprocessors > 0 && d.memory > 0, "{d:?}");
    }
}

/// Every CUDA device is a GPU of the PCI scan, with NVIDIA's ids.
#[test]
fn cuda_devices_are_in_the_pci_scan() {
    for d in probe().devices() {
        let Some(at) = d.pci else { continue };
        let g = d
            .bar()
            .unwrap_or_else(|| panic!("{} at {at}: not in the PCI scan", d.name));
        assert_eq!(g.ids.vendor, crate::pci::Vendor::Nvidia);
    }
}

/// Under WDDM each device has a LUID that names a WDDM adapter at the
/// same PCI location with NVIDIA's ids.
#[cfg(windows)]
#[test]
fn cuda_luids_name_wddm_adapters() {
    let adapters = crate::wddm::adapters().expect("D3DKMT");
    for d in probe().devices().iter().filter(|d| !d.tcc) {
        let luid = d
            .luid
            .unwrap_or_else(|| panic!("{}: no LUID under WDDM", d.name));
        let a = adapters
            .iter()
            .find(|a| d.matches_wddm(a))
            .unwrap_or_else(|| panic!("{}: LUID {luid:#x} is no WDDM adapter", d.name));
        assert_eq!(a.ids().map(|i| i.vendor), Some(0x10DE), "{}", d.name);
        if let (Some(own), Some(wddm)) = (d.pci, a.address) {
            assert_eq!((own.bus, own.device), (wddm.bus, wddm.device), "{}", d.name);
        }
    }
}

/// Each CUDA device is one of Vulkan's devices.
#[cfg(feature = "vulkan")]
#[test]
fn cuda_devices_are_vulkan_devices() {
    let loader = crate::vulkan::loader::probe();
    if loader.devices().is_empty() {
        return;
    }
    for d in probe().devices() {
        let v = loader
            .devices()
            .iter()
            .find(|v| d.matches_vulkan(v))
            .unwrap_or_else(|| panic!("{}: no Vulkan device matches", d.name));
        assert_eq!(v.vendor_id, 0x10DE, "{}", d.name);
    }
}

/// The PTX, compiled by the driver, runs as the cubin does: what a device
/// without a cubin of its own gets.
#[cfg(target_pointer_width = "64")]
#[test]
fn ptx_kernels_compile_and_run() {
    use std::sync::Arc;

    use crate::elem::F32;
    use crate::runtime::Device;
    use crate::{Choice, ops};

    let Cuda::Found { version, devices } = probe() else {
        eprintln!("skipped: no CUDA");
        return;
    };
    let Some(device) = devices.first() else {
        eprintln!("skipped: no CUDA device");
        return;
    };
    let started = std::time::Instant::now();
    let backend = CudaBackend::open_ptx(device, version).unwrap();
    eprintln!("PTX compiled and self-tested in {:?}", started.elapsed());
    let dev = Device::from_backend(Arc::new(backend));
    assert!(
        dev.features().driver.contains("Ptx"),
        "{}",
        dev.features().driver
    );
    let mut s = dev.stream();
    let vals: Vec<f32> = (0..1000u16).map(|i| f32::from(i) - 500.0).collect();
    let x = s.upload::<F32>(&vals).unwrap();
    let mut y = s.alloc::<F32>(vals.len()).unwrap();
    ops::act(&mut s, Choice::Up, ops::Act::Relu, &x, &mut y)
        .unwrap()
        .wait()
        .unwrap();
    let got = s.download(&y).unwrap().wait().unwrap().to_vec();
    let want: Vec<f32> = vals.iter().map(|v| v.max(0.0)).collect();
    assert!(got == want, "relu through PTX differs");
}
