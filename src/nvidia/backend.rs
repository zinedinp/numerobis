//! `Backend` over the raw RM path: the RM driver (`driver.rs`) under the
//! shared raw core (`runtime::raw`).

use std::sync::Arc;

use super::driver::NvDriver;
use super::gpu::cards;
use super::sys::TESTED_DRIVERS;
use crate::platform::Support;
use crate::runtime::Device;
use crate::runtime::backend::Backend;
use crate::runtime::error::Result;
use crate::runtime::os::Fd;
use crate::runtime::raw::policy::DriverPolicy;
use crate::runtime::raw::{RawBackend, delegate_backend, registry};

/// Run on an RTX 3080 (Ampere, `sm_86`) under Linux with the open kernel
/// modules: 620.70.06, and 620.85.02 with `NUMEROBIS_NV_ANY_DRIVER=1`.
pub const SUPPORT: Support = Support::LINUX_ONLY_TESTED;

/// Driver versions other than [`TESTED_DRIVERS`] are refused unless
/// `NUMEROBIS_NV_ANY_DRIVER=1`: the RM ABI changes between releases.
const POLICY: DriverPolicy = DriverPolicy {
    tested: TESTED_DRIVERS,
    any_env: "NUMEROBIS_NV_ANY_DRIVER",
};

/// One NVIDIA GPU on the raw path.
pub struct NvBackend(RawBackend<NvDriver>);

delegate_backend!(NvBackend);

fn driver_version() -> Option<String> {
    std::fs::read_to_string("/sys/module/nvidia/version")
        .ok()
        .map(|s| s.trim().to_string())
}

/// Tries to open every GPU the driver lists; errors are kept for diagnostics
/// (`examples/probe.rs`). Driver versions other than the tested ones are
/// refused unless `NUMEROBIS_NV_ANY_DRIVER=1` (the RM ABI changes between
/// releases).
#[must_use]
pub fn probe() -> Vec<Result<Device>> {
    let Some(version) = driver_version() else {
        return Vec::new();
    };
    if let Err(refused) = POLICY.check(&version) {
        return vec![Err(refused)];
    }
    let list = match Fd::open("/dev/nvidiactl").and_then(|ctl| cards(&ctl)) {
        Ok(l) => l,
        Err(e) => return vec![Err(e)],
    };
    list.into_iter()
        .map(|(minor, gpu_id, _)| {
            registry::open_once("nvidia", minor.to_string(), || {
                Ok(Arc::new(NvBackend::open(minor, gpu_id, &version)?) as Arc<dyn Backend>)
            })
        })
        .collect()
}

/// Every GPU that opens on the raw path.
pub fn open_all() -> Vec<Device> {
    probe().into_iter().filter_map(Result::ok).collect()
}

impl NvBackend {
    /// Opens GPU `gpu_id` behind `/dev/nvidia<minor>` (driver `version`),
    /// loads its Emulated kernels and checks it runs.
    ///
    /// # Errors
    ///
    /// [`Error::Os`](crate::Error::Os) when a device node or RM call fails,
    /// [`Error::Unsupported`](crate::Error::Unsupported) for an architecture
    /// the raw path has no kernels for,
    /// [`Error::BadBinary`](crate::Error::BadBinary) for kernels that do not
    /// load or a device that fails its self-test; errors while setting up
    /// the queues pass through.
    pub fn open(minor: u32, gpu_id: u32, version: &str) -> Result<NvBackend> {
        let (driver, q) = NvDriver::open(minor, gpu_id, version)?;
        Ok(NvBackend(RawBackend::new(driver, q)?))
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use crate::elem::Format;
    use crate::runtime::backend::{Arg, KernelKey, OpSig};
    use crate::tiers::Tier;

    /// While one thread waits for a long kernel, another submits without
    /// waiting for it to return (the lock is never held across a wait).
    #[test]
    #[allow(
        clippy::many_single_char_names,
        reason = "buffers x, y, z, fence f, kernel k, backend b"
    )]
    fn a_wait_does_not_hold_up_submissions() {
        let Some(dev) = super::open_all().into_iter().next() else {
            eprintln!("skipped: no NVIDIA GPU on the raw path");
            return;
        };
        let b = dev.inner.backend.clone();
        let sig = OpSig::Gemm {
            a: Format::F32,
            b: Format::F32,
            acc: Format::F32,
        };
        let k = b
            .load_kernel(&KernelKey {
                name: sig.name(false),
                sig,
                tier: Tier::Emulated,
            })
            .unwrap();
        let n = 2048u32;
        let bytes = (n * n * 4) as usize;
        let (x, y, z) = (
            b.alloc(bytes).unwrap(),
            b.alloc(bytes).unwrap(),
            b.alloc(bytes).unwrap(),
        );
        let args = [
            Arg::Buf(x),
            Arg::Buf(y),
            Arg::Buf(z),
            Arg::U32(n),
            Arg::U32(n),
            Arg::U32(n),
            Arg::U32(1),
            Arg::F32(1.0),
            Arg::F32(0.0),
        ];
        let f = b.dispatch(k, &args).unwrap();
        let kernel_wait = {
            let b = b.clone();
            std::thread::spawn(move || {
                let t0 = Instant::now();
                b.wait(f, Duration::from_secs(60)).unwrap();
                t0.elapsed()
            })
        };
        std::thread::sleep(Duration::from_millis(5));
        let t0 = Instant::now();
        let other = b.alloc(4096).unwrap();
        let up = b.upload(other, 0, &[1; 4096]).unwrap();
        let submitted = t0.elapsed();
        let waited = kernel_wait.join().unwrap();
        b.wait(up, Duration::from_secs(60)).unwrap();
        eprintln!("kernel waited {waited:?}, upload submitted in {submitted:?}");
        if waited > Duration::from_millis(50) {
            assert!(submitted < waited / 2, "{submitted:?} vs {waited:?}");
        }
        for id in [x, y, z, other] {
            b.free(id);
        }
    }
}
