//! `Backend` over the raw Intel path on Linux: the OS-neutral driver
//! (`driver.rs`) over the `xe` transport (`xe`), under the shared raw core
//! (`runtime::raw`).
//!
//! Opening a render node: the xe queries, the graphics IP version (from
//! the kernel, or from the device id where the kernel does not report one),
//! the platform facts for it, the PAT indices they give, the transport,
//! the kernels from `kernels/bin/intel/<device>-emulated.bin`. Each step
//! refuses what no public document covers.

use std::sync::Arc;

use super::driver::{IntelDriver, Options};
use super::encode::PayloadOrder;
use super::platform::{Gen, Platform};
use super::transport::Ip;
use super::xe::device::XeDevice;
use super::xe::session::{Options as XeOptions, Pat, XeTransport};
use crate::pci::{Architecture, IntelArch, Vendor};
use crate::platform::Support;
use crate::runtime::Device;
use crate::runtime::backend::Backend;
use crate::runtime::error::{Error, Result};
use crate::runtime::os::drm::{self, RenderNode};
use crate::runtime::raw::{RawBackend, delegate_backend, registry};

// The zebins exist only where `ocloc` built them (`build.rs` sets the cfg
// per file); a device without its zebin is refused when it opens.
#[cfg(numerobis_intel_kernels = "tgllp")]
static TGLLP: Option<&[u8]> = Some(include_bytes!("../../kernels/bin/intel/tgllp-emulated.bin"));
#[cfg(not(numerobis_intel_kernels = "tgllp"))]
static TGLLP: Option<&[u8]> = None;

/// `NUMEROBIS_INTEL_PAYLOAD`: the register order of Xe-LP kernel payloads,
/// `per-thread-first` or `cross-thread-first` (see `driver::Options`).
const PAYLOAD_ENV: &str = "NUMEROBIS_INTEL_PAYLOAD";

/// Linux only (xe); never run on Intel hardware.
pub const SUPPORT: Support = Support::LINUX;

/// One Intel GPU on the raw path.
pub struct IntelBackend(RawBackend<IntelDriver<XeTransport>>);

delegate_backend!(IntelBackend);

/// Tries to open every Intel render node (xe ones; i915 ones say why
/// not); errors are kept for diagnostics (`examples/probe.rs`).
#[must_use]
pub fn probe() -> Vec<Result<Device>> {
    drm::render_nodes()
        .into_iter()
        .filter(|n| n.driver == "xe" || n.driver == "i915")
        .map(|node| {
            registry::open_once("intel", node.path.clone(), || {
                Ok(Arc::new(IntelBackend::open_node(&node)?) as Arc<dyn Backend>)
            })
        })
        .collect()
}

/// Every Intel GPU that opens on the raw path.
pub fn open_all() -> Vec<Device> {
    probe().into_iter().filter_map(Result::ok).collect()
}

/// The zebin for IP `ip` as `(ocloc device, bytes)`.
///
/// # Errors
///
/// [`Error::Unsupported`] for an IP without a zebin target here, or when
/// its zebin was not built.
fn kernels(ip: Ip) -> Result<(&'static str, &'static [u8])> {
    let (device, image) = match (ip.major, ip.minor) {
        // open: `tgllp` is built for Tiger Lake; that the other Xe-LP
        // iGPUs (Rocket, Alder, Raptor Lake) run it is assumed from their
        // shared IP version, not checked on hardware.
        (12, 0) => ("tgllp", TGLLP),
        _ => {
            return Err(Error::Unsupported(format!(
                "Intel graphics IP {ip}: no kernel binary target on the raw path"
            )));
        }
    };
    let image = image.ok_or_else(|| {
        Error::Unsupported("no Intel kernels built; run scripts/build-kernels.sh with ocloc".into())
    })?;
    Ok((device, image))
}

/// The IP version: what the kernel reports (`GMD_ID` parts), else derived
/// from the device id where the crate's PCI table and the platform
/// documents agree on one.
///
/// # Errors
///
/// [`Error::Unsupported`] for a device without either.
fn ip(reported: Ip, device_id: u16, discrete: bool) -> Result<Ip> {
    if reported.major != 0 {
        return Ok(reported);
    }
    let ip = |major, minor| Ip {
        major,
        minor,
        revision: 0,
    };
    match Architecture::from_pci(Vendor::Intel, device_id.into()) {
        // Xe-LP iGPUs are 12.0 (`Platform::for_ip`, from the TGL PRM);
        // DG1 is the one discrete Xe-LP part, 12.10 (`IntelArch::XeLp`).
        Architecture::Intel(IntelArch::XeLp) if !discrete => Ok(ip(12, 0)),
        Architecture::Intel(IntelArch::XeLp) => Ok(ip(12, 10)),
        // DG2 (Xe-HPG) has no GMD_ID either (`Platform::for_ip`: 12.55).
        Architecture::Intel(IntelArch::XeHpg) => Ok(ip(12, 55)),
        _ => Err(Error::Unsupported(format!(
            "Intel device {device_id:#06x}: xe reports no graphics IP version \
             and no documented mapping gives one"
        ))),
    }
}

/// [`PAYLOAD_ENV`] for `platform`: required on Xe-LP while the order is
/// open, unused elsewhere.
fn payload_order(platform: &Platform) -> Result<Options> {
    if platform.generation != Gen::Gen12 {
        return Ok(Options { order: None });
    }
    let order = match std::env::var(PAYLOAD_ENV).as_deref().map(str::trim) {
        Ok("per-thread-first") => PayloadOrder::PerThreadFirst,
        Ok("cross-thread-first") => PayloadOrder::CrossThreadFirst,
        _ => {
            return Err(Error::Unsupported(format!(
                "Intel {}: which register order ocloc's kernels expect their payload in \
                 is not documented; set {PAYLOAD_ENV}=per-thread-first or \
                 cross-thread-first to try one",
                platform.name
            )));
        }
    };
    Ok(Options { order: Some(order) })
}

impl IntelBackend {
    /// Opens the render node at `path` (`/dev/dri/renderD128`), loads its
    /// kernels and checks it runs.
    ///
    /// # Errors
    ///
    /// [`Error::NoDevice`] when there is no render node at `path`;
    /// otherwise as [`probe`] reports them:
    /// [`Error::Unsupported`] for a node of another driver than xe, an IP
    /// version, platform fact or kernel binary that is missing,
    /// [`Error::BadBinary`] for kernels that do not load or a device that
    /// fails its self-test; errors of the device pass through.
    pub fn open(path: &str) -> Result<IntelBackend> {
        let node = drm::render_nodes()
            .into_iter()
            .find(|n| n.path == path)
            .ok_or(Error::NoDevice)?;
        Self::open_node(&node)
    }

    fn open_node(node: &RenderNode) -> Result<IntelBackend> {
        let device = XeDevice::open(node)?;
        let layout = device.layout()?;
        let ip = ip(layout.ip, device.config.device_id, layout.vram > 0)?;
        let platform = Platform::for_ip(ip)?;
        let (Some(dev), Some(sys)) = (platform.pat_uncached, platform.pat_write_back) else {
            return Err(Error::Unsupported(format!(
                "Intel {} ({ip}): no public PRM gives the PAT table",
                platform.name
            )));
        };
        let options = payload_order(&platform)?;
        let (_, image) = kernels(ip)?;
        let pat = Pat {
            // Device memory is write-combined on the CPU: uncached on the
            // GPU keeps both views coherent. System memory is write-back,
            // where the kernel needs a coherent entry.
            device: dev,
            system: sys,
        };
        let transport = XeTransport::open(
            device,
            XeOptions {
                pat,
                exportable: false,
            },
        )?;
        let (driver, q) = IntelDriver::open(transport, platform, image, options)?;
        Ok(IntelBackend(RawBackend::new(driver, q)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn v(major: u16, minor: u16) -> Ip {
        Ip {
            major,
            minor,
            revision: 0,
        }
    }

    #[test]
    fn reported_ip_versions_win() {
        assert_eq!(ip(v(20, 1), 0x9a49, false).unwrap(), v(20, 1));
    }

    #[test]
    fn older_parts_take_their_ip_from_the_device_id() {
        // Tiger Lake GT2, an Alchemist part, the DG1 range.
        assert_eq!(ip(v(0, 0), 0x9a49, false).unwrap(), v(12, 0));
        assert_eq!(ip(v(0, 0), 0x56a0, true).unwrap(), v(12, 55));
        assert_eq!(ip(v(0, 0), 0x4905, true).unwrap(), v(12, 10));
        // Meteor Lake reports GMD_ID; without it nothing is derived.
        assert!(matches!(
            ip(v(0, 0), 0x7d55, false),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            ip(v(0, 0), 0x1234, false),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn missing_kernels_are_refused_by_name() {
        match kernels(v(12, 0)) {
            Ok((device, image)) => {
                assert_eq!(device, "tgllp");
                assert!(image.starts_with(b"\x7fELF"));
            }
            Err(Error::Unsupported(text)) => assert!(text.contains("ocloc"), "{text}"),
            Err(e) => panic!("{e:?}"),
        }
        assert!(matches!(kernels(v(12, 55)), Err(Error::Unsupported(_))));
    }

    /// Run on an Intel GPU with the xe driver:
    /// `NUMEROBIS_INTEL_PAYLOAD=<order> cargo test --features intel -- --ignored intel_opens`
    /// (needs `kernels/bin/intel/tgllp-emulated.bin`).
    #[test]
    #[ignore = "run on Intel hardware with the xe driver"]
    fn intel_opens() {
        let all = probe();
        assert!(!all.is_empty(), "no Intel render node");
        for r in all {
            let d = r.unwrap();
            eprintln!("{:?}", d.features());
        }
    }
}
