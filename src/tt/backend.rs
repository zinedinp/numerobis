//! `Backend` over tt-kmd: the tt-kmd driver (`driver.rs`) under the shared
//! raw core (`runtime::raw`).
//!
//! The backend from before the core (`legacy.rs`) is still there until
//! this one has run on a card: `NUMEROBIS_TT_LEGACY=1` opens it instead.

use std::sync::Arc;

use super::driver::TtDriver;
use crate::platform::Support;
use crate::runtime::Device;
use crate::runtime::backend::Backend;
use crate::runtime::error::Result;
use crate::runtime::raw::{RawBackend, delegate_backend, registry};

/// Linux only; the kernel code ran under qemu, never on a card.
pub const SUPPORT: Support = Support::LINUX;

/// One Tenstorrent card on the raw path.
pub struct TtBackend(RawBackend<TtDriver>);

delegate_backend!(TtBackend);

/// Tries every `/dev/tenstorrent/N`; errors are kept for diagnostics.
#[must_use]
pub fn probe() -> Vec<Result<Device>> {
    if std::env::var_os("NUMEROBIS_TT_LEGACY").is_some_and(|v| v != "0") {
        return super::legacy::probe();
    }
    let Ok(dir) = std::fs::read_dir("/dev/tenstorrent") else {
        return Vec::new();
    };
    let mut paths: Vec<String> = dir
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
        })
        .map(|p| p.display().to_string())
        .collect();
    paths.sort();
    paths
        .into_iter()
        .map(|p| {
            // One backend per card per process: the core is a shared resource.
            registry::open_once("tt", p.clone(), || {
                Ok(Arc::new(TtBackend::open(&p)?) as Arc<dyn Backend>)
            })
        })
        .collect()
}

/// Every card that opens on the raw path.
pub fn open_all() -> Vec<Device> {
    probe().into_iter().filter_map(Result::ok).collect()
}

impl TtBackend {
    /// Opens the card at `path`, starts the Emulated kernels on one Tensix
    /// core and checks it runs.
    ///
    /// # Errors
    ///
    /// [`Error::DeviceLost`](crate::Error::DeviceLost) when the ARC
    /// firmware is not alive or the core does not answer,
    /// [`Error::Unsupported`](crate::Error::Unsupported) for a card other
    /// than Blackhole, [`Error::InvalidArgument`](crate::Error::InvalidArgument)
    /// for a malformed `NUMEROBIS_TT_CORE`,
    /// [`Error::BadBinary`](crate::Error::BadBinary) for a kernel image that
    /// overlaps the mailbox or a card that fails its self-test;
    /// [`Error::Os`](crate::Error::Os) for failed driver calls.
    pub fn open(path: &str) -> Result<TtBackend> {
        let (driver, q) = TtDriver::open(path)?;
        Ok(TtBackend(RawBackend::new(driver, q)?))
    }
}
