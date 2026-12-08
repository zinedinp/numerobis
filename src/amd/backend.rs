//! `Backend` over KFD: the KFD driver (`driver.rs`) under the shared raw
//! core (`runtime::raw`). Buffers the CPU and GPU share an address for,
//! one AQL compute queue for the shared Emulated kernels from
//! `kernels/bin/amd`, and copies by one of three [`CopyEngine`]s.
//!
//! The backend from before the core (`legacy.rs`) is still there until
//! this one has run on hardware: `NUMEROBIS_AMD_LEGACY=1` opens it instead.

use std::sync::Arc;

use super::Tier as AmdTier;
use super::driver::AmdDriver;
use super::kfd::{self, Node};
use crate::platform::{Status, Support};
use crate::runtime::Device;
use crate::runtime::backend::Backend;
use crate::runtime::error::Result;
use crate::runtime::raw::{RawBackend, delegate_backend, registry};

/// Run on an AMD Radeon 680M (gfx1035, RDNA 2 APU, SDMA 5.2, Linux 7.3,
/// KFD 1.23), with every [`CopyEngine`]; the other targets are built and
/// load-checked only.
pub const SUPPORT: Support = Support::new(Status::Tested, Status::Unavailable);

static RDNA2: &[u8] = include_bytes!("../../kernels/bin/amd/gfx10-3-generic-emulated.hsaco");
static GFX1100: &[u8] = include_bytes!("../../kernels/bin/amd/gfx1100-emulated.hsaco");
static GFX1200: &[u8] = include_bytes!("../../kernels/bin/amd/gfx1200-emulated.hsaco");
static GFX908: &[u8] = include_bytes!("../../kernels/bin/amd/gfx908-emulated.hsaco");
static GFX90A: &[u8] = include_bytes!("../../kernels/bin/amd/gfx90a-emulated.hsaco");
static GFX942: &[u8] = include_bytes!("../../kernels/bin/amd/gfx942-emulated.hsaco");
static GFX950: &[u8] = include_bytes!("../../kernels/bin/amd/gfx950-emulated.hsaco");
static GFX9: &[u8] = include_bytes!("../../kernels/bin/amd/gfx9-generic-emulated.hsaco");
static GFX9_4: &[u8] = include_bytes!("../../kernels/bin/amd/gfx9-4-generic-emulated.hsaco");
static RDNA1: &[u8] = include_bytes!("../../kernels/bin/amd/gfx10-1-generic-emulated.hsaco");
static GFX11: &[u8] = include_bytes!("../../kernels/bin/amd/gfx11-generic-emulated.hsaco");
static GFX12: &[u8] = include_bytes!("../../kernels/bin/amd/gfx12-generic-emulated.hsaco");

/// How uploads and downloads move data.
///
/// The OS-provided way to the copy engine is the driver's ring
/// ([`DriverSdma`](Self::DriverSdma)); other systems offer the same only
/// through their graphics APIs (D3D12 copy queues, Metal blit encoders,
/// Vulkan transfer queues), Linux alone has KFD's user-mode queues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyEngine {
    /// A user-mode SDMA queue of this process (KFD): no syscall per copy.
    Sdma,
    /// The `amdgpu` driver's own SDMA ring (`DRM_AMDGPU_CS` on the render
    /// node): the kernel schedules every submission. Buffers the kernel
    /// evicts while a copy runs are not waited for (KFD's eviction stops
    /// only KFD queues), so this is for when the user-mode queue can't be
    /// had.
    DriverSdma,
    /// The host copies through the shared mapping after the compute queue
    /// drained. Fine on an APU, slow for VRAM behind a small BAR.
    Cpu,
}

impl CopyEngine {
    /// `NUMEROBIS_AMD_COPY`: `sdma`, `drm` or `cpu`.
    #[must_use]
    pub fn from_env() -> Option<CopyEngine> {
        Self::parse(&std::env::var("NUMEROBIS_AMD_COPY").ok()?)
    }

    #[must_use]
    pub fn parse(s: &str) -> Option<CopyEngine> {
        Some(match s.trim() {
            "sdma" => CopyEngine::Sdma,
            "drm" => CopyEngine::DriverSdma,
            "cpu" => CopyEngine::Cpu,
            _ => return None,
        })
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            CopyEngine::Sdma => "SDMA user queue",
            CopyEngine::DriverSdma => "SDMA through the amdgpu driver",
            CopyEngine::Cpu => "CPU",
        }
    }
}

/// The code object and matrix tier for a `gfx_target_version`
/// (`major * 10000 + minor * 100 + stepping`, the last two in hex digits:
/// gfx90c is 90012); `None` where no binary is built for it. A target's
/// own binary first, else its family's generic one.
#[must_use]
pub fn select(gfx_target_version: u32) -> Option<(&'static [u8], Option<AmdTier>)> {
    Some(match gfx_target_version {
        // Vega: gfx900, 902, 904, 906, 909, 90c; no matrix engine.
        90000 | 90002 | 90004 | 90006 | 90009 | 90012 => (GFX9, None),
        90008 => (GFX908, Some(AmdTier::Gfx908)),
        90010 => (GFX90A, Some(AmdTier::Gfx90a)),
        90400 | 90401 => (GFX9_4, Some(AmdTier::Gfx942)),
        90402 => (GFX942, Some(AmdTier::Gfx942)),
        90500 => (GFX950, Some(AmdTier::Gfx950)),
        100_100..=100_103 => (RDNA1, None),
        100_300..=100_306 => (RDNA2, None),
        110_000 => (GFX1100, Some(AmdTier::Gfx11)),
        110_001..=110_003 | 110_500..=110_503 => (GFX11, Some(AmdTier::Gfx11)),
        120_000 => (GFX1200, Some(AmdTier::Gfx12)),
        120_001 => (GFX12, Some(AmdTier::Gfx12)),
        _ => return None,
    })
}

/// One AMD GPU on the raw KFD path.
pub struct AmdBackend(RawBackend<AmdDriver>);

delegate_backend!(AmdBackend);

fn legacy() -> bool {
    std::env::var_os("NUMEROBIS_AMD_LEGACY").is_some_and(|v| v != "0")
}

/// Opens every GPU node KFD lists, copying with `NUMEROBIS_AMD_COPY` if
/// set, else with the SDMA user queue where it runs and the CPU where not.
/// Errors are kept for diagnostics (`examples/probe.rs`).
#[must_use]
pub fn probe() -> Vec<Result<Device>> {
    open_nodes(CopyEngine::from_env())
}

/// As [`probe`], copying with `engine` and nothing else.
#[must_use]
pub fn probe_with(engine: CopyEngine) -> Vec<Result<Device>> {
    open_nodes(Some(engine))
}

fn open_nodes(engine: Option<CopyEngine>) -> Vec<Result<Device>> {
    if legacy() {
        return super::legacy::open_nodes(engine);
    }
    let Ok(nodes) = kfd::nodes() else {
        return Vec::new();
    };
    nodes
        .into_iter()
        .map(|node| {
            // One backend per GPU and copy engine per process: it owns its
            // queues and its upload of the code.
            let key = format!("{}/{engine:?}", node.gpu_id);
            registry::open_once("amd", key, || {
                Ok(Arc::new(AmdBackend::open_inner(node, engine)?) as Arc<dyn Backend>)
            })
        })
        .collect()
}

/// Every AMD GPU that opens on the raw path.
pub fn open_all() -> Vec<Device> {
    probe().into_iter().filter_map(Result::ok).collect()
}

impl AmdBackend {
    /// Opens the GPU of topology node `node`, copying with the SDMA user
    /// queue, or with the CPU when that doesn't open (the reason goes into
    /// the driver string).
    ///
    /// # Errors
    ///
    /// As [`open_with`](Self::open_with).
    pub fn open(node: Node) -> Result<AmdBackend> {
        Self::open_inner(node, None)
    }

    /// Opens the GPU of topology node `node`, copying with `engine`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`](crate::Error::Unsupported) for a GPU without
    /// a built code object or queues that don't run,
    /// [`Error::BadBinary`](crate::Error::BadBinary) for kernels that need
    /// scratch or a device that fails its self-test; errors of KFD and DRM
    /// pass through.
    pub fn open_with(node: Node, engine: CopyEngine) -> Result<AmdBackend> {
        Self::open_inner(node, Some(engine))
    }

    fn open_inner(node: Node, engine: Option<CopyEngine>) -> Result<AmdBackend> {
        let (driver, q) = AmdDriver::open(node, engine)?;
        Ok(AmdBackend(RawBackend::new(driver, q)?))
    }

    /// How this backend copies.
    #[must_use]
    pub fn copy_engine(&self) -> CopyEngine {
        self.0.driver().copy_engine()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amd::program::Program;

    #[test]
    fn every_built_target_parses_and_needs_no_scratch() {
        for v in [
            90000, 90012, 90008, 90010, 90400, 90402, 90500, 100_100, 100_300, 100_305, 110_000,
            110_003, 110_501, 120_000, 120_001,
        ] {
            let (image, _) = select(v).unwrap();
            let p = Program::parse(image).unwrap();
            assert!(
                p.kernels
                    .iter()
                    .all(|k| k.private_segment == 0 && !k.dynamic_stack),
                "{v}"
            );
            for s in crate::runtime::abi::SYMBOLS {
                assert!(p.kernel(s).is_some(), "{v}: {s}");
            }
        }
        // Each family's waves: 64 on GCN and CDNA, 32 on RDNA.
        let wave = |v| Program::parse(select(v).unwrap().0).unwrap().kernels[0].wavefront;
        assert_eq!(
            (wave(90012), wave(90402), wave(100_100), wave(110_501)),
            (64, 64, 32, 32)
        );
        // gfx8 and older, and what no family covers, are refused.
        assert!(select(80003).is_none());
        assert!(select(100_200).is_none());
    }

    #[test]
    fn copy_engines_parse_from_the_environment_value() {
        assert_eq!(CopyEngine::parse("sdma"), Some(CopyEngine::Sdma));
        assert_eq!(CopyEngine::parse("drm\n"), Some(CopyEngine::DriverSdma));
        assert_eq!(CopyEngine::parse("cpu"), Some(CopyEngine::Cpu));
        assert_eq!(CopyEngine::parse("blit"), None);
    }
}
