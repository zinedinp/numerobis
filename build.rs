//! Tells the crate which Intel kernel binaries exist.
//!
//! The Intel zebins (`kernels/bin/intel/<device>-emulated.bin`) are built
//! by `scripts/build-kernels.sh` only where `ocloc` is installed, so unlike
//! the NVIDIA and AMD binaries they may be missing. For each one that is
//! there this sets `numerobis_intel_kernels="<device>"`, and
//! `intel::backend` embeds exactly those (`include_bytes!` behind the cfg);
//! a device without its binary is refused when it opens.

use std::path::Path;

/// The `ocloc` device names `scripts/build-kernels.sh` builds
/// (`INTEL_DEVICES`); keep both lists in step.
const INTEL_DEVICES: &[&str] = &[
    "tgllp", "adl-s", "adl-p", "dg2", "mtl-u", "mtl-h", "arl-h", "bmg", "lnl-m", "ptl-h", "ptl-u",
];

fn main() {
    // A directory is scanned for changes as a whole; `kernels/bin` always
    // exists, `kernels/bin/intel` may not (a missing path would rerun this
    // on every build).
    println!("cargo::rerun-if-changed=kernels/bin");
    println!("cargo::rerun-if-changed=build.rs");
    let values: Vec<String> = INTEL_DEVICES.iter().map(|d| format!("\"{d}\"")).collect();
    println!(
        "cargo::rustc-check-cfg=cfg(numerobis_intel_kernels, values({}))",
        values.join(", ")
    );
    let root = std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default();
    let dir = Path::new(&root).join("kernels/bin/intel");
    for d in INTEL_DEVICES {
        if dir.join(format!("{d}-emulated.bin")).is_file() {
            println!("cargo::rustc-cfg=numerobis_intel_kernels=\"{d}\"");
        }
    }
}
