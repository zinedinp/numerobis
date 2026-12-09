//! Lists devices, engines, tiers and access layers.
//!
//! `cargo run --example probe` (add `--features mock` to include the host mock).

use numerobis::Device;

fn main() {
    #[allow(unused_mut)]
    let mut devices = Device::all();
    #[cfg(all(feature = "nvidia", target_os = "linux", target_pointer_width = "64"))]
    for r in numerobis::nvidia::backend::probe() {
        if let Err(e) = r {
            println!("nvidia: {e}");
        }
    }
    #[cfg(all(feature = "amd", target_os = "linux", target_pointer_width = "64"))]
    for r in numerobis::amd::backend::probe() {
        if let Err(e) = r {
            println!("amd: {e}");
        }
    }
    #[cfg(all(feature = "intel", target_os = "linux", target_pointer_width = "64"))]
    for r in numerobis::intel::backend::probe() {
        if let Err(e) = r {
            println!("intel: {e}");
        }
    }
    #[cfg(all(feature = "tt", target_os = "linux", target_pointer_width = "64"))]
    for r in numerobis::tt::backend::probe() {
        if let Err(e) = r {
            println!("tt: {e}");
        }
    }
    #[cfg(all(
        any(feature = "nvidia", feature = "amd", feature = "intel", feature = "tt"),
        target_os = "linux",
        not(target_pointer_width = "64")
    ))]
    println!("nvidia, amd, intel, tt: the raw backends need a 64-bit target, not built");
    #[cfg(windows)]
    wddm();
    #[cfg(feature = "cuda")]
    cuda();
    #[cfg(feature = "mock")]
    devices.push(Device::mock());
    if devices.is_empty() {
        println!("no devices (enable a raw backend feature such as nvidia, or mock)");
    }
    for (i, d) in devices.iter().enumerate() {
        let f = d.features();
        println!("[{i}] {} ({:?}, driver {})", f.name, f.class, f.driver);
        for (e, a) in &f.engines {
            println!("    engine {e:?}: {a:?}");
        }
        let tiers: Vec<String> = f.tiers.iter().map(|t| t.name()).collect();
        println!("    tiers: {}", tiers.join(" < "));
    }
}

/// The CUDA driver and its devices (feature `cuda`), each with the views
/// it matches.
#[cfg(feature = "cuda")]
fn cuda() {
    let c = numerobis::cuda::probe();
    println!("cuda: {c}");
    for d in c.devices() {
        let at = d.pci.map_or_default(|p| format!(" at {p}"));
        let luid = d.luid.map_or_default(|l| format!(", LUID {l:#x}"));
        let tcc = if d.tcc { ", TCC" } else { "" };
        println!(
            "  [{}] {} (sm_{}){at}{luid}{tcc}",
            d.ordinal,
            d.name,
            d.compute.sm()
        );
        let engine = d
            .engine()
            .map_or_else(|| "none known".to_string(), |e| e.to_string());
        let tier = d
            .compute
            .tier()
            .map_or_default(|t| format!(", raw tier {t:?}"));
        println!(
            "    {} SMs, {} MiB, L2 {} KiB, matrix engine {engine}{tier}",
            d.multiprocessors,
            d.memory >> 20,
            d.l2_bytes >> 10
        );
    }
}

/// The adapters as WDDM's graphics kernel lists them, vendor-neutral.
#[cfg(windows)]
fn wddm() {
    match numerobis::wddm::adapters() {
        Ok(adapters) => adapters.iter().for_each(wddm_adapter),
        Err(e) => println!("wddm: {e}"),
    }
}

#[cfg(windows)]
fn wddm_adapter(a: &numerobis::wddm::Adapter) {
    let name = a.name.as_deref().unwrap_or("(no name)");
    println!("wddm {:#x}: {name} [{}]", a.luid, a.kind);
    let wddm = a.wddm.map_or_default(|(ma, mi)| format!("WDDM {ma}.{mi}"));
    let driver = match (a.vendor_driver(), a.driver) {
        (Some(own), Some(inf)) => format!(", driver {own} (INF {inf})"),
        (_, inf) => inf.map_or_default(|d| format!(", driver {d}")),
    };
    let hags = a
        .hags
        .map_or_default(|h| format!(", HAGS supported {} enabled {}", h.supported, h.enabled));
    println!("    {wddm}{driver}{hags}");
    if let Some(m) = a.memory_model {
        println!("    memory model: {m}");
    }
    a.physical.iter().for_each(|p| wddm_physical(a, p));
    wddm_memory(a);
    for n in &a.nodes {
        let ums = if n.flags.user_mode_submission() {
            ", user-mode submission"
        } else {
            ""
        };
        let name = if n.name.is_empty() { "-" } else { &n.name };
        println!(
            "    node {}.{}: {name} ({}{ums})",
            n.physical, n.ordinal, n.engine
        );
    }
    for u in &a.umd {
        println!("    {} UMD: {}", u.api, u.path.display());
    }
}

/// PCI ids and this process's budgets of one physical adapter.
#[cfg(windows)]
fn wddm_physical(a: &numerobis::wddm::Adapter, p: &numerobis::wddm::Physical) {
    use numerobis::pci::{Gpu, bytes};
    if let Some(i) = p.ids {
        let arch = format!("{:?}", Gpu::from_pci(i.vendor, i.device).architecture);
        let at = a
            .address
            .filter(|_| p.index == 0)
            .map_or_default(|p| format!(" at {p}"));
        println!(
            "    physical {}: pci {:04x}:{:04x} sub {:04x}:{:04x} rev {:02x}, {arch}{at}",
            p.index, i.vendor, i.device, i.subsystem_vendor, i.subsystem, i.revision
        );
    }
    for (what, b) in [("local", p.local), ("non-local", p.non_local)] {
        if let Some(b) = b {
            println!(
                "      budget {what}: {} (using {})",
                bytes(b.budget),
                bytes(b.usage)
            );
        }
    }
}

/// Segment sizes and what `pci::bar` scanned for the same GPU.
#[cfg(windows)]
fn wddm_memory(a: &numerobis::wddm::Adapter) {
    use numerobis::pci::bytes;
    if let Some(s) = a.segments {
        println!(
            "    segments: dedicated {} video, {} system; shared {}",
            bytes(s.dedicated_video),
            bytes(s.dedicated_system),
            bytes(s.shared_system)
        );
    }
    if let Some(g) = a.bar() {
        let aperture = g.aperture().map_or_default(|b| bytes(b.size));
        let name = g.name.as_deref().unwrap_or("");
        println!("    pci::bar: {name} BAR aperture {aperture}");
    }
}
