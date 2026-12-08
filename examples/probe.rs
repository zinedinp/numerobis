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
    #[cfg(all(feature = "tt", target_os = "linux", target_pointer_width = "64"))]
    for r in numerobis::tt::backend::probe() {
        if let Err(e) = r {
            println!("tt: {e}");
        }
    }
    #[cfg(all(
        any(feature = "nvidia", feature = "amd", feature = "tt"),
        target_os = "linux",
        not(target_pointer_width = "64")
    ))]
    println!("nvidia, amd, tt: the raw backends need a 64-bit target, not built");
    #[cfg(windows)]
    wddm();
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

/// The adapters as WDDM's graphics kernel lists them, vendor-neutral.
#[cfg(windows)]
fn wddm() {
    use numerobis::pci::bytes;
    let adapters = match numerobis::wddm::adapters() {
        Ok(a) => a,
        Err(e) => {
            println!("wddm: {e}");
            return;
        }
    };
    for a in adapters {
        println!(
            "wddm {:#x}: {} [{}]",
            a.luid,
            a.name.as_deref().unwrap_or("(no name)"),
            a.kind
        );
        if let Some(i) = a.ids {
            let arch = a
                .gpu()
                .map_or_default(|g| format!(", {:?}", g.architecture));
            println!(
                "    pci {:04x}:{:04x} sub {:04x}:{:04x} rev {:02x}{arch}{}",
                i.vendor,
                i.device,
                i.subsystem_vendor,
                i.subsystem,
                i.revision,
                a.address.map_or_default(|p| format!(" at {p}"))
            );
        }
        let wddm = a.wddm.map_or_default(|(ma, mi)| format!("WDDM {ma}.{mi}"));
        let driver = a.driver.map_or_default(|d| format!(", driver {d}"));
        let hags = a
            .hags
            .map_or_default(|h| format!(", HAGS supported {} enabled {}", h.supported, h.enabled));
        println!("    {wddm}{driver}{hags}");
        if let Some(s) = a.segments {
            println!(
                "    segments: dedicated {} video, {} system; shared {}",
                bytes(s.dedicated_video),
                bytes(s.dedicated_system),
                bytes(s.shared_system)
            );
        }
        for (what, b) in [("local", a.local), ("non-local", a.non_local)] {
            if let Some(b) = b {
                println!(
                    "    budget {what}: {} (using {})",
                    bytes(b.budget),
                    bytes(b.usage)
                );
            }
        }
        for n in &a.nodes {
            println!("    node {}: {} ({})", n.ordinal, n.name, n.engine);
        }
        if let Some(p) = a.physical_adapters.filter(|&p| p != 1) {
            println!("    {p} physical adapters");
        }
        if let Some(u) = &a.umd {
            println!("    D3D12 UMD: {}", u.display());
        }
        if let Some(g) = a.bar() {
            let aperture = g.aperture().map_or_default(|b| bytes(b.size));
            println!(
                "    pci::bar: {} BAR aperture {aperture}",
                g.name.as_deref().unwrap_or("")
            );
        }
    }
}
