//! Lists every GPU's PCIe link, BAR aperture and resizable-BAR state, or
//! for an integrated or `SoC` GPU the system RAM it shares, and the upload
//! path a backend would take.
//!
//! `cargo run --example bars`. Tested on Windows (Intel Arc B580) and Linux
//! (AMD Radeon 680M, integrated) ([`numerobis::pci::bar::SUPPORT`]).

fn main() {
    println!(
        "pci::bar on {} ({})",
        numerobis::platform::Os::HOST,
        numerobis::pci::bar::SUPPORT
    );
    match numerobis::ram::system() {
        Some(ram) => println!("system RAM: {ram}"),
        None => println!("system RAM: not readable"),
    }
    match numerobis::pci::bar::scan() {
        Ok([]) => println!("no display-class PCI devices"),
        Ok(gpus) => {
            for gpu in gpus {
                println!("{gpu}");
                println!("  uploads: {}", gpu.upload_path());
                if gpu.driver.is_known() {
                    println!("  driver: {}", gpu.driver);
                }
                for bar in &gpu.bars {
                    println!(
                        "    BAR{} {:>10} at {:#014x}{}{}",
                        bar.index.map_or_else(|| "?".into(), |i| i.to_string()),
                        numerobis::vulkan::memory::bytes(bar.size),
                        bar.base,
                        if bar.above_4g() { ", above 4 GiB" } else { "" },
                        if bar.resizable.is_empty() {
                            String::new()
                        } else {
                            format!(", resizable to {} sizes", bar.resizable.len())
                        },
                    );
                }
            }
        }
        Err(e) => println!("cannot read the PCI devices: {e}"),
    }
}
