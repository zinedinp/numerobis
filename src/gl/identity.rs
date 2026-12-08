//! Who is behind a context: `GL_VENDOR` and `GL_RENDERER` read back to a
//! [`Vendor`], an [`Architecture`] where the string gives it away, and
//! whether the GPU is real, a software rasteriser or a translation layer.
//!
//! Desktop GPUs are better named by their PCI ids ([`pci::bar`]); the
//! renderer string matters where there are none (phones, virtual machines,
//! macOS) and for telling layers and software apart.
//!
//! [`pci::bar`]: crate::pci::bar

use crate::pci::{Architecture, Vendor};

/// A software rasteriser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Software {
    /// Mesa's llvmpipe (and its offscreen variant).
    Llvmpipe,
    /// Mesa's softpipe or swrast.
    Softpipe,
    /// Google's `SwiftShader`.
    SwiftShader,
    /// Windows' own GL 1.1 ("GDI Generic").
    GdiGeneric,
}

/// GL implemented on top of another API or across a VM boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layer {
    /// Mesa's Zink: GL on Vulkan.
    Zink,
    /// Mesa's D3D12 driver (`GLOn12`, Windows on Arm).
    D3d12,
    /// ANGLE: GL ES on D3D, Vulkan, Metal or desktop GL.
    Angle,
    /// virgl: a guest's GL through virtio (`ChromeOS`' Crostini, QEMU).
    Virgl,
    /// `VMware`'s `SVGA3D`.
    Svga,
    /// macOS' GL on Metal (Apple Silicon).
    AppleMetal,
}

/// What kind of implementation answers the GL calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Hardware,
    Software(Software),
    Layered(Layer),
}

/// What `GL_VENDOR` and `GL_RENDERER` tell about a context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Identity {
    pub vendor: Vendor,
    pub architecture: Architecture,
    pub kind: Kind,
}

impl Identity {
    /// From the two strings as the driver returns them.
    #[must_use]
    pub fn new(vendor: &str, renderer: &str) -> Self {
        let kind = kind(renderer);
        let vendor = vendor_of(vendor, renderer);
        let architecture = match kind {
            Kind::Software(_) => Architecture::Unknown,
            _ => Architecture::from_name(vendor, renderer),
        };
        Self {
            vendor,
            architecture,
            kind,
        }
    }
}

fn kind(renderer: &str) -> Kind {
    let r = renderer.to_ascii_lowercase();
    let has = |s: &str| r.contains(s);
    if has("llvmpipe") || has("mesa offscreen") {
        Kind::Software(Software::Llvmpipe)
    } else if has("softpipe") || has("software rasterizer") || has("swrast") {
        Kind::Software(Software::Softpipe)
    } else if has("swiftshader") {
        Kind::Software(Software::SwiftShader)
    } else if has("gdi generic") {
        Kind::Software(Software::GdiGeneric)
    } else if has("zink") {
        Kind::Layered(Layer::Zink)
    } else if r.starts_with("d3d12") {
        Kind::Layered(Layer::D3d12)
    } else if r.starts_with("angle") {
        Kind::Layered(Layer::Angle)
    } else if has("virgl") {
        Kind::Layered(Layer::Virgl)
    } else if has("svga3d") {
        Kind::Layered(Layer::Svga)
    } else if r.starts_with("apple m") {
        Kind::Layered(Layer::AppleMetal)
    } else {
        Kind::Hardware
    }
}

/// The vendor named in either string ([`Vendor::from_name`]); Mesa's older
/// Gallium vendors (`"X.Org"`, `"VMware, Inc."`) only say it is Mesa.
fn vendor_of(vendor: &str, renderer: &str) -> Vendor {
    Vendor::from_name(&format!("{vendor} {renderer}")).unwrap_or_else(|| {
        let v = vendor.to_ascii_lowercase();
        if v.contains("x.org") || v.contains("vmware") {
            Vendor::Mesa
        } else {
            Vendor::Other(0)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pci::{AdrenoArch, AmdArch, IntelArch, MaliArch, NvidiaArch};

    fn id(vendor: &str, renderer: &str) -> Identity {
        Identity::new(vendor, renderer)
    }

    #[test]
    fn mesa_names_its_chips() {
        let hsw = id("Intel", "Mesa Intel(R) HD Graphics 4600 (HSW GT2)");
        assert_eq!(hsw.vendor, Vendor::Intel);
        assert_eq!(hsw.architecture, Architecture::Intel(IntelArch::Gen7_5));
        assert_eq!(hsw.kind, Kind::Hardware);
        let ivb = id(
            "Intel Open Source Technology Center",
            "Mesa DRI Intel(R) Ivybridge Mobile (IVB GT2)",
        );
        assert_eq!(ivb.architecture, Architecture::Intel(IntelArch::Gen7));
        let barts = id("X.Org", "AMD BARTS (DRM 2.50.0 / 6.1.0, LLVM 15.0.7)");
        assert_eq!(barts.vendor, Vendor::Amd);
        assert_eq!(barts.architecture, Architecture::Amd(AmdArch::TeraScale2));
        let polaris = id(
            "AMD",
            "AMD Radeon RX 580 Series (radeonsi, polaris10, LLVM 17.0.6, DRM 3.57, 6.8.0)",
        );
        assert_eq!(polaris.architecture, Architecture::Amd(AmdArch::Gcn4));
        let fermi = id("nouveau", "NVC1");
        assert_eq!(fermi.vendor, Vendor::Nvidia);
        assert_eq!(fermi.architecture, Architecture::Nvidia(NvidiaArch::Fermi));
        assert_eq!(
            id("nouveau", "NV124").architecture,
            Architecture::Nvidia(NvidiaArch::Maxwell)
        );
        assert_eq!(
            id("nouveau", "NVE7").architecture,
            Architecture::Nvidia(NvidiaArch::Kepler)
        );
    }

    #[test]
    fn phones_are_named_by_their_model() {
        let adreno = id("Qualcomm", "Adreno (TM) 506");
        assert_eq!(adreno.vendor, Vendor::Qualcomm);
        assert_eq!(adreno.architecture, Architecture::Adreno(AdrenoArch::A5xx));
        let mali = id("ARM", "Mali-G52 MC2");
        assert_eq!(mali.vendor, Vendor::Arm);
        assert_eq!(mali.architecture, Architecture::Mali(MaliArch::Bifrost));
        let pvr = id("Imagination Technologies", "PowerVR Rogue GE8320");
        assert_eq!(pvr.vendor, Vendor::ImgTec);
    }

    #[test]
    fn proprietary_desktop_names_leave_the_architecture_to_pci() {
        let intel = id("Intel", "Intel(R) Arc(TM) B580 Graphics");
        assert_eq!(
            (intel.vendor, intel.architecture),
            (Vendor::Intel, Architecture::Unknown)
        );
        let nvidia = id("NVIDIA Corporation", "NVIDIA GeForce GTX 970/PCIe/SSE2");
        assert_eq!(nvidia.vendor, Vendor::Nvidia);
        assert_eq!(nvidia.kind, Kind::Hardware);
        let amd = id("ATI Technologies Inc.", "AMD Radeon HD 6800 Series");
        assert_eq!(amd.vendor, Vendor::Amd);
    }

    #[test]
    fn software_and_layers_are_told_apart() {
        assert_eq!(
            id("Mesa", "llvmpipe (LLVM 15.0.7, 256 bits)").kind,
            Kind::Software(Software::Llvmpipe)
        );
        assert_eq!(
            id("Microsoft Corporation", "GDI Generic").kind,
            Kind::Software(Software::GdiGeneric)
        );
        assert_eq!(
            id(
                "Microsoft Corporation",
                "D3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)"
            )
            .kind,
            Kind::Layered(Layer::D3d12)
        );
        assert_eq!(
            id(
                "Google Inc. (Intel)",
                "ANGLE (Intel, Intel(R) UHD Graphics 620 Direct3D11 vs_5_0 ps_5_0, D3D11)"
            )
            .kind,
            Kind::Layered(Layer::Angle)
        );
        assert_eq!(
            id("Red Hat", "virgl (Intel(R) UHD Graphics 600)").kind,
            Kind::Layered(Layer::Virgl)
        );
        assert_eq!(
            id(
                "Collabora Ltd",
                "zink Vulkan 1.3(NVIDIA GeForce RTX 3080 (NVIDIA_PROPRIETARY))"
            )
            .kind,
            Kind::Layered(Layer::Zink)
        );
        assert_eq!(
            id("Apple", "Apple M1").kind,
            Kind::Layered(Layer::AppleMetal)
        );
    }
}
