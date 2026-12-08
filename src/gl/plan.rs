//! The waterfall: per capability the first route the context offers, unless
//! a limit or a known driver problem rules it out.

use std::collections::HashSet;
use std::fmt;

use super::caps::{Capability, Needs, Route};
use super::identity::{Identity, Layer};
use super::version::VersionInfo;
use crate::pci::{Architecture, DriverVersion, Vendor};
use crate::platform::Os;

/// The limits the waterfall reads, as `glGetIntegerv` returns them (zero
/// where the host did not ask).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Limits {
    /// `GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS`.
    pub vertex_storage_blocks: u32,
    /// `GL_MAX_TEXTURE_BUFFER_SIZE`, in texels.
    pub texture_buffer_texels: u32,
    /// `GL_MAX_TEXTURE_SIZE`.
    pub texture_size: u32,
    /// `GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT`.
    pub uniform_offset_alignment: u32,
    /// `GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT`.
    pub storage_offset_alignment: u32,
}

/// What a context offers: its version string, identity, extensions and limits.
#[derive(Debug, Clone)]
pub struct Offer {
    pub info: VersionInfo,
    pub identity: Identity,
    pub os: Os,
    pub limits: Limits,
    extensions: HashSet<String>,
}

impl Offer {
    /// From `GL_VERSION` (already parsed), `GL_VENDOR`/`GL_RENDERER` (as an
    /// [`Identity`]) and the names `glGetStringi(GL_EXTENSIONS, i)` lists.
    pub fn new<'a>(
        info: VersionInfo,
        identity: Identity,
        extensions: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        Self {
            info,
            identity,
            os: Os::HOST,
            limits: Limits::default(),
            extensions: extensions.into_iter().map(str::to_owned).collect(),
        }
    }

    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    #[must_use]
    pub fn with_os(mut self, os: Os) -> Self {
        self.os = os;
        self
    }

    /// Whether the context lists extension `name`.
    #[must_use]
    pub fn has_extension(&self, name: &str) -> bool {
        self.extensions.contains(name)
    }

    fn offers(&self, route: Route) -> bool {
        match route {
            Route::Core(version) => self.info.version.at_least(version),
            Route::Extension(name) => self.has_extension(name),
        }
    }

    fn meets(&self, needs: Needs) -> bool {
        match needs {
            Needs::Nothing => true,
            Needs::VertexStorageBlocks => self.limits.vertex_storage_blocks > 0,
        }
    }
}

/// A known driver problem: a capability that is offered but must not be
/// used. The host (majestix-gl) passes its list; numerobis ships none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quirk {
    pub capability: Capability,
    /// Only this vendor's drivers.
    pub vendor: Option<Vendor>,
    /// Only this architecture.
    pub architecture: Option<Architecture>,
    /// Only through this layer.
    pub layer: Option<Layer>,
    /// Only on this OS.
    pub os: Option<Os>,
    /// Only drivers older than this (the vendor's own numbering).
    pub driver_below: Option<DriverVersion>,
    /// Shown in the log.
    pub reason: &'static str,
}

impl Quirk {
    /// A quirk for `capability` everywhere, narrowed with the fields.
    #[must_use]
    pub const fn new(capability: Capability, reason: &'static str) -> Self {
        Self {
            capability,
            vendor: None,
            architecture: None,
            layer: None,
            os: None,
            driver_below: None,
            reason,
        }
    }

    /// Whether it applies to the context of `offer`. One that names a
    /// driver version never applies when the version is unknown.
    #[must_use]
    pub fn applies(&self, offer: &Offer) -> bool {
        let id = &offer.identity;
        let layer = match id.kind {
            super::identity::Kind::Layered(layer) => Some(layer),
            _ => None,
        };
        self.vendor.is_none_or(|v| id.vendor == v)
            && self.architecture.is_none_or(|a| id.architecture == a)
            && self.layer.is_none_or(|l| layer == Some(l))
            && self.os.is_none_or(|o| offer.os == o)
            && self
                .driver_below
                .is_none_or(|below| offer.info.driver.is_some_and(|d| d < below))
    }
}

/// Why a capability is or is not granted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Granted(Route),
    /// No route is offered.
    Missing,
    /// Offered, but the limit it needs is zero.
    Limited,
    /// Offered, but a quirk rules it out.
    Quirk(&'static str),
}

/// What the waterfall decided for each capability asked for.
#[derive(Debug, Clone)]
pub struct Plan {
    pub offer: Offer,
    outcomes: Vec<(Capability, Verdict)>,
}

impl Plan {
    /// Runs the waterfall for `wanted` (every capability when empty).
    #[must_use]
    pub fn new(offer: Offer, wanted: &[Capability], quirks: &[Quirk]) -> Self {
        let wanted = if wanted.is_empty() {
            Capability::ALL
        } else {
            wanted
        };
        let outcomes = wanted
            .iter()
            .map(|&cap| {
                let verdict = match cap.routes().iter().copied().find(|&r| offer.offers(r)) {
                    None => Verdict::Missing,
                    Some(_) if !offer.meets(cap.needs()) => Verdict::Limited,
                    Some(route) => quirks
                        .iter()
                        .find(|q| q.capability == cap && q.applies(&offer))
                        .map_or(Verdict::Granted(route), |q| Verdict::Quirk(q.reason)),
                };
                (cap, verdict)
            })
            .collect();
        Self { offer, outcomes }
    }

    #[must_use]
    pub fn has(&self, cap: Capability) -> bool {
        self.route(cap).is_some()
    }

    /// The route `cap` is granted through.
    #[must_use]
    pub fn route(&self, cap: Capability) -> Option<Route> {
        self.outcomes.iter().find_map(|&(c, v)| match v {
            Verdict::Granted(route) if c == cap => Some(route),
            _ => None,
        })
    }

    /// The capabilities of `required` not granted.
    #[must_use]
    pub fn lacking(&self, required: &[Capability]) -> Vec<Capability> {
        required.iter().copied().filter(|&c| !self.has(c)).collect()
    }

    #[must_use]
    pub fn outcomes(&self) -> &[(Capability, Verdict)] {
        &self.outcomes
    }
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.offer.info.version)?;
        for (cap, verdict) in &self.outcomes {
            match verdict {
                Verdict::Granted(route) => write!(f, "\n  {cap}: {route}")?,
                Verdict::Missing => write!(f, "\n  {cap}: not offered")?,
                Verdict::Limited => write!(f, "\n  {cap}: offered, but its limit is zero")?,
                Verdict::Quirk(reason) => write!(f, "\n  {cap}: off, {reason}")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::{GlVersion, Kind};
    use crate::pci::IntelArch;

    fn offer(version: &str, vendor: &str, renderer: &str, exts: &[&str]) -> Offer {
        Offer::new(
            VersionInfo::parse(version).unwrap(),
            Identity::new(vendor, renderer),
            exts.iter().copied(),
        )
    }

    #[test]
    fn core_versions_and_extensions_grant() {
        // Haswell on Windows: GL 4.3, buffer storage as an extension.
        let o = offer(
            "4.3.0 - Build 20.19.15.4531",
            "Intel",
            "Intel(R) HD Graphics 4600",
            &["GL_ARB_buffer_storage"],
        );
        let plan = Plan::new(o, &[], &[]);
        assert_eq!(
            plan.route(Capability::MultiDrawIndirect),
            Some(Route::Core(GlVersion::gl(4, 3)))
        );
        assert_eq!(
            plan.route(Capability::BufferStorage),
            Some(Route::Extension("GL_ARB_buffer_storage"))
        );
        assert!(!plan.has(Capability::ClipControl));
        // No limits given: SSBOs, but not in vertex shaders.
        assert!(plan.has(Capability::StorageBuffer));
        assert!(!plan.has(Capability::StorageInVertex));
    }

    #[test]
    fn es_routes_need_es_versions() {
        let o = offer("OpenGL ES 3.1 v1.r38p1-01eac0", "ARM", "Mali-G52 MC2", &[]).with_limits(
            Limits {
                vertex_storage_blocks: 0,
                ..Limits::default()
            },
        );
        let plan = Plan::new(
            o,
            &[
                Capability::ComputeShader,
                Capability::StorageInVertex,
                Capability::TextureBuffer,
                Capability::MultiDrawIndirect,
            ],
            &[],
        );
        assert!(plan.has(Capability::ComputeShader));
        assert_eq!(
            plan.lacking(&[
                Capability::StorageInVertex,
                Capability::TextureBuffer,
                Capability::MultiDrawIndirect
            ])
            .len(),
            3
        );
        assert_eq!(plan.outcomes()[1].1, Verdict::Limited);
    }

    #[test]
    fn quirks_take_out_what_drivers_get_wrong() {
        let quirk = Quirk {
            architecture: Some(Architecture::Intel(IntelArch::Gen7)),
            ..Quirk::new(
                Capability::BufferStorage,
                "persistent mapping is slow there",
            )
        };
        let ivb = offer(
            "4.6 (Core Profile) Mesa 24.3.1",
            "Intel",
            "Mesa Intel(R) HD Graphics 4000 (IVB GT2)",
            &[],
        );
        assert_eq!(ivb.identity.kind, Kind::Hardware);
        let plan = Plan::new(
            ivb,
            &[Capability::BufferStorage],
            std::slice::from_ref(&quirk),
        );
        assert_eq!(
            plan.outcomes()[0].1,
            Verdict::Quirk("persistent mapping is slow there")
        );
        let hsw = offer(
            "4.6 (Core Profile) Mesa 24.3.1",
            "Intel",
            "Mesa Intel(R) HD Graphics 4600 (HSW GT2)",
            &[],
        );
        assert!(
            Plan::new(hsw, &[Capability::BufferStorage], &[quirk]).has(Capability::BufferStorage)
        );
        let dsa = Quirk {
            layer: Some(Layer::D3d12),
            ..Quirk::new(Capability::DirectStateAccess, "broken on GLOn12")
        };
        let on12 = offer(
            "4.6 (Compatibility Profile) Mesa 24.3.1",
            "Microsoft Corporation",
            "D3D12 (Qualcomm(R) Adreno(TM) X1-85 GPU)",
            &[],
        );
        let plan = Plan::new(on12, &[Capability::DirectStateAccess], &[dsa]);
        assert!(!plan.has(Capability::DirectStateAccess));
        assert!(
            plan.to_string()
                .contains("DirectStateAccess: off, broken on GLOn12")
        );
    }
}
