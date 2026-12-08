//! `GL_VERSION`: the API and version a context gives, its profile, and the
//! driver version each vendor appends.

use std::fmt;

use crate::pci::DriverVersion;

/// Desktop OpenGL or OpenGL ES.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Api {
    Gl,
    Es,
}

/// A context's API and version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlVersion {
    pub api: Api,
    pub major: u8,
    pub minor: u8,
}

impl GlVersion {
    /// Desktop GL `major.minor`.
    #[must_use]
    pub const fn gl(major: u8, minor: u8) -> Self {
        Self {
            api: Api::Gl,
            major,
            minor,
        }
    }

    /// OpenGL ES `major.minor`.
    #[must_use]
    pub const fn es(major: u8, minor: u8) -> Self {
        Self {
            api: Api::Es,
            major,
            minor,
        }
    }

    /// Whether this is `other`'s API at `other`'s version or newer.
    #[must_use]
    pub const fn at_least(self, other: Self) -> bool {
        matches!(
            (self.api, other.api),
            (Api::Gl, Api::Gl) | (Api::Es, Api::Es)
        ) && (self.major > other.major || (self.major == other.major && self.minor >= other.minor))
    }
}

impl fmt::Display for GlVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.api {
            Api::Gl => write!(f, "OpenGL {}.{}", self.major, self.minor),
            Api::Es => write!(f, "OpenGL ES {}.{}", self.major, self.minor),
        }
    }
}

/// A desktop context's profile, where the version string names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Profile {
    Core,
    Compatibility,
}

/// What a `GL_VERSION` string says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VersionInfo {
    pub version: GlVersion,
    pub profile: Option<Profile>,
    /// The vendor driver's own version: NVIDIA's `566.36`, Intel's
    /// `32.0.101.9175`, AMD's `24.10.1`, Adreno's `V@0502.0` as `502.0`,
    /// Mali's `r38p1` as `38.1`, macOS's `INTEL-18.8.16`.
    pub driver: Option<DriverVersion>,
    /// Mesa's version when Mesa is the driver.
    pub mesa: Option<DriverVersion>,
}

impl VersionInfo {
    /// `"4.6.0 NVIDIA 566.36"`, `"4.6 (Core Profile) Mesa 24.3.1"`,
    /// `"OpenGL ES 3.2 V@0502.0 (GIT@...)"`, `"4.1 INTEL-18.8.16"`; `None`
    /// when it starts with no version.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        let (api, rest) = match text.strip_prefix("OpenGL ES") {
            Some(rest) => (
                Api::Es,
                rest.trim_start_matches(['-', 'C', 'M']).trim_start(),
            ),
            None => (Api::Gl, text),
        };
        let number = DriverVersion::parse(rest)?;
        let (&major, &minor) = (number.parts().first()?, number.parts().get(1)?);
        let version = GlVersion {
            api,
            major: u8::try_from(major).ok()?,
            minor: u8::try_from(minor).ok()?,
        };
        let tail = &rest[rest.find(' ').unwrap_or(rest.len())..];
        let profile = if tail.contains("Core Profile") {
            Some(Profile::Core)
        } else if tail.contains("Compatibility Profile") {
            Some(Profile::Compatibility)
        } else {
            None
        };
        let mesa = after(tail, "Mesa ");
        let driver = if mesa.is_some() {
            None
        } else {
            driver_of(tail)
        };
        Some(Self {
            version,
            profile,
            driver,
            mesa,
        })
    }
}

/// The version that starts right after `marker` in `text`.
fn after(text: &str, marker: &str) -> Option<DriverVersion> {
    DriverVersion::parse(&text[text.find(marker)? + marker.len()..])
}

/// The vendor's driver version in the text after the GL version.
fn driver_of(tail: &str) -> Option<DriverVersion> {
    // Intel on Windows; AMD's "Core Profile Context 24.10.1".
    if let Some(v) = after(tail, "Build ").or_else(|| after(tail, "Context ")) {
        return Some(v);
    }
    // Adreno: "V@0502.0".
    if let Some(v) = after(tail, "V@") {
        return Some(v);
    }
    // Mali: "v1.r38p1-01eac0".
    if let Some(at) = tail.find(".r") {
        let release = &tail[at + 2..];
        let (r, p) = release.split_once('p')?;
        let p_end = p.find(|c: char| !c.is_ascii_digit()).unwrap_or(p.len());
        return Some(DriverVersion::new(&[
            r.parse().ok()?,
            p[..p_end].parse().ok()?,
        ]));
    }
    // macOS: "INTEL-18.8.16", "NVIDIA-14.0.32", "ATI-4.6.20", "Metal - 88.1".
    if let Some(v) = ["INTEL-", "NVIDIA-", "ATI-", "AMD-", "Metal - "]
        .iter()
        .find_map(|marker| after(tail, marker))
    {
        return Some(v);
    }
    // NVIDIA elsewhere: "4.6.0 NVIDIA 566.36".
    after(tail, "NVIDIA ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> VersionInfo {
        VersionInfo::parse(text).expect(text)
    }

    fn version(v: Option<DriverVersion>) -> Option<String> {
        v.map(|v| v.to_string())
    }

    #[test]
    fn desktop_versions_and_their_drivers() {
        let intel = parse("4.6.0 - Build 32.0.101.9175");
        assert_eq!(intel.version, GlVersion::gl(4, 6));
        assert_eq!(version(intel.driver).as_deref(), Some("32.0.101.9175"));
        let nvidia = parse("4.6.0 NVIDIA 566.36");
        assert_eq!(version(nvidia.driver).as_deref(), Some("566.36"));
        let amd = parse("4.6.0 Core Profile Context 24.10.1.240923");
        assert_eq!(amd.profile, Some(Profile::Core));
        assert_eq!(version(amd.driver).as_deref(), Some("24.10.1.240923"));
        let mesa = parse("4.5 (Core Profile) Mesa 24.3.1-devel");
        assert_eq!(mesa.version, GlVersion::gl(4, 5));
        assert_eq!(version(mesa.mesa).as_deref(), Some("24.3.1"));
        assert_eq!(mesa.driver, None);
        let haswell = parse("4.3.0 - Build 20.19.15.4531");
        assert_eq!(haswell.version, GlVersion::gl(4, 3));
        let mac = parse("4.1 INTEL-18.8.16");
        assert_eq!(version(mac.driver).as_deref(), Some("18.8.16"));
    }

    #[test]
    fn es_versions_and_their_drivers() {
        let adreno = parse("OpenGL ES 3.2 V@0502.0 (GIT@704ecd9a2b, Ib3f3e69395, 1609240670)");
        assert_eq!(adreno.version, GlVersion::es(3, 2));
        assert_eq!(version(adreno.driver).as_deref(), Some("502.0"));
        let mali = parse("OpenGL ES 3.2 v1.r38p1-01eac0.c1a71ccca2acf211eb87c5db5322f569");
        assert_eq!(version(mali.driver).as_deref(), Some("38.1"));
        let mesa = parse("OpenGL ES 3.1 Mesa 23.2.1");
        assert_eq!(mesa.version, GlVersion::es(3, 1));
        assert_eq!(version(mesa.mesa).as_deref(), Some("23.2.1"));
        assert_eq!(parse("OpenGL ES-CM 1.1").version, GlVersion::es(1, 1));
        assert_eq!(VersionInfo::parse("Some driver"), None);
    }

    #[test]
    fn versions_compare_within_their_api() {
        assert!(GlVersion::gl(4, 6).at_least(GlVersion::gl(3, 3)));
        assert!(!GlVersion::gl(3, 3).at_least(GlVersion::gl(4, 0)));
        assert!(!GlVersion::es(3, 2).at_least(GlVersion::gl(3, 0)));
        assert_eq!(GlVersion::es(3, 0).to_string(), "OpenGL ES 3.0");
    }
}
