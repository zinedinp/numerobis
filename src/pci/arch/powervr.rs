//! Imagination PowerVR generations, from the model in the driver's name.

/// Imagination PowerVR architectures, oldest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PowerVrArch {
    /// Series 5 and 5XT (SGX): GLES 2.0.
    Sgx,
    /// Rogue: Series 6 to 9XT, and the A- and B-Series cores built on it
    /// (Mesa's `pvr` driver calls them all Rogue).
    Rogue,
}

impl PowerVrArch {
    /// From `"PowerVR SGX 544MP"`, `"PowerVR Rogue GE8320"`,
    /// `"PowerVR B-Series BXM-8-256"`.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        let rest = &name[name.find("PowerVR")? + "PowerVR".len()..];
        if rest.contains("SGX") {
            Some(Self::Sgx)
        } else if rest.contains("Rogue")
            || rest.contains("A-Series")
            || rest.contains("B-Series")
            || ["GE8", "GM9", "GT7", "GX6", "G6"]
                .iter()
                .any(|core| rest.contains(core))
        {
            Some(Self::Rogue)
        } else {
            None
        }
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Sgx => "PowerVR SGX",
            Self::Rogue => "PowerVR Rogue",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powervrs_are_named_by_their_model() {
        let p = PowerVrArch::from_name;
        assert_eq!(p("PowerVR SGX 544MP"), Some(PowerVrArch::Sgx));
        assert_eq!(p("PowerVR Rogue GE8320"), Some(PowerVrArch::Rogue));
        assert_eq!(p("PowerVR GX6250"), Some(PowerVrArch::Rogue));
        assert_eq!(p("PowerVR B-Series BXM-8-256"), Some(PowerVrArch::Rogue));
        assert_eq!(p("PowerVR D-Series DXT-48-1536"), None);
        assert_eq!(p("Mali-G52"), None);
    }
}
