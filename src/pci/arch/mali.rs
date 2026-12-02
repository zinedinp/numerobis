//! Arm Mali generations. Mali sits on a platform bus, not PCI: the
//! generation comes from the model in the driver's name.

use super::model_after;

/// Arm Mali architectures, oldest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaliArch {
    /// Utgard: Mali-200 to Mali-470, GLES 2.0 only.
    Utgard,
    /// Midgard: Mali-T600 to T800, GLES 3.1/3.2.
    Midgard,
    /// Bifrost: Mali-G31, G51, G52, G71, G72, G76.
    Bifrost,
    /// Valhall: Mali-G57 to G715.
    Valhall,
    /// Arm's 5th Gen: Mali-G620/G720 and later, Immortalis-G720/G925.
    Gen5,
}

impl MaliArch {
    /// From `"Mali-G52 MC2"`, `"Mali-T720"`, `"Mali-400 MP"`,
    /// `"Immortalis-G720"`.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        if let Some(model) = model_after(name, "Mali-T") {
            return (600..900).contains(&model).then_some(Self::Midgard);
        }
        if let Some(model) =
            model_after(name, "Mali-G").or_else(|| model_after(name, "Immortalis-G"))
        {
            return Some(match model {
                31 | 51 | 52 | 71 | 72 | 76 => Self::Bifrost,
                57 | 68 | 77 | 78 | 310 | 510 | 610 | 615 | 710 | 715 => Self::Valhall,
                620 | 625 | 720 | 725 | 925 => Self::Gen5,
                _ => return None,
            });
        }
        let model = model_after(name, "Mali-")?;
        (200..500).contains(&model).then_some(Self::Utgard)
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Utgard => "Mali Utgard",
            Self::Midgard => "Mali Midgard",
            Self::Bifrost => "Mali Bifrost",
            Self::Valhall => "Mali Valhall",
            Self::Gen5 => "Mali 5th Gen",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malis_are_named_by_their_model() {
        let m = MaliArch::from_name;
        assert_eq!(m("Mali-400 MP"), Some(MaliArch::Utgard));
        assert_eq!(m("Mali-T720"), Some(MaliArch::Midgard));
        assert_eq!(m("Mali-T880 MP12"), Some(MaliArch::Midgard));
        assert_eq!(m("Mali-G52 MC2"), Some(MaliArch::Bifrost));
        assert_eq!(m("Mali-G76"), Some(MaliArch::Bifrost));
        assert_eq!(m("Mali-G57 MC3"), Some(MaliArch::Valhall));
        assert_eq!(m("Mali-G610 MC4"), Some(MaliArch::Valhall));
        assert_eq!(m("Mali-G720-Immortalis MC12"), Some(MaliArch::Gen5));
        assert_eq!(m("Immortalis-G925"), Some(MaliArch::Gen5));
        assert_eq!(m("Mali-G99"), None);
        assert_eq!(m("Adreno (TM) 506"), None);
    }
}
