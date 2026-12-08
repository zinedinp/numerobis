//! Which kernel-driver versions a raw path opens: the private ABIs (RM,
//! the Windows UMD data) change between releases, so only tested ones,
//! unless the user says otherwise.

use crate::pci::DriverVersion;
use crate::runtime::error::{Error, Result};

/// Driver versions a raw path was tested with, and the variable that
/// opens any version.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DriverPolicy {
    pub(crate) tested: &'static [&'static str],
    /// Set (to anything): every version opens.
    pub(crate) any_env: &'static str,
}

impl DriverPolicy {
    /// # Errors
    ///
    /// [`Error::DriverTooOld`] below every tested version,
    /// [`Error::DriverUntested`] for another untested one.
    pub(crate) fn check(&self, version: &str) -> Result<()> {
        if std::env::var_os(self.any_env).is_some() {
            return Ok(());
        }
        refusal(version, self.tested).map_or(Ok(()), Err)
    }
}

/// Why the driver `version` isn't opened: [`Error::DriverTooOld`] below
/// every `tested` one, [`Error::DriverUntested`] otherwise (newer, between
/// two, unreadable); `None` for a tested one.
fn refusal(version: &str, tested: &[&str]) -> Option<Error> {
    if tested.contains(&version) {
        return None;
    }
    let oldest = tested.iter().filter_map(|v| DriverVersion::parse(v)).min();
    let older = DriverVersion::parse(version)
        .zip(oldest)
        .is_some_and(|(have, oldest)| have < oldest);
    let (have, tested) = (version.to_owned(), tested.join(" or "));
    Some(if older {
        Error::DriverTooOld { have, need: tested }
    } else {
        Error::DriverUntested { have, tested }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untested_drivers_are_refused_as_older_or_untested() {
        let tested = ["620.70.06"];
        assert_eq!(refusal("620.70.06", &tested), None);
        assert_eq!(
            refusal("620.85.02", &tested),
            Some(Error::DriverUntested {
                have: "620.85.02".into(),
                tested: "620.70.06".into()
            })
        );
        assert!(matches!(
            refusal("580.95.05", &tested),
            Some(Error::DriverTooOld { .. })
        ));
        // Between two tested releases, or unreadable: untested.
        let two = ["590.44.01", "620.70.06"];
        assert!(matches!(
            refusal("600.10.01", &two),
            Some(Error::DriverUntested { .. })
        ));
        assert!(matches!(
            refusal("devel", &tested),
            Some(Error::DriverUntested { .. })
        ));
        assert_eq!(
            refusal("620.85.02", &tested).unwrap().to_string(),
            "driver untested: have 620.85.02, tested 620.70.06"
        );
    }

    #[test]
    fn the_variable_opens_every_version() {
        let p = DriverPolicy {
            tested: &["1.0.0"],
            any_env: "NUMEROBIS_TEST_POLICY_UNSET_VARIABLE",
        };
        assert!(p.check("1.0.0").is_ok());
        assert!(p.check("2.0.0").is_err());
        let p = DriverPolicy {
            any_env: "PATH",
            ..p
        };
        assert!(p.check("2.0.0").is_ok());
    }
}
