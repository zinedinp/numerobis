//! Xe2 (graphics IP 20.x: Battlemage 20.01/20.02, Lunar Lake 20.04) and
//! Xe3 (30.x, Panther Lake).
//!
//! Intel has published no Programmer's Reference Manual for these
//! generations: the graphics-for-linux developer reference on intel.com
//! lists PRMs up to Alchemist/Arctic Sound-M (DG2), and no Xe-LPG, Xe2 or
//! Xe3 volume exists there (checked 2026-12). This crate takes command
//! layouts from the PRMs only, so nothing is encoded for them and the
//! encoder refuses them with [`unsupported`].
//!
//! What would be needed, each one `open` until a public PRM gives it:
//!
//! - open: `COMPUTE_WALKER` of Xe2: its length, the DW4 SIMD and local-ID
//!   fields and which SIMD sizes it accepts, the inline-data size.
//! - open: `INTERFACE_DESCRIPTOR_DATA` of Xe2: whether and where it
//!   selects the registers per thread, and the encoding.
//! - open: `POSTSYNC_DATA` of Xe2: length and field positions.
//! - open: `STATE_COMPUTE_MODE`, `CFE_STATE` and `STATE_BASE_ADDRESS` of
//!   Xe2: any added or moved fields.
//! - open: `PIPE_CONTROL` of Xe2: flag bits beyond the Xe-HPG set.
//! - open: the MOCS and PAT tables the kernel driver programs on Xe2/Xe3,
//!   for uncached and coherent access.

use crate::runtime::error::Error;

/// The refusal for a generation without a public PRM; `what` names it.
pub(crate) fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!(
        "Intel {what}: no public Programmer's Reference Manual gives its command layouts"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_names_the_generation() {
        let Error::Unsupported(text) = unsupported("Xe2 (20.01)") else {
            panic!("not Unsupported");
        };
        assert!(text.contains("Xe2 (20.01)"));
    }
}
