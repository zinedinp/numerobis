//! OpenGL and OpenGL ES as facts: what a context's strings say and which
//! capabilities it offers beyond the GL 3.3 / ES 3.0 floor.
//!
//! No GL bindings: like [`vulkan`](crate::vulkan) this is data plus logic,
//! and the host makes the GL calls with whatever bindings it uses (glow,
//! gl, ...), then hands over the strings, extensions and limits.
//!
//! - [`version`]: `GL_VERSION`: desktop or ES, version, profile, the
//!   vendor's driver version or Mesa's.
//! - [`identity`]: `GL_VENDOR` and `GL_RENDERER`: vendor, architecture
//!   (Mesa's chip names, phone GPU models), software rasterisers and layers.
//! - [`caps`]: the [`Capability`]s, each with its [`Route`]s.
//! - [`Offer`] / [`Plan`]: the waterfall and its log; [`Quirk`]s are the
//!   host's to pass.
//!
//! ```
//! use numerobis::gl::{Capability as Cap, Identity, Offer, Plan, VersionInfo};
//!
//! // glGetString(GL_VERSION), GL_VENDOR, GL_RENDERER; glGetStringi(GL_EXTENSIONS).
//! let info = VersionInfo::parse("4.3.0 - Build 20.19.15.4531").unwrap();
//! let identity = Identity::new("Intel", "Intel(R) HD Graphics 4600");
//! let offer = Offer::new(info, identity, ["GL_ARB_buffer_storage"]);
//! let plan = Plan::new(offer, &[Cap::MultiDrawIndirect, Cap::ClipControl], &[]);
//! assert!(plan.has(Cap::MultiDrawIndirect));
//! assert_eq!(plan.lacking(&[Cap::ClipControl]), [Cap::ClipControl]);
//! println!("{plan}");
//! ```

pub mod caps;
pub mod identity;
mod plan;
pub mod version;

pub use crate::platform::Os;
pub use caps::{Capability, Route};
pub use identity::{Identity, Kind, Layer, Software};
pub use plan::{Limits, Offer, Plan, Quirk, Verdict};
pub use version::{Api, GlVersion, Profile, VersionInfo};
