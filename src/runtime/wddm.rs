//! WDDM, vendor-neutral: the adapters Windows' graphics kernel lists, and
//! what it says about each without a vendor API (PCI ids and location,
//! WDDM and driver versions, hardware scheduling, the memory model and
//! segments, the physical adapters with this process's budgets, the
//! engines, the user-mode drivers).
//!
//! ```no_run
//! for a in numerobis::wddm::adapters()? {
//!     println!("{:#x} {:?} [{}]", a.luid, a.name, a.kind);
//! }
//! # Ok::<(), numerobis::Error>(())
//! ```
//!
//! The raw Windows backends sit on the same layer (`D3DKMT*`).

pub use super::os::windows::adapter::{
    Adapter, AdapterKind, Budget, Hags, MemoryModel, Node, NodeEngine, NodeFlags, PciIds, Physical,
    Segments, UmdApi, UserModeDriver, adapter, adapters,
};

/// Windows only; run on an Intel Arc B580 and an RTX 2070 SUPER (x64 and
/// x86): adapters, devices, paging queues, monitored fences, GPU VA and
/// allocations over existing host pages.
pub const SUPPORT: crate::platform::Support = crate::platform::Support::WINDOWS_ONLY_TESTED;
