//! The `D3DKMT*` thunks: WDDM's user-mode entry into the graphics kernel
//! (`dxgkrnl.sys`), the same for every vendor. `gdi32.dll` exports them;
//! they are loaded at first use with `LoadLibraryA` and `GetProcAddress`,
//! not imported, so that a Windows build without some of them still starts
//! and only that area reports [`Error::Unsupported`].
//!
//! - [`status`]: `NTSTATUS` → [`Error`].
//! - [`table`]: the thunks, a table per area.
//! - here: one thunk ([`Thunk`]), loading ([`kmt`]), and
//!   `QueryAdapterInfo` for any plain payload ([`query`]).

use core::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

use super::types::{Handle, Plain, Qai, QueryAdapterInfo};
use crate::runtime::error::{Error, Result};

pub(crate) mod status;
pub(crate) mod table;

pub(crate) use status::{check, check_alloc, check_pending};
pub(crate) use table::Kmt;

/// A `D3DKMT*` thunk: `NTSTATUS APIENTRY f(T *)`.
pub(crate) struct Thunk<T>(unsafe extern "system" fn(*mut T) -> i32);

impl<T> Clone for Thunk<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Thunk<T> {}

impl<T> core::fmt::Debug for Thunk<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Thunk")
    }
}

impl<T> Thunk<T> {
    /// The raw `NTSTATUS`.
    ///
    /// # Safety
    ///
    /// Every pointer and size in `arg` describes memory valid for what the
    /// thunk reads and writes there; handles may be stale (the kernel checks
    /// those).
    pub(crate) unsafe fn call(self, arg: &mut T) -> i32 {
        // SAFETY: the caller's promise; `arg` is the struct `T` names.
        unsafe { (self.0)(arg) }
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    // The same signature as in `vulkan::loader` (one declaration per symbol
    // in a crate, or rustc warns).
    fn GetProcAddress(
        module: *mut c_void,
        name: *const c_char,
    ) -> Option<unsafe extern "system" fn()>;
}

/// A loaded library, never freed.
pub(crate) struct Module(*mut c_void);

impl Module {
    fn open(name: &CStr) -> Option<Module> {
        // SAFETY: a NUL-terminated name; the library stays loaded for the
        // process, so pointers taken from it stay valid.
        let m = unsafe { LoadLibraryA(name.as_ptr()) };
        (!m.is_null()).then_some(Module(m))
    }

    /// The export `name` as a thunk taking `T`.
    ///
    /// # Safety
    ///
    /// `name` is a function `NTSTATUS APIENTRY f(T *)`.
    pub(crate) unsafe fn get<T>(&self, name: &CStr) -> Option<Thunk<T>> {
        // SAFETY: a loaded module and a NUL-terminated name.
        let f = unsafe { GetProcAddress(self.0, name.as_ptr()) }?;
        // SAFETY: the caller names the signature; both are function pointers.
        Some(Thunk(unsafe {
            core::mem::transmute::<
                unsafe extern "system" fn(),
                unsafe extern "system" fn(*mut T) -> i32,
            >(f)
        }))
    }
}

/// The thunks, loaded once; [`Error::Unsupported`] without `gdi32.dll` or
/// the adapter thunks every WDDM Windows has.
pub(crate) fn kmt() -> Result<&'static Kmt> {
    static KMT: OnceLock<Option<Kmt>> = OnceLock::new();
    KMT.get_or_init(|| {
        let m = Module::open(c"gdi32.dll")?;
        // SAFETY: gdi32.dll's `D3DKMT*` exports, loaded for good.
        unsafe { Kmt::load(&m) }
    })
    .as_ref()
    .ok_or_else(|| Error::Unsupported("gdi32.dll without the D3DKMT thunks".into()))
}

/// `D3DKMTQueryAdapterInfo(adapter, kind)` into `out`, whose type is the
/// payload `kind` names (the kernel rejects a size that does not fit it).
pub(crate) fn query<T: Plain>(adapter: Handle, kind: Qai, out: &mut T) -> Result<()> {
    let mut q = QueryAdapterInfo {
        adapter,
        kind: kind.raw(),
        data: (&raw mut *out).cast(),
        size: u32::try_from(size_of::<T>())
            .map_err(|_| Error::InvalidArgument("query payload over 4 GiB".into()))?,
    };
    // SAFETY: `data` is `out`, valid for `size` bytes, and any bit pattern
    // the kernel writes is a valid `T` (`Plain`).
    check(unsafe { kmt()?.adapter.query_adapter_info.call(&mut q) })
}

/// [`query`] into a fresh value (`T` starting as `init`).
pub(crate) fn query_value<T: Plain>(adapter: Handle, kind: Qai, init: T) -> Result<T> {
    let mut v = init;
    query(adapter, kind, &mut v)?;
    Ok(v)
}
