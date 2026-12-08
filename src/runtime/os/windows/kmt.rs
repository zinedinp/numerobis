//! The `D3DKMT*` thunks: WDDM's user-mode entry into the graphics kernel
//! (`dxgkrnl.sys`), the same for every vendor. `gdi32.dll` exports them;
//! they are loaded at first use with `LoadLibraryA` and `GetProcAddress`,
//! not imported, so that a Windows build without one of them still starts
//! and only that path reports [`Error::Unsupported`].

use core::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;
use std::time::Duration;

use super::types::{
    CloseAdapter, EnumAdapters2, EnumAdapters3, Handle, OpenAdapterFromLuid, Plain,
    QueryAdapterInfo, QueryVideoMemoryInfo,
};
use crate::runtime::error::{Error, Result};

/// `NTSTATUS` values the thunks return that callers tell apart.
pub(crate) mod status {
    pub(crate) const SUCCESS: i32 = 0;
    /// A wait ended at its timeout (a success code).
    pub(crate) const TIMEOUT: i32 = 0x0000_0102;
    /// Accepted, finishing later (`MakeResident`: wait for the paging fence).
    pub(crate) const PENDING: i32 = 0x0000_0103;
    pub(crate) const NO_MEMORY: i32 = 0xC000_0017_u32.cast_signed();
    pub(crate) const BUFFER_TOO_SMALL: i32 = 0xC000_0023_u32.cast_signed();
    pub(crate) const INVALID_PARAMETER: i32 = 0xC000_000D_u32.cast_signed();
    pub(crate) const NOT_SUPPORTED: i32 = 0xC000_00BB_u32.cast_signed();
    pub(crate) const DEVICE_REMOVED: i32 = 0xC000_02B6_u32.cast_signed();
    pub(crate) const GRAPHICS_NO_VIDEO_MEMORY: i32 = 0xC01E_0100_u32.cast_signed();
}

/// The [`Error`] for a failed thunk. `OutOfMemory` carries no size and
/// `Timeout` no duration here; [`check_alloc`] and [`check_wait`] know them.
pub(crate) fn error(s: i32) -> Error {
    match s {
        status::NO_MEMORY | status::GRAPHICS_NO_VIDEO_MEMORY => Error::OutOfMemory { requested: 0 },
        status::DEVICE_REMOVED => Error::DeviceLost,
        status::TIMEOUT => Error::Timeout(Duration::ZERO),
        s => Error::NtStatus(s),
    }
}

/// `Ok` for `STATUS_SUCCESS` only; any other status (also the success
/// codes [`status::TIMEOUT`] and [`status::PENDING`]) is an [`error`].
pub(crate) fn check(s: i32) -> Result<()> {
    if s == status::SUCCESS {
        Ok(())
    } else {
        Err(error(s))
    }
}

/// [`check`] for an allocation of `bytes`.
pub(crate) fn check_alloc(s: i32, bytes: usize) -> Result<()> {
    check(s).map_err(|e| match e {
        Error::OutOfMemory { .. } => Error::OutOfMemory { requested: bytes },
        e => e,
    })
}

/// [`check`] for a wait of `timeout`.
pub(crate) fn check_wait(s: i32, timeout: Duration) -> Result<()> {
    check(s).map_err(|e| match e {
        Error::Timeout(_) => Error::Timeout(timeout),
        e => e,
    })
}

/// A `D3DKMT*` thunk: `NTSTATUS APIENTRY f(D3DKMT_X *)`.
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

/// The thunks this module loads. The first four exist on every WDDM
/// Windows (Windows 8 and later); the others are `None` where `gdi32.dll`
/// lacks them.
#[derive(Debug)]
pub(crate) struct Kmt {
    pub(crate) enum_adapters2: Thunk<EnumAdapters2>,
    pub(crate) open_adapter_from_luid: Thunk<OpenAdapterFromLuid>,
    pub(crate) close_adapter: Thunk<CloseAdapter>,
    pub(crate) query_adapter_info: Thunk<QueryAdapterInfo>,
    /// Windows 10 2004 and later.
    pub(crate) enum_adapters3: Option<Thunk<EnumAdapters3>>,
    /// Windows 10 1607 and later.
    pub(crate) query_video_memory_info: Option<Thunk<QueryVideoMemoryInfo>>,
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

/// The thunks, loaded once; [`Error::Unsupported`] without `gdi32.dll` or
/// one of the four every WDDM Windows has.
pub(crate) fn kmt() -> Result<&'static Kmt> {
    static KMT: OnceLock<Option<Kmt>> = OnceLock::new();
    KMT.get_or_init(load)
        .as_ref()
        .ok_or_else(|| Error::Unsupported("gdi32.dll without the D3DKMT thunks".into()))
}

fn load() -> Option<Kmt> {
    // SAFETY: a NUL-terminated name; the library stays loaded for the
    // process (never freed), so the pointers taken from it stay valid.
    let module = unsafe { LoadLibraryA(c"gdi32.dll".as_ptr()) };
    if module.is_null() {
        return None;
    }
    // SAFETY (each `thunk`): the names are the documented thunks, whose
    // signature is `NTSTATUS APIENTRY f(T *)` with `T` the struct beside it.
    unsafe {
        Some(Kmt {
            enum_adapters2: thunk(module, c"D3DKMTEnumAdapters2")?,
            open_adapter_from_luid: thunk(module, c"D3DKMTOpenAdapterFromLuid")?,
            close_adapter: thunk(module, c"D3DKMTCloseAdapter")?,
            query_adapter_info: thunk(module, c"D3DKMTQueryAdapterInfo")?,
            enum_adapters3: thunk(module, c"D3DKMTEnumAdapters3"),
            query_video_memory_info: thunk(module, c"D3DKMTQueryVideoMemoryInfo"),
        })
    }
}

/// # Safety
///
/// `name` is a thunk that takes a pointer to `T` and returns `NTSTATUS`.
unsafe fn thunk<T>(module: *mut c_void, name: &CStr) -> Option<Thunk<T>> {
    // SAFETY: a loaded module and a NUL-terminated name.
    let f = unsafe { GetProcAddress(module, name.as_ptr()) }?;
    // SAFETY: the caller names the signature; both are function pointers.
    Some(Thunk(unsafe {
        core::mem::transmute::<unsafe extern "system" fn(), unsafe extern "system" fn(*mut T) -> i32>(
            f,
        )
    }))
}

/// `D3DKMTQueryAdapterInfo(adapter, kind)` into `out`, whose type is the
/// payload `kind` names (the kernel rejects a size that does not fit it).
pub(crate) fn query<T: Plain>(adapter: Handle, kind: u32, out: &mut T) -> Result<()> {
    let mut q = QueryAdapterInfo {
        adapter,
        kind,
        data: (&raw mut *out).cast(),
        size: u32::try_from(size_of::<T>())
            .map_err(|_| Error::InvalidArgument("query payload over 4 GiB".into()))?,
    };
    // SAFETY: `data` is `out`, valid for `size` bytes, and any bit pattern
    // the kernel writes is a valid `T` (`Plain`).
    check(unsafe { kmt()?.query_adapter_info.call(&mut q) })
}

/// [`query`] into a fresh value (`T` starting as `init`).
pub(crate) fn query_value<T: Plain>(adapter: Handle, kind: u32, init: T) -> Result<T> {
    let mut v = init;
    query(adapter, kind, &mut v)?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::os::abi::check_constants;

    #[test]
    fn statuses_become_errors() {
        assert_eq!(check(status::SUCCESS), Ok(()));
        assert_eq!(
            check_alloc(status::GRAPHICS_NO_VIDEO_MEMORY, 4096),
            Err(Error::OutOfMemory { requested: 4096 })
        );
        assert_eq!(
            check_alloc(status::NO_MEMORY, 64),
            Err(Error::OutOfMemory { requested: 64 })
        );
        assert_eq!(check(status::DEVICE_REMOVED), Err(Error::DeviceLost));
        let t = Duration::from_millis(5);
        assert_eq!(check_wait(status::TIMEOUT, t), Err(Error::Timeout(t)));
        assert_eq!(
            check(status::PENDING),
            Err(Error::NtStatus(status::PENDING))
        );
        assert_eq!(
            check(status::INVALID_PARAMETER),
            Err(Error::NtStatus(0xC000_000D_u32.cast_signed()))
        );
    }

    #[test]
    fn statuses_match_the_sdk() {
        // `ntstatus.h` spells the values with a cast to `NTSTATUS` (a
        // `LONG`); compared as unsigned bit patterns.
        let s = |v: i32| u64::from(v.cast_unsigned());
        let pairs = [
            ("(ULONG)STATUS_SUCCESS", s(status::SUCCESS)),
            ("(ULONG)STATUS_TIMEOUT", s(status::TIMEOUT)),
            ("(ULONG)STATUS_PENDING", s(status::PENDING)),
            ("(ULONG)STATUS_NO_MEMORY", s(status::NO_MEMORY)),
            (
                "(ULONG)STATUS_BUFFER_TOO_SMALL",
                s(status::BUFFER_TOO_SMALL),
            ),
            (
                "(ULONG)STATUS_INVALID_PARAMETER",
                s(status::INVALID_PARAMETER),
            ),
            ("(ULONG)STATUS_NOT_SUPPORTED", s(status::NOT_SUPPORTED)),
            ("(ULONG)STATUS_DEVICE_REMOVED", s(status::DEVICE_REMOVED)),
            (
                "(ULONG)STATUS_GRAPHICS_NO_VIDEO_MEMORY",
                s(status::GRAPHICS_NO_VIDEO_MEMORY),
            ),
        ];
        check_constants(&["windows.h", "ntstatus.h"], &pairs);
    }

    #[test]
    fn the_four_base_thunks_load() {
        // Every Windows this crate supports has a WDDM gdi32.dll.
        let k = kmt().expect("gdi32.dll with D3DKMT");
        assert!(k.query_video_memory_info.is_some(), "Windows 10 1607+");
    }
}
