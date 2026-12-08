//! Thin libc layer shared by the raw backends on Linux: owned file
//! descriptors, ioctl with errno mapping, RAII memory mappings.

use std::ffi::CString;

use crate::runtime::error::{Error, Result};
use crate::runtime::mem::View;

/// Linux `_IOC` request number.
pub(crate) const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> u64 {
    ((dir as u64) << 30) | ((size as u64) << 16) | ((ty as u64) << 8) | nr as u64
}
pub(crate) const IOC_WRITE: u32 = 1;
pub(crate) const IOC_READ: u32 = 2;

/// `_IOR(ty, nr, T)`.
pub(crate) const fn ior<T>(ty: u8, nr: u8) -> u64 {
    ioc(IOC_READ, ty, nr, size_of::<T>())
}

/// `_IOW(ty, nr, T)`.
pub(crate) const fn iow<T>(ty: u8, nr: u8) -> u64 {
    ioc(IOC_WRITE, ty, nr, size_of::<T>())
}

/// `_IOWR(ty, nr, T)`.
pub(crate) const fn iowr<T>(ty: u8, nr: u8) -> u64 {
    ioc(IOC_READ | IOC_WRITE, ty, nr, size_of::<T>())
}

/// `req` as libc's `ioctl` takes it: [`libc::Ioctl`] is `c_ulong` with
/// glibc (32 bits on a 32-bit target) and `c_int` with musl.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "an `_IOC` number has 32 bits (dir 2, size 14, type 8, nr 8): \
              nothing is lost, and musl's c_int takes the same bits"
)]
pub(crate) const fn ioctl_request(req: u64) -> libc::Ioctl {
    debug_assert!(req >> 32 == 0, "ioctl request wider than 32 bits");
    req as libc::Ioctl
}

pub(crate) fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// Owned file descriptor, closed on drop.
#[derive(Debug)]
pub(crate) struct Fd(pub(crate) i32);

impl Fd {
    pub(crate) fn open(path: &str) -> Result<Fd> {
        let c = CString::new(path).map_err(|_| Error::InvalidArgument(path.into()))?;
        // SAFETY: valid NUL-terminated path.
        let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            Err(Error::Os(errno()))
        } else {
            Ok(Fd(fd))
        }
    }

    /// `ioctl(fd, req, arg)`; see [`ioctl`].
    ///
    /// # Safety
    /// `arg` must be what the driver expects for `req` (size encoded in `req`
    /// or documented by the driver), valid for reads and writes.
    pub(crate) unsafe fn ioctl<T>(&self, req: u64, arg: *mut T) -> Result<()> {
        // SAFETY: forwarded to the caller.
        unsafe { ioctl(self.0, req, arg) }.map(drop)
    }
}

impl std::os::fd::AsRawFd for Fd {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.0
    }
}

/// `ioctl(fd, req, arg)` on any descriptor, returning the driver's value.
/// `EINTR`/`EAGAIN` are retried; `ENOTTY` (no such ioctl on this driver,
/// e.g. an older kernel) is [`Error::Unsupported`], other errors are
/// [`Error::Os`].
///
/// # Safety
/// `arg` must be what the driver expects for `req` (size encoded in `req`
/// or documented by the driver), valid for reads and writes.
pub(crate) unsafe fn ioctl<T>(fd: i32, req: u64, arg: *mut T) -> Result<i32> {
    loop {
        // SAFETY: forwarded to the caller.
        let r = unsafe { libc::ioctl(fd, ioctl_request(req), arg) };
        if r >= 0 {
            return Ok(r);
        }
        match errno() {
            libc::EINTR | libc::EAGAIN => {}
            libc::ENOTTY => {
                return Err(Error::Unsupported(format!(
                    "ioctl {req:#x}: not known to this driver"
                )));
            }
            e => return Err(Error::Os(e)),
        }
    }
}

impl Drop for Fd {
    fn drop(&mut self) {
        // SAFETY: we own the descriptor.
        unsafe { libc::close(self.0) };
    }
}

/// A memory mapping, unmapped on drop.
#[derive(Debug)]
pub(crate) struct Map(View);

impl core::ops::Deref for Map {
    type Target = View;
    fn deref(&self) -> &View {
        &self.0
    }
}

impl Map {
    /// `mmap(addr, len, prot, flags, fd, off)`. `addr` is a hint unless `flags` has `MAP_FIXED`.
    pub(crate) fn new(
        addr: usize,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        off: u64,
    ) -> Result<Map> {
        // The kernel takes the offset as unsigned: drivers put the mapping
        // type in its top bits (KFD's doorbells at `3 << 62`).
        #[allow(clippy::cast_possible_wrap, reason = "passed on bit for bit")]
        let off = off as libc::off_t;
        // SAFETY: plain mmap; MAP_FIXED callers own the target range.
        let p = unsafe { libc::mmap(addr as *mut _, len, prot, flags, fd, off) };
        if p == libc::MAP_FAILED {
            Err(Error::Os(errno()))
        } else {
            Ok(Map(View { ptr: p.cast(), len }))
        }
    }

    /// Leaks the mapping (the range stays mapped, e.g. when `MAP_FIXED` over a reservation).
    pub(crate) fn forget(self) {
        core::mem::forget(self);
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: we own the mapping.
        unsafe { libc::munmap(self.0.ptr.cast(), self.0.len) };
    }
}

pub(crate) const RW: i32 = libc::PROT_READ | libc::PROT_WRITE;
