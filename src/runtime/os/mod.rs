//! The OS layer of the raw backends. Linux: file descriptors, ioctl and
//! mmap (`linux`), the DRM core UAPI (`drm`). Windows: the vendor-neutral
//! WDDM thunks (`D3DKMT*`) in [`windows`]. The mapped memory itself is
//! [`View`](super::mem::View) on both.

#[cfg(test)]
pub(crate) mod abi;
#[cfg(target_os = "linux")]
pub(crate) mod drm;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(windows)]
pub(crate) mod windows;

#[cfg(target_os = "linux")]
pub(crate) use linux::*;
