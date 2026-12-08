//! The OS layer of the raw backends. Linux: file descriptors, ioctl and
//! mmap ([`linux`]), the DRM core UAPI ([`drm`]). The mapped memory itself
//! is [`View`](super::mem::View).

#[cfg(test)]
pub(crate) mod abi;
pub(crate) mod drm;
mod linux;

pub(crate) use linux::*;
