//! The shared core of the raw paths: one [`Backend`](crate::runtime::Backend)
//! implementation, [`RawBackend`], over a small per-vendor [`Driver`].
//!
//! | Module | Contents |
//! |---|---|
//! | `driver` | the [`Driver`] trait, timelines and points, the work a driver runs |
//! | `backend` | [`RawBackend`]: tables, staging, order between timelines, fences |
//! | `table` | handle tables, checked ranges |
//! | `alloc` | first-fit allocator over an address range |
//! | `staging` | the staging pool and its sizes |
//! | `registry` | one open backend per device per process |
//! | `policy` | which kernel-driver versions open |
//! | `poll` | waiting on memory the device writes |
//! | `owned` | RAII while a device opens |
//! | `sim` | a simulated driver for the tests (feature `mock`) |

pub(crate) mod alloc;
pub(crate) mod backend;
pub(crate) mod driver;
pub(crate) mod owned;
pub(crate) mod policy;
pub(crate) mod poll;
pub(crate) mod registry;
#[cfg(any(test, feature = "mock"))]
pub(crate) mod sim;
pub(crate) mod staging;
pub(crate) mod table;
pub(crate) mod trace;

pub(crate) use backend::RawBackend;

/// `impl Backend for $t` by forwarding to its field `0`, a [`RawBackend`]:
/// the public backend types (`NvBackend`, ...) stay named types.
#[allow(unused_macros, reason = "used by the vendor backends")]
macro_rules! delegate_backend {
    ($t:ty) => {
        impl $crate::runtime::backend::Backend for $t {
            fn features(&self) -> &$crate::engine::FeatureSet {
                self.0.features()
            }
            fn pci_address(&self) -> Option<$crate::pci::PciAddress> {
                self.0.pci_address()
            }
            fn alloc(&self, bytes: usize) -> $crate::Result<$crate::runtime::BufId> {
                self.0.alloc(bytes)
            }
            fn free(&self, id: $crate::runtime::BufId) {
                self.0.free(id);
            }
            fn upload(
                &self,
                id: $crate::runtime::BufId,
                offset: usize,
                src: &[u8],
            ) -> $crate::Result<$crate::runtime::Fence> {
                self.0.upload(id, offset, src)
            }
            fn download(
                &self,
                id: $crate::runtime::BufId,
                offset: usize,
                len: usize,
            ) -> $crate::Result<$crate::runtime::Fence> {
                self.0.download(id, offset, len)
            }
            fn take_download(
                &self,
                fence: $crate::runtime::Fence,
                dst: &mut [u8],
            ) -> $crate::Result<()> {
                self.0.take_download(fence, dst)
            }
            fn supports(&self, key: &$crate::runtime::KernelKey) -> bool {
                self.0.supports(key)
            }
            fn load_kernel(
                &self,
                key: &$crate::runtime::KernelKey,
            ) -> $crate::Result<$crate::runtime::KernelId> {
                self.0.load_kernel(key)
            }
            fn dispatch(
                &self,
                kernel: $crate::runtime::KernelId,
                args: &[$crate::runtime::Arg],
            ) -> $crate::Result<$crate::runtime::Fence> {
                self.0.dispatch(kernel, args)
            }
            fn dispatch_batch(
                &self,
                cmds: &[($crate::runtime::KernelId, &[$crate::runtime::Arg])],
            ) -> $crate::Result<$crate::runtime::Fence> {
                self.0.dispatch_batch(cmds)
            }
            fn wait(
                &self,
                fence: $crate::runtime::Fence,
                timeout: std::time::Duration,
            ) -> $crate::Result<()> {
                self.0.wait(fence, timeout)
            }
            fn elapsed(&self, fence: $crate::runtime::Fence) -> Option<std::time::Duration> {
                self.0.elapsed(fence)
            }
            #[cfg(target_os = "linux")]
            fn export_dmabuf(
                &self,
                id: $crate::runtime::BufId,
            ) -> $crate::Result<std::os::fd::OwnedFd> {
                self.0.export_dmabuf(id)
            }
            #[cfg(target_os = "linux")]
            fn import_dmabuf(
                &self,
                fd: std::os::fd::BorrowedFd<'_>,
                bytes: usize,
            ) -> $crate::Result<$crate::runtime::BufId> {
                self.0.import_dmabuf(fd, bytes)
            }
            #[cfg(target_os = "linux")]
            fn export_sync_file(
                &self,
                fence: $crate::runtime::Fence,
            ) -> Option<std::os::fd::OwnedFd> {
                self.0.export_sync_file(fence)
            }
        }
    };
}
#[allow(unused_imports, reason = "used by the vendor backends")]
pub(crate) use delegate_backend;
