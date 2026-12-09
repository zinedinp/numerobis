//! The shared Emulated kernels (`kernels/bin/nvidia`) as a CUDA module:
//! the cubin for the device's compute capability, else the PTX, which the
//! driver compiles for it.

use core::ptr;
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex, PoisonError};

use super::calls::{Handle, status};
use super::context::{Context, check};
use super::device::ComputeCapability;
use crate::runtime::error::{Error, Result};
use crate::runtime::raw::driver::Word;

static SM75: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_75-emulated.cubin");
static SM80: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_80-emulated.cubin");
static SM89: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_89-emulated.cubin");
static SM90: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_90-emulated.cubin");
static SM100: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_100-emulated.cubin");
static SM120: &[u8] = include_bytes!("../../kernels/bin/nvidia/sm_120-emulated.cubin");
static PTX: &[u8] = include_bytes!("../../kernels/bin/nvidia/compute_75-emulated.ptx");

/// The cubins by the capability they were built for.
const CUBINS: [(u32, u32, &[u8]); 6] = [
    (7, 5, SM75),
    (8, 0, SM80),
    (8, 9, SM89),
    (9, 0, SM90),
    (10, 0, SM100),
    (12, 0, SM120),
];

/// Lowest capability the PTX targets.
const PTX_FROM: (u32, u32) = (7, 5);

/// What a module is loaded from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Image {
    /// Machine code for `sm_<major><minor>`.
    Cubin(u32, u32),
    /// PTX, compiled by the driver.
    Ptx,
}

impl Image {
    /// A cubin runs on its own major version from its minor up; the
    /// newest one that does wins. Without one, PTX from 7.5 on.
    pub(crate) fn for_device(cc: ComputeCapability) -> Option<Image> {
        CUBINS
            .iter()
            .filter(|&&(major, minor, _)| major == cc.major && minor <= cc.minor)
            .max_by_key(|&&(_, minor, _)| minor)
            .map(|&(major, minor, _)| Image::Cubin(major, minor))
            .or_else(|| ((cc.major, cc.minor) >= PTX_FROM).then_some(Image::Ptx))
    }

    /// The bytes `cuModuleLoadData` takes, 8-byte aligned (an ELF image)
    /// and, for PTX, ending in NUL.
    fn data(self) -> Vec<u64> {
        let bytes = match self {
            Image::Cubin(major, minor) => CUBINS
                .iter()
                .find(|c| (c.0, c.1) == (major, minor))
                .map_or(&[][..], |c| c.2),
            Image::Ptx => PTX,
        };
        let mut words = vec![0u64; bytes.len() / 8 + 1];
        for (w, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            *w = u64::from_ne_bytes(b);
        }
        words
    }
}

/// One entry point and the sizes of its parameters, where the driver
/// tells them (`cuFuncGetParamInfo`, CUDA 12.4).
#[derive(Debug, Clone)]
pub(crate) struct Function {
    pub(crate) handle: Handle,
    params: Option<Vec<usize>>,
}

// SAFETY: a `CUfunction` is usable from any thread of its context.
unsafe impl Send for Function {}

impl Function {
    /// Do `words` fit the parameters: one each, eight bytes for a buffer's
    /// address, four for a 32-bit value?
    pub(crate) fn takes(&self, symbol: &str, words: &[Word]) -> Result<()> {
        let Some(sizes) = &self.params else {
            return Ok(());
        };
        let fits = sizes.len() == words.len()
            && sizes.iter().zip(words).all(|(&s, w)| match w {
                Word::Buf { .. } => s == 8,
                Word::B32(_) => s == 4,
            });
        if fits {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "{symbol}: arguments {words:?} for parameters of {sizes:?} bytes"
            )))
        }
    }
}

/// A loaded module and the entry points asked for so far.
#[derive(Debug)]
pub(crate) struct Module {
    ctx: Arc<Context>,
    handle: Handle,
    functions: Mutex<HashMap<String, Option<Function>>>,
}

// SAFETY: a `CUmodule` is usable from any thread of its context; the
// cache is behind its lock.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    /// Loads `image` into the context.
    ///
    /// # Errors
    ///
    /// [`Error::BadBinary`] when the driver refuses the image; a lost
    /// context as [`check`] maps it.
    pub(crate) fn load(ctx: Arc<Context>, image: Image) -> Result<Module> {
        let data = image.data();
        ctx.enter()?;
        let mut handle = ptr::null_mut();
        // SAFETY: an out pointer to a local; `data` is an aligned cubin or
        // NUL-terminated PTX that outlives the call.
        let r = unsafe { (ctx.run().module_load_data)(&raw mut handle, data.as_ptr().cast()) };
        check(r).map_err(|e| match e {
            Error::Cuda(r) => Error::BadBinary(format!("{image:?} kernels: CUresult {r}")),
            e => e,
        })?;
        Ok(Module {
            ctx,
            handle,
            functions: Mutex::new(HashMap::new()),
        })
    }

    /// The entry point `symbol`, `None` when the module has none.
    ///
    /// # Errors
    ///
    /// Failing calls other than "not found", as [`check`] maps them.
    pub(crate) fn function(&self, symbol: &str) -> Result<Option<Function>> {
        let mut cache = self
            .functions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(f) = cache.get(symbol) {
            return Ok(f.clone());
        }
        let f = self.find(symbol)?;
        cache.insert(symbol.to_owned(), f.clone());
        Ok(f)
    }

    fn find(&self, symbol: &str) -> Result<Option<Function>> {
        let Ok(name) = CString::new(symbol) else {
            return Ok(None);
        };
        self.ctx.enter()?;
        let mut handle = ptr::null_mut();
        // SAFETY: an out pointer to a local, a loaded module, a C string.
        match unsafe {
            (self.ctx.run().module_get_function)(&raw mut handle, self.handle, name.as_ptr())
        } {
            status::NOT_FOUND => Ok(None),
            r => check(r).map(|()| {
                Some(Function {
                    handle,
                    params: self.params(handle),
                })
            }),
        }
    }

    /// Parameter sizes, from `cuFuncGetParamInfo` until it says there
    /// are no more.
    fn params(&self, f: Handle) -> Option<Vec<usize>> {
        let info = self.ctx.run().func_get_param_info?;
        let mut sizes = Vec::new();
        loop {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: a function of this module, out pointers to locals.
            let r = unsafe { info(f, sizes.len(), &raw mut offset, &raw mut size) };
            if r != 0 {
                return Some(sizes);
            }
            sizes.push(size);
        }
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if self.ctx.enter().is_ok() {
            // SAFETY: loaded in `load`, unloaded once.
            unsafe { (self.ctx.run().module_unload)(self.handle) };
        }
    }
}

/// The kernel names in the PTX (`.entry` lines), for the tests.
#[cfg(test)]
pub(crate) fn ptx_entries() -> Vec<&'static str> {
    core::str::from_utf8(PTX)
        .unwrap_or("")
        .lines()
        .filter_map(|l| l.split(".entry").nth(1))
        .map(|rest| rest.trim().trim_end_matches('(').trim())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_get_the_newest_cubin_of_their_major_else_ptx() {
        let cc = ComputeCapability::new;
        assert_eq!(Image::for_device(cc(7, 5)), Some(Image::Cubin(7, 5)));
        assert_eq!(Image::for_device(cc(8, 6)), Some(Image::Cubin(8, 0)));
        assert_eq!(Image::for_device(cc(8, 9)), Some(Image::Cubin(8, 9)));
        assert_eq!(Image::for_device(cc(10, 3)), Some(Image::Cubin(10, 0)));
        assert_eq!(Image::for_device(cc(12, 1)), Some(Image::Cubin(12, 0)));
        assert_eq!(Image::for_device(cc(11, 0)), Some(Image::Ptx));
        assert_eq!(Image::for_device(cc(7, 0)), None);
        assert_eq!(Image::for_device(cc(6, 1)), None);
    }

    #[test]
    fn images_are_aligned_and_ptx_ends_in_nul() {
        let ptx = Image::Ptx.data();
        assert_eq!(ptx.len(), PTX.len() / 8 + 1);
        let bytes: Vec<u8> = ptx.iter().flat_map(|w| w.to_ne_bytes()).collect();
        assert_eq!(&bytes[..PTX.len()], PTX);
        assert_eq!(bytes[PTX.len()], 0);
        assert!(Image::Cubin(7, 5).data().len() * 8 > SM75.len());
        assert!(ptx_entries().len() >= 10, "{:?}", ptx_entries());
    }

    #[test]
    fn functions_check_their_arguments() {
        let f = Function {
            handle: ptr::null_mut(),
            params: Some(vec![8, 4]),
        };
        let buf = Word::Buf { addr: 0, bytes: 4 };
        assert_eq!(f.takes("k", &[buf, Word::B32(1)]), Ok(()));
        assert!(f.takes("k", &[buf]).is_err());
        assert!(f.takes("k", &[Word::B32(1), buf]).is_err());
        let unknown = Function {
            handle: ptr::null_mut(),
            params: None,
        };
        assert_eq!(unknown.takes("k", &[buf]), Ok(()));
    }
}
