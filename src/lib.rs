//! # numerobis
//!
//! Raw accelerator computing on the matrix engines of GPUs, NPUs and
//! accelerator cards, with the number formats of [`miraculix::formats`].
//!
//! Data lives on the device. The only ways in and out are
//! [`Stream::upload`] / [`Stream::upload_packed`] and [`Stream::download`].
//!
//! ## Layout (like miraculix: one module per target, shared API on top)
//!
//! | Module | Contents |
//! |---|---|
//! | [`elem`] | element types, split into `float`, `int`, `block` |
//! | [`ops`] | the API, one module per calculation kind (`convert`, `quantize`, `int`, `gemm`, `reduce`, `act`, `conv`, `resize`) |
//! | [`matrix`] | the matrix engines in one model: Intel XMX, NVIDIA Tensor Cores, AMD Matrix Cores / AI Accelerators, Tenstorrent Tensix; their instructions and how a GEMM reaches one |
#![cfg_attr(
    target_os = "linux",
    doc = "| [`dmabuf`] | `HostDmabuf`, PRIME helpers: zero-copy sharing with Vulkan/KMS/V4L2 |",
    doc = "| [`sync`] | `SyncFile` / `Timeline`: fences shared with Vulkan semaphores |"
)]
#![cfg_attr(
    not(target_os = "linux"),
    doc = "| `dmabuf` | Linux only: `HostDmabuf`, PRIME helpers, zero-copy sharing with Vulkan/KMS/V4L2 |",
    doc = "| `sync` | Linux only: `SyncFile` / `Timeline`, fences shared with Vulkan semaphores |"
)]
#![cfg_attr(
    windows,
    doc = "| [`wddm`] | WDDM adapters as the graphics kernel lists them: LUID, PCI ids, driver, HAGS, budgets, engines |"
)]
#![cfg_attr(
    not(windows),
    doc = "| `wddm` | Windows only: WDDM adapters as the graphics kernel lists them |"
)]
//! | [`runtime`] | `Backend` trait, `Device`, `Stream`, `DeviceBuffer`, `CommandList`, `Exactness`, dma-buf, errors |
//! | [`auto_up`], [`auto_down`], [`tiers`] | tier selection over the vendor ladders |
//! | [`intel`], [`amd`], [`nvidia`], [`tt`], [`v3d`] | one module per GPU / card vendor |
//! | [`npu`] | `accel` subsystem base plus one module per NPU |
//! | [`loader`] | kernel binary containers (ELF) |
//! | [`pci`] | which GPU a PCI vendor/device id is, its driver version, and [`pci::bar`]: PCIe link, BAR aperture, resizable BAR (sysfs / cfgmgr32) |
//! | [`platform`] | per OS: tested, untested or unavailable |
#![cfg_attr(
    feature = "vulkan",
    doc = "| [`vulkan`] | feature `vulkan`: Vulkan versions, feature bits per version, and a waterfall picking each capability's best route: no bindings, the host calls Vulkan |"
)]
#![cfg_attr(
    not(feature = "vulkan"),
    doc = "| `vulkan` | feature `vulkan`: Vulkan versions, feature bits, the capability waterfall |"
)]
#![cfg_attr(
    feature = "gl",
    doc = "| [`gl`] | feature `gl`: OpenGL and OpenGL ES version and renderer strings, the capability waterfall; no bindings |"
)]
#![cfg_attr(
    not(feature = "gl"),
    doc = "| `gl` | feature `gl`: OpenGL and OpenGL ES strings and capabilities |"
)]
#![cfg_attr(
    feature = "directx",
    doc = "| [`directx`] | feature `directx`: Direct3D 8 to 12, legacy (8, 9: caps bits) and modern (10 to 12: feature levels, `CheckFeatureSupport`) kept apart; no bindings either |"
)]
#![cfg_attr(
    not(feature = "directx"),
    doc = "| `directx` | feature `directx`: Direct3D 8 to 12 capabilities, legacy and modern apart |"
)]
#![cfg_attr(
    feature = "cuda",
    doc = "| [`cuda`] | feature `cuda`: the CUDA driver (loaded at run time), its devices with compute capability, LUID and PCI location, matched with WDDM, Vulkan and the PCI scan; on 64-bit builds the `cuda` comfort backend (`CudaBackend`, in `Device::all`) |"
)]
#![cfg_attr(
    not(feature = "cuda"),
    doc = "| `cuda` | feature `cuda`: CUDA driver detection, matched with WDDM, Vulkan and the PCI scan, and the `cuda` comfort backend |"
)]
//! | `mock` | host oracle backend (feature `mock`) |
//!
//! ```
//! use numerobis::{Choice, Device, GemmShape, Overflow, elem::*, ops};
//!
//! let dev = Device::mock();
//! let mut s = dev.stream();
//! let a = s.upload::<F32>(&[1.0, 2.0, 3.0, 4.0])?; // 2x2
//! let b = s.upload::<F32>(&[1.0, 0.0, 0.0, 1.0])?; // 2x2, stored NxK
//! let mut a8 = s.alloc::<E4M3Fn>(4)?;
//! let mut b8 = s.alloc::<E4M3Fn>(4)?;
//! ops::convert(&mut s, Choice::Up, &a, &mut a8, Overflow::Saturate)?.wait()?;
//! ops::convert(&mut s, Choice::Up, &b, &mut b8, Overflow::Saturate)?.wait()?;
//! let mut c = s.alloc::<F32>(4)?;
//! ops::gemm(&mut s, Choice::Up, GemmShape::new(2, 2, 2), 1.0, &a8, &b8, 0.0, &mut c)?.wait()?;
//! assert_eq!(s.download(&c)?.wait()?.to_vec(), [1.0, 2.0, 3.0, 4.0]);
//! # Ok::<(), numerobis::Error>(())
//! ```

#![deny(unsafe_op_in_unsafe_fn)]

#[macro_use]
pub mod elem;

pub mod auto_down;
pub mod auto_up;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "directx")]
pub mod directx;
pub mod engine;
#[cfg(feature = "gl")]
pub mod gl;
pub mod loader;
pub mod matrix;
#[cfg(feature = "mock")]
pub mod mock;
pub mod ops;
pub mod pci;
pub mod platform;
pub mod ram;
pub mod runtime;
pub mod soc;
pub mod tiers;
#[cfg(feature = "vulkan")]
pub mod vulkan;

// Vendors.
pub mod amd;
pub mod intel;
pub mod npu;
pub mod nvidia;
pub mod tt;
pub mod v3d;

/// The colour descriptions `vulkan` and `directx` speak in, at the
/// version they were built with.
#[cfg(any(feature = "vulkan", feature = "directx"))]
pub use keinbonus;

pub use engine::{Access, DeviceClass, Engine, FeatureSet};
pub use miraculix::formats::Overflow;
pub use ops::{Choice, GemmShape};
#[cfg(windows)]
pub use runtime::wddm;
pub use runtime::{
    Bind, CommandList, DEFAULT_TIMEOUT, Device, DeviceBuffer, Error, Exactness, HostCopy, Pending,
    Placement, Result, Stream,
};
#[cfg(target_os = "linux")]
pub use runtime::{dmabuf, sync};
pub use tiers::Tier;
