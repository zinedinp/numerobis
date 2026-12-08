//! The `D3DKMT_*` and `D3DDDI_*` structs and constants the thunks in
//! [`super::kmt`] take, written by hand from Microsoft's documentation of
//! `d3dkmthk.h` and `d3dukmdt.h` (learn.microsoft.com,
//! `windows-hardware/drivers/ddi`). The SDK headers only check them: each
//! file's tests compare sizes, alignments, offsets, enum values and
//! bit-field positions for the target the tests run on, and `const`
//! asserts pin the sizes for both pointer widths.
//!
//! One file per area:
//!
//! - [`adapter`]: listing and opening adapters, `QueryAdapterInfo` and its
//!   payloads, memory budgets;
//! - [`device`]: devices, paging queues, escapes;
//! - [`memory`]: allocations, CPU locks, GPU virtual addresses, residency;
//! - [`sync`]: synchronization objects (monitored fences), signal and wait;
//! - [`submit`]: contexts, hardware queues, command submission.
//!
//! Rust fields have Rust names; the tests name the C field each stands for.
//! Values the kernel reads are Rust enums (`.raw()` puts them in a struct);
//! fields stay plain integers, since the kernel may write any value back.
//! Bit-fields are `u32`/`u64` masks in a module per C type.

pub(crate) mod adapter;
pub(crate) mod device;
pub(crate) mod memory;
pub(crate) mod submit;
pub(crate) mod sync;

pub(crate) use adapter::*;
pub(crate) use device::*;
pub(crate) use memory::*;
pub(crate) use submit::*;
pub(crate) use sync::*;

/// `D3DKMT_HANDLE`: a kernel-mode handle (adapter, device, allocation, …).
pub(crate) type Handle = u32;

/// `D3DGPU_VIRTUAL_ADDRESS`, also `D3DGPU_SIZE_T`.
pub(crate) type GpuVa = u64;

/// The headers every test here includes.
#[cfg(test)]
pub(crate) const HEADERS: [&str; 2] = ["windows.h", "d3dkmthk.h"];

/// # Safety
///
/// Plain data: every bit pattern is a valid value, and nothing in it points
/// anywhere, so the kernel may fill it with whatever the query returns.
pub(crate) unsafe trait Plain: Sized {}

// SAFETY: integers.
unsafe impl Plain for u32 {}
// SAFETY: integers.
unsafe impl Plain for u64 {}

/// `LUID`: the locally unique id of an adapter, the key DXGI, Vulkan
/// (`deviceLUID`) and D3DKMT share.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct Luid {
    /// `LowPart`.
    pub(crate) low: u32,
    /// `HighPart`.
    pub(crate) high: i32,
}

impl Luid {
    /// The 64-bit value (`HighPart` on top), as DXGI and the registry show it.
    pub(crate) fn to_u64(self) -> u64 {
        (u64::from(self.high.cast_unsigned()) << 32) | u64::from(self.low)
    }

    pub(crate) fn from_u64(v: u64) -> Luid {
        #[allow(clippy::cast_possible_truncation, reason = "the halves")]
        Luid {
            low: v as u32,
            high: ((v >> 32) as u32).cast_signed(),
        }
    }

    /// Vulkan's `deviceLUID` (`VK_LUID_SIZE` bytes, the struct in memory).
    pub(crate) fn from_bytes(b: [u8; 8]) -> Luid {
        Luid::from_u64(u64::from_le_bytes(b))
    }
}

/// `size_of::<T>()` as the `UINT` the structs carry; the types here are
/// all far below 4 GiB.
pub(crate) fn size_u32<T>() -> u32 {
    u32::try_from(size_of::<T>()).expect("a D3DKMT struct under 4 GiB")
}

const _: () = assert!(size_of::<Luid>() == 8);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::os::abi::{abi_check, check_constants};

    #[test]
    fn common_types_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "LUID" => Luid { low = "LowPart", high = "HighPart" },
        );
        check_constants(
            &HEADERS,
            &[
                ("sizeof(D3DKMT_HANDLE)", 4),
                ("sizeof(D3DGPU_VIRTUAL_ADDRESS)", 8),
                ("sizeof(D3DGPU_SIZE_T)", 8),
            ],
        );
    }

    #[test]
    fn luids_round_trip_through_every_form() {
        let l = Luid {
            low: 0x0001_2345,
            high: -2,
        };
        assert_eq!(l.to_u64(), 0xFFFF_FFFE_0001_2345);
        assert_eq!(Luid::from_u64(l.to_u64()), l);
        assert_eq!(Luid::from_bytes(l.to_u64().to_le_bytes()), l);
    }
}
