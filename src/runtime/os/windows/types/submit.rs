//! Running work: contexts (`CreateContextVirtual`, `DestroyContext`),
//! hardware queues (`CreateHwQueue`, `DestroyHwQueue`) and submission
//! (`SubmitCommand` to a context, `SubmitCommandToHwQueue` to a queue).
//!
//! A context sits on one engine (node). With hardware scheduling a context
//! gets hardware queues, each with its own progress fence; otherwise work
//! goes to the context and fences are signalled from the GPU.

use core::ffi::c_void;

use super::{GpuVa, Handle};

/// `D3DKMT_CLIENTHINT`: which API a context serves (for the driver's
/// telemetry and policies).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClientHint {
    Unknown = 0,
    OpenGl = 1,
    OpenCl = 3,
    Vulkan = 4,
    Cuda = 5,
    Dx12 = 12,
    OneApiLevelZero = 19,
}

impl ClientHint {
    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// `D3DKMT_CREATECONTEXTVIRTUAL`: a context on one engine of a device.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct CreateContextVirtual {
    pub(crate) device: Handle,
    /// `NodeOrdinal`: the engine.
    pub(crate) node: u32,
    /// `EngineAffinity`: physical adapters, a bit each (0: the first).
    pub(crate) engine_affinity: u32,
    /// `D3DDDI_CREATECONTEXTFLAGS`, [`context_flags`] bits.
    pub(crate) flags: u32,
    /// `pPrivateDriverData`: the context's driver data (vendor format).
    pub(crate) driver_data: *mut c_void,
    pub(crate) driver_data_size: u32,
    /// `ClientHint`, a [`ClientHint`].
    pub(crate) client_hint: u32,
    /// `hContext`, out.
    pub(crate) context: Handle,
}

/// Bits of `D3DDDI_CREATECONTEXTFLAGS`.
pub(crate) mod context_flags {
    pub(crate) const NULL_RENDERING: u32 = 1 << 0;
    pub(crate) const INITIAL_DATA: u32 = 1 << 1;
    pub(crate) const DISABLE_GPU_TIMEOUT: u32 = 1 << 2;
    pub(crate) const SYNCHRONIZATION_ONLY: u32 = 1 << 3;
    /// The context gets hardware queues ([`CreateHwQueue`](super::CreateHwQueue)).
    pub(crate) const HW_QUEUE_SUPPORTED: u32 = 1 << 4;
    pub(crate) const NO_KMD_ACCESS: u32 = 1 << 5;
}

/// `D3DKMT_DESTROYCONTEXT`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct DestroyContext {
    pub(crate) context: Handle,
}

/// `D3DKMT_CREATEHWQUEUE`: a hardware queue of a context.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct CreateHwQueue {
    /// `hHwContext`.
    pub(crate) context: Handle,
    /// `D3DDDI_CREATEHWQUEUEFLAGS`, [`hw_queue_flags`] bits.
    pub(crate) flags: u32,
    pub(crate) driver_data_size: u32,
    pub(crate) driver_data: *mut c_void,
    /// `hHwQueue`, out.
    pub(crate) queue: Handle,
    /// `hHwQueueProgressFence`, out: a monitored fence the queue advances.
    pub(crate) progress_fence: Handle,
    /// `HwQueueProgressFenceCPUVirtualAddress`, out.
    pub(crate) progress_cpu_va: *mut c_void,
    /// `HwQueueProgressFenceGPUVirtualAddress`, out.
    pub(crate) progress_gpu_va: GpuVa,
}

/// Bits of `D3DDDI_CREATEHWQUEUEFLAGS`.
pub(crate) mod hw_queue_flags {
    pub(crate) const DISABLE_GPU_TIMEOUT: u32 = 1 << 0;
    pub(crate) const NO_BROADCAST_SIGNAL: u32 = 1 << 1;
    pub(crate) const NO_BROADCAST_WAIT: u32 = 1 << 2;
    pub(crate) const NO_KMD_ACCESS: u32 = 1 << 3;
    pub(crate) const USER_MODE_SUBMISSION: u32 = 1 << 4;
}

/// `D3DKMT_DESTROYHWQUEUE`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct DestroyHwQueue {
    pub(crate) queue: Handle,
}

/// `D3DKMT_SUBMITCOMMANDTOHWQUEUE`: a command buffer to a hardware queue.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct SubmitToHwQueue {
    pub(crate) queue: Handle,
    /// `HwQueueProgressFenceId`: the progress fence value when done.
    pub(crate) progress: u64,
    /// `CommandBuffer`: its GPU VA.
    pub(crate) commands: GpuVa,
    /// `CommandLength`, in bytes.
    pub(crate) length: u32,
    pub(crate) driver_data_size: u32,
    pub(crate) driver_data: *mut c_void,
    /// `NumPrimaries` (displays only).
    pub(crate) primaries_count: u32,
    /// `WrittenPrimaries`.
    pub(crate) primaries: *const Handle,
}

/// `D3DDDI_MAX_BROADCAST_CONTEXT`.
pub(crate) const MAX_BROADCAST_CONTEXT: usize = 64;
/// `D3DDDI_MAX_WRITTEN_PRIMARIES`.
pub(crate) const MAX_WRITTEN_PRIMARIES: usize = 16;

/// `D3DKMT_SUBMITCOMMAND`: a command buffer to contexts without hardware
/// queues.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct SubmitCommand {
    /// `Commands`: the command buffer's GPU VA.
    pub(crate) commands: GpuVa,
    /// `CommandLength`, in bytes.
    pub(crate) length: u32,
    /// `D3DKMT_SUBMITCOMMANDFLAGS`, [`submit_flags`] bits.
    pub(crate) flags: u32,
    pub(crate) present_history_token: u64,
    /// `BroadcastContextCount`: how many of `contexts` are used.
    pub(crate) context_count: u32,
    /// `BroadcastContext`.
    pub(crate) contexts: [Handle; MAX_BROADCAST_CONTEXT],
    pub(crate) driver_data: *mut c_void,
    pub(crate) driver_data_size: u32,
    pub(crate) primaries_count: u32,
    pub(crate) primaries: [Handle; MAX_WRITTEN_PRIMARIES],
    /// `NumHistoryBuffers` (reserved, 0).
    pub(crate) history_buffers_count: u32,
    /// `HistoryBufferArray` (reserved, null).
    pub(crate) history_buffers: *const Handle,
}

/// Bits of `D3DKMT_SUBMITCOMMANDFLAGS`.
pub(crate) mod submit_flags {
    pub(crate) const NULL_RENDERING: u32 = 1 << 0;
    pub(crate) const PRESENT_REDIRECTED: u32 = 1 << 1;
    pub(crate) const NO_KMD_ACCESS: u32 = 1 << 2;
}

const _: () = {
    let w64 = cfg!(target_pointer_width = "64");
    assert!(size_of::<CreateContextVirtual>() == if w64 { 40 } else { 32 });
    assert!(size_of::<DestroyContext>() == 4);
    assert!(size_of::<CreateHwQueue>() == if w64 { 48 } else { 40 });
    assert!(size_of::<DestroyHwQueue>() == 4);
    assert!(size_of::<SubmitToHwQueue>() == if w64 { 56 } else { 48 });
    assert!(size_of::<SubmitCommand>() == if w64 { 384 } else { 368 });
};

#[cfg(test)]
mod tests {
    use super::super::HEADERS;
    use super::*;
    use crate::runtime::os::abi::{abi_bits, abi_check, check_constants};

    #[test]
    fn context_and_queue_structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_CREATECONTEXTVIRTUAL" => CreateContextVirtual {
                device = "hDevice",
                node = "NodeOrdinal",
                engine_affinity = "EngineAffinity",
                flags = "Flags",
                driver_data = "pPrivateDriverData",
                driver_data_size = "PrivateDriverDataSize",
                client_hint = "ClientHint",
                context = "hContext",
            },
            "D3DKMT_DESTROYCONTEXT" => DestroyContext { context = "hContext" },
            "D3DKMT_CREATEHWQUEUE" => CreateHwQueue {
                context = "hHwContext",
                flags = "Flags",
                driver_data_size = "PrivateDriverDataSize",
                driver_data = "pPrivateDriverData",
                queue = "hHwQueue",
                progress_fence = "hHwQueueProgressFence",
                progress_cpu_va = "HwQueueProgressFenceCPUVirtualAddress",
                progress_gpu_va = "HwQueueProgressFenceGPUVirtualAddress",
            },
            "D3DKMT_DESTROYHWQUEUE" => DestroyHwQueue { queue = "hHwQueue" },
        );
    }

    #[test]
    fn submit_structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_SUBMITCOMMANDTOHWQUEUE" => SubmitToHwQueue {
                queue = "hHwQueue",
                progress = "HwQueueProgressFenceId",
                commands = "CommandBuffer",
                length = "CommandLength",
                driver_data_size = "PrivateDriverDataSize",
                driver_data = "pPrivateDriverData",
                primaries_count = "NumPrimaries",
                primaries = "WrittenPrimaries",
            },
            "D3DKMT_SUBMITCOMMAND" => SubmitCommand {
                commands = "Commands",
                length = "CommandLength",
                flags = "Flags",
                present_history_token = "PresentHistoryToken",
                context_count = "BroadcastContextCount",
                contexts = "BroadcastContext",
                driver_data = "pPrivateDriverData",
                driver_data_size = "PrivateDriverDataSize",
                primaries_count = "NumPrimaries",
                primaries = "WrittenPrimaries",
                history_buffers_count = "NumHistoryBuffers",
                history_buffers = "HistoryBufferArray",
            },
        );
    }

    #[test]
    fn enum_values_match_the_sdk() {
        let h = |v: ClientHint| u64::from(v.raw());
        let pairs = [
            ("D3DKMT_CLIENTHINT_UNKNOWN", h(ClientHint::Unknown)),
            ("D3DKMT_CLIENTHINT_OPENGL", h(ClientHint::OpenGl)),
            ("D3DKMT_CLIENTHINT_OPENCL", h(ClientHint::OpenCl)),
            ("D3DKMT_CLIENTHINT_VULKAN", h(ClientHint::Vulkan)),
            ("D3DKMT_CLIENTHINT_CUDA", h(ClientHint::Cuda)),
            ("D3DKMT_CLIENTHINT_DX12", h(ClientHint::Dx12)),
            (
                "D3DKMT_CLIENTHINT_ONEAPI_LEVEL0",
                h(ClientHint::OneApiLevelZero),
            ),
            ("D3DDDI_MAX_BROADCAST_CONTEXT", MAX_BROADCAST_CONTEXT as u64),
            ("D3DDDI_MAX_WRITTEN_PRIMARIES", MAX_WRITTEN_PRIMARIES as u64),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn bit_fields_match_the_sdk() {
        use context_flags as c;
        use hw_queue_flags as q;
        abi_bits!(["windows.h", "d3dkmthk.h"];
            "D3DDDI_CREATECONTEXTFLAGS" => {
                NullRendering = c::NULL_RENDERING,
                InitialData = c::INITIAL_DATA,
                DisableGpuTimeout = c::DISABLE_GPU_TIMEOUT,
                SynchronizationOnly = c::SYNCHRONIZATION_ONLY,
                HwQueueSupported = c::HW_QUEUE_SUPPORTED,
                NoKmdAccess = c::NO_KMD_ACCESS,
            },
            "D3DDDI_CREATEHWQUEUEFLAGS" => {
                DisableGpuTimeout = q::DISABLE_GPU_TIMEOUT,
                NoBroadcastSignal = q::NO_BROADCAST_SIGNAL,
                NoBroadcastWait = q::NO_BROADCAST_WAIT,
                NoKmdAccess = q::NO_KMD_ACCESS,
                UserModeSubmission = q::USER_MODE_SUBMISSION,
            },
            "D3DKMT_SUBMITCOMMANDFLAGS" => {
                NullRendering = submit_flags::NULL_RENDERING,
                PresentRedirected = submit_flags::PRESENT_REDIRECTED,
                NoKmdAccess = submit_flags::NO_KMD_ACCESS,
            },
        );
    }
}
