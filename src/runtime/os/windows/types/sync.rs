//! Synchronization objects: `CreateSynchronizationObject2` (here for the
//! monitored fence), `DestroySynchronizationObject`, and signal and wait
//! from the CPU and from a GPU context.
//!
//! A monitored fence is a `u64` the GPU writes and the CPU reads at
//! `cpu_va`; signals raise it, waits block until it reaches a value.

use core::ffi::c_void;

use super::{GpuVa, Handle};

/// `D3DDDI_SYNCHRONIZATIONOBJECT_TYPE`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SyncObjectType {
    Mutex = 1,
    Semaphore = 2,
    Fence = 3,
    CpuNotification = 4,
    /// A 64-bit fence value the CPU can read directly.
    MonitoredFence = 5,
    PeriodicMonitoredFence = 6,
}

impl SyncObjectType {
    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// The `MonitoredFence` member of the info union.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct MonitoredFenceInfo {
    /// `InitialFenceValue`.
    pub(crate) initial: u64,
    /// `FenceValueCPUVirtualAddress`, out: the value, read-only for the CPU.
    pub(crate) cpu_va: *mut c_void,
    /// `FenceValueGPUVirtualAddress`, out: where a GPU writes it.
    pub(crate) gpu_va: GpuVa,
    /// `EngineAffinity`.
    pub(crate) engine_affinity: u32,
}

/// The type-dependent union of `D3DDDI_SYNCHRONIZATIONOBJECTINFO2` (64
/// bytes: its `Reserved` member).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union SyncPayload {
    pub(crate) monitored: MonitoredFenceInfo,
    /// `Fence.FenceValue`.
    pub(crate) fence_value: u64,
    pub(crate) reserved: [u64; 8],
}

impl core::fmt::Debug for SyncPayload {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SyncPayload")
    }
}

/// `D3DDDI_SYNCHRONIZATIONOBJECTINFO2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct SyncObjectInfo2 {
    /// `Type`, a [`SyncObjectType`].
    pub(crate) kind: u32,
    /// `D3DDDI_SYNCHRONIZATIONOBJECT_FLAGS`, [`sync_flags`] bits.
    pub(crate) flags: u32,
    pub(crate) payload: SyncPayload,
    /// `SharedHandle`, out for a shared object.
    pub(crate) shared: Handle,
}

/// Bits of `D3DDDI_SYNCHRONIZATIONOBJECT_FLAGS`.
pub(crate) mod sync_flags {
    pub(crate) const SHARED: u32 = 1 << 0;
    pub(crate) const NT_SECURITY_SHARING: u32 = 1 << 1;
    pub(crate) const CROSS_ADAPTER: u32 = 1 << 2;
    pub(crate) const TOP_OF_PIPELINE: u32 = 1 << 3;
    pub(crate) const NO_SIGNAL: u32 = 1 << 4;
    pub(crate) const NO_WAIT: u32 = 1 << 5;
    pub(crate) const NO_SIGNAL_MAX_VALUE_ON_TDR: u32 = 1 << 6;
    pub(crate) const NO_GPU_ACCESS: u32 = 1 << 7;
}

/// `D3DKMT_CREATESYNCHRONIZATIONOBJECT2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CreateSyncObject2 {
    pub(crate) device: Handle,
    pub(crate) info: SyncObjectInfo2,
    /// `hSyncObject`, out.
    pub(crate) sync_object: Handle,
}

impl CreateSyncObject2 {
    /// A monitored fence of `device` starting at `initial`.
    pub(crate) fn monitored_fence(device: Handle, initial: u64, flags: u32) -> Self {
        CreateSyncObject2 {
            device,
            info: SyncObjectInfo2 {
                kind: SyncObjectType::MonitoredFence.raw(),
                flags,
                payload: SyncPayload {
                    monitored: MonitoredFenceInfo {
                        initial,
                        cpu_va: core::ptr::null_mut(),
                        gpu_va: 0,
                        engine_affinity: 0,
                    },
                },
                shared: 0,
            },
            sync_object: 0,
        }
    }
}

/// `D3DKMT_DESTROYSYNCHRONIZATIONOBJECT`.
#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct DestroySyncObject {
    pub(crate) sync_object: Handle,
}

/// `D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU`: blocks, or with an event
/// returns at once and sets the event when the values are reached.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct WaitFromCpu {
    pub(crate) device: Handle,
    /// `ObjectCount`.
    pub(crate) count: u32,
    /// `ObjectHandleArray`.
    pub(crate) objects: *const Handle,
    /// `FenceValueArray`.
    pub(crate) values: *const u64,
    /// `hAsyncEvent`: a Win32 event, null to block.
    pub(crate) event: *mut c_void,
    /// `D3DDDI_WAITFORSYNCHRONIZATIONOBJECTFROMCPU_FLAGS`, [`wait_flags`] bits.
    pub(crate) flags: u32,
}

/// Bits of `D3DDDI_WAITFORSYNCHRONIZATIONOBJECTFROMCPU_FLAGS`.
pub(crate) mod wait_flags {
    /// Done when any object reaches its value, not all.
    pub(crate) const WAIT_ANY: u32 = 1 << 0;
}

/// `D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMCPU`.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct SignalFromCpu {
    pub(crate) device: Handle,
    pub(crate) count: u32,
    pub(crate) objects: *const Handle,
    pub(crate) values: *const u64,
    /// `D3DDDICB_SIGNALFLAGS`, [`signal_flags`] bits.
    pub(crate) flags: u32,
}

/// Bits of `D3DDDICB_SIGNALFLAGS`.
pub(crate) mod signal_flags {
    pub(crate) const SIGNAL_AT_SUBMISSION: u32 = 1 << 0;
    pub(crate) const ENQUEUE_CPU_EVENT: u32 = 1 << 1;
    pub(crate) const ALLOW_FENCE_REWIND: u32 = 1 << 2;
}

/// The value union of the GPU-side signal and wait (64 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union GpuFenceValues {
    /// `MonitoredFenceValueArray`: one value per object.
    pub(crate) monitored: *const u64,
    /// `FenceValue` (waits on a plain fence only).
    pub(crate) fence_value: u64,
    pub(crate) reserved: [u64; 8],
}

impl core::fmt::Debug for GpuFenceValues {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("GpuFenceValues")
    }
}

impl GpuFenceValues {
    /// One value per monitored fence.
    pub(crate) fn monitored(values: &[u64]) -> GpuFenceValues {
        let mut v = GpuFenceValues { reserved: [0; 8] };
        v.monitored = values.as_ptr();
        v
    }
}

/// `D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU`: a context waits before
/// its next work.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct WaitFromGpu {
    pub(crate) context: Handle,
    pub(crate) count: u32,
    pub(crate) objects: *const Handle,
    pub(crate) values: GpuFenceValues,
}

/// `D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU`: a context signals after
/// its work so far.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct SignalFromGpu {
    pub(crate) context: Handle,
    pub(crate) count: u32,
    pub(crate) objects: *const Handle,
    pub(crate) values: GpuFenceValues,
}

const _: () = {
    let w64 = cfg!(target_pointer_width = "64");
    assert!(size_of::<SyncPayload>() == 64);
    assert!(size_of::<SyncObjectInfo2>() == 80);
    assert!(size_of::<CreateSyncObject2>() == 96);
    assert!(size_of::<DestroySyncObject>() == 4);
    assert!(size_of::<WaitFromCpu>() == if w64 { 40 } else { 24 });
    assert!(size_of::<SignalFromCpu>() == if w64 { 32 } else { 20 });
    assert!(size_of::<WaitFromGpu>() == 80);
    assert!(size_of::<SignalFromGpu>() == 80);
};

#[cfg(test)]
mod tests {
    use super::super::HEADERS;
    use super::*;
    use crate::runtime::os::abi::{abi_bits, abi_check, check_constants};

    #[test]
    fn object_structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DDDI_SYNCHRONIZATIONOBJECTINFO2" => SyncObjectInfo2 {
                kind = "Type",
                flags = "Flags",
                payload = "Reserved",
                payload.monitored.initial = "MonitoredFence.InitialFenceValue",
                payload.monitored.cpu_va = "MonitoredFence.FenceValueCPUVirtualAddress",
                payload.monitored.gpu_va = "MonitoredFence.FenceValueGPUVirtualAddress",
                payload.monitored.engine_affinity = "MonitoredFence.EngineAffinity",
                payload.fence_value = "Fence.FenceValue",
                shared = "SharedHandle",
            },
            "D3DKMT_CREATESYNCHRONIZATIONOBJECT2" => CreateSyncObject2 {
                device = "hDevice",
                info = "Info",
                sync_object = "hSyncObject",
            },
            "D3DKMT_DESTROYSYNCHRONIZATIONOBJECT" => DestroySyncObject {
                sync_object = "hSyncObject",
            },
        );
    }

    #[test]
    fn signal_and_wait_structs_match_the_sdk() {
        abi_check!(["windows.h", "d3dkmthk.h"];
            "D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU" => WaitFromCpu {
                device = "hDevice",
                count = "ObjectCount",
                objects = "ObjectHandleArray",
                values = "FenceValueArray",
                event = "hAsyncEvent",
                flags = "Flags",
            },
            "D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMCPU" => SignalFromCpu {
                device = "hDevice",
                count = "ObjectCount",
                objects = "ObjectHandleArray",
                values = "FenceValueArray",
                flags = "Flags",
            },
            "D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMGPU" => WaitFromGpu {
                context = "hContext",
                count = "ObjectCount",
                objects = "ObjectHandleArray",
                values = "MonitoredFenceValueArray",
                values.fence_value = "FenceValue",
            },
            "D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU" => SignalFromGpu {
                context = "hContext",
                count = "ObjectCount",
                objects = "ObjectHandleArray",
                values = "MonitoredFenceValueArray",
            },
        );
    }

    #[test]
    fn enum_values_match_the_sdk() {
        let t = |v: SyncObjectType| u64::from(v.raw());
        let pairs = [
            ("D3DDDI_SYNCHRONIZATION_MUTEX", t(SyncObjectType::Mutex)),
            ("D3DDDI_SEMAPHORE", t(SyncObjectType::Semaphore)),
            ("D3DDDI_FENCE", t(SyncObjectType::Fence)),
            (
                "D3DDDI_CPU_NOTIFICATION",
                t(SyncObjectType::CpuNotification),
            ),
            ("D3DDDI_MONITORED_FENCE", t(SyncObjectType::MonitoredFence)),
            (
                "D3DDDI_PERIODIC_MONITORED_FENCE",
                t(SyncObjectType::PeriodicMonitoredFence),
            ),
            ("sizeof(D3DDDI_SYNCHRONIZATIONOBJECT_FLAGS)", 4),
            ("sizeof(D3DDDICB_SIGNALFLAGS)", 4),
        ];
        check_constants(&HEADERS, &pairs);
    }

    #[test]
    fn bit_fields_match_the_sdk() {
        use sync_flags as s;
        abi_bits!(["windows.h", "d3dkmthk.h"];
            "D3DDDI_SYNCHRONIZATIONOBJECT_FLAGS" => {
                Shared = s::SHARED,
                NtSecuritySharing = s::NT_SECURITY_SHARING,
                CrossAdapter = s::CROSS_ADAPTER,
                TopOfPipeline = s::TOP_OF_PIPELINE,
                NoSignal = s::NO_SIGNAL,
                NoWait = s::NO_WAIT,
                NoSignalMaxValueOnTdr = s::NO_SIGNAL_MAX_VALUE_ON_TDR,
                NoGPUAccess = s::NO_GPU_ACCESS,
            },
            "D3DDDI_WAITFORSYNCHRONIZATIONOBJECTFROMCPU_FLAGS" => {
                WaitAny = wait_flags::WAIT_ANY,
            },
            "D3DDDICB_SIGNALFLAGS" => {
                SignalAtSubmission = signal_flags::SIGNAL_AT_SUBMISSION,
                EnqueueCpuEvent = signal_flags::ENQUEUE_CPU_EVENT,
                AllowFenceRewind = signal_flags::ALLOW_FENCE_REWIND,
            },
        );
    }

    #[test]
    fn a_monitored_fence_query_names_its_type() {
        let c = CreateSyncObject2::monitored_fence(7, 3, 0);
        assert_eq!(c.info.kind, 5);
        // SAFETY: built as the monitored member.
        assert_eq!(unsafe { c.info.payload.monitored.initial }, 3);
    }
}
