//! The `xe` uAPI (`include/uapi/drm/xe_drm.h`), the part the transport
//! uses. Written by hand from the kernel's "drm/xe uAPI" documentation
//! (<https://docs.kernel.org/gpu/driver-uapi.html#drm-xe-uapi>); the test
//! below checks every size, offset and constant against the installed
//! header with clang.
//!
//! Every xe struct is laid out without implicit padding (explicit `pad`
//! and `reserved` fields, 64-bit members on 8-byte offsets), so the same
//! declarations hold on 32-bit targets, where `__u64` is only 4-aligned.

#![allow(
    dead_code,
    reason = "the uAPI is declared as far as the transport may need it"
)]
#![allow(clippy::struct_field_names, reason = "the uAPI's field names")]

use crate::runtime::os;

const DRM: u8 = b'd';
/// `DRM_COMMAND_BASE`: driver ioctls start here.
const COMMAND_BASE: u8 = 0x40;

const fn iow<T>(nr: u8) -> u64 {
    os::iow::<T>(DRM, COMMAND_BASE + nr)
}
const fn iowr<T>(nr: u8) -> u64 {
    os::iowr::<T>(DRM, COMMAND_BASE + nr)
}

/// `struct drm_xe_user_extension`: the head of every extension.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct UserExtension {
    pub next_extension: u64,
    pub name: u32,
    pub pad: u32,
}

/// `struct drm_xe_ext_set_property`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct ExtSetProperty {
    pub base: UserExtension,
    pub property: u32,
    pub pad: u32,
    /// The union of `value` and `ptr`.
    pub value: u64,
    pub reserved: [u64; 2],
}

/// `struct drm_xe_engine_class_instance`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngineClassInstance {
    pub engine_class: u16,
    pub engine_instance: u16,
    pub gt_id: u16,
    pub pad: u16,
}

/// `DRM_XE_ENGINE_CLASS_*`.
pub mod class {
    pub const RENDER: u16 = 0;
    pub const COPY: u16 = 1;
    pub const VIDEO_DECODE: u16 = 2;
    pub const VIDEO_ENHANCE: u16 = 3;
    pub const COMPUTE: u16 = 4;
    /// Kernel-only: ordered queues of VM bind operations.
    pub const VM_BIND: u16 = 5;
}

/// `struct drm_xe_engine`, an element of the engines query.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Engine {
    pub instance: EngineClassInstance,
    pub reserved: [u64; 3],
}

/// `struct drm_xe_query_engines` without its flexible `engines[]`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct QueryEngines {
    pub num_engines: u32,
    pub pad: u32,
}

/// `DRM_XE_MEM_REGION_CLASS_*`.
pub const MEM_REGION_CLASS_SYSMEM: u16 = 0;
pub const MEM_REGION_CLASS_VRAM: u16 = 1;

/// `struct drm_xe_mem_region`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct MemRegion {
    pub mem_class: u16,
    /// The region's bit in [`GemCreate::placement`].
    pub instance: u16,
    pub min_page_size: u32,
    pub total_size: u64,
    pub used: u64,
    pub cpu_visible_size: u64,
    pub cpu_visible_used: u64,
    pub reserved: [u64; 6],
}

/// `struct drm_xe_query_mem_regions` without its flexible `mem_regions[]`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct QueryMemRegions {
    pub num_mem_regions: u32,
    pub pad: u32,
}

/// `struct drm_xe_query_config` without its flexible `info[]`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct QueryConfig {
    pub num_params: u32,
    pub pad: u32,
}

/// Indices into `drm_xe_query_config.info[]` and the flag bits.
pub mod config {
    /// Device id in bits 15:0, revision in bits 23:16.
    pub const REV_AND_DEVICE_ID: usize = 0;
    pub const FLAGS: usize = 1;
    pub const FLAG_HAS_VRAM: u64 = 1 << 0;
    pub const FLAG_HAS_LOW_LATENCY: u64 = 1 << 1;
    pub const FLAG_HAS_CPU_ADDR_MIRROR: u64 = 1 << 2;
    pub const MIN_ALIGNMENT: usize = 2;
    pub const VA_BITS: usize = 3;
    pub const MAX_EXEC_QUEUE_PRIORITY: usize = 4;
}

/// `struct drm_xe_gt`. `ip_ver_*` took three of the reserved words in
/// newer kernels (Linux 6.11); older ones leave them 0, as the uAPI makes
/// reserved fields.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Gt {
    pub r#type: u16,
    pub tile_id: u16,
    pub gt_id: u16,
    pub pad: [u16; 3],
    /// Hz of the command streamer timestamp.
    pub reference_clock: u32,
    pub near_mem_regions: u64,
    pub far_mem_regions: u64,
    pub ip_ver_major: u16,
    pub ip_ver_minor: u16,
    pub ip_ver_rev: u16,
    pub pad2: u16,
    pub reserved: [u64; 7],
}

/// `DRM_XE_QUERY_GT_TYPE_*`.
pub const GT_TYPE_MAIN: u16 = 0;
pub const GT_TYPE_MEDIA: u16 = 1;

/// `struct drm_xe_query_gt_list` without its flexible `gt_list[]`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct QueryGtList {
    pub num_gt: u32,
    pub pad: u32,
}

/// `struct drm_xe_query_topology_mask` without its flexible `mask[]`; the
/// reply is a run of these, each followed by `num_bytes` of mask.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct TopologyMask {
    pub gt_id: u16,
    pub r#type: u16,
    pub num_bytes: u32,
}

/// `DRM_XE_TOPO_*`.
pub mod topo {
    pub const DSS_GEOMETRY: u16 = 1;
    pub const DSS_COMPUTE: u16 = 2;
    pub const L3_BANK: u16 = 3;
    pub const EU_PER_DSS: u16 = 4;
    pub const SIMD16_EU_PER_DSS: u16 = 5;
}

/// `struct drm_xe_query_engine_cycles`: `eci` and `clockid` in, the rest out.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct QueryEngineCycles {
    pub eci: EngineClassInstance,
    pub clockid: i32,
    pub width: u32,
    pub engine_cycles: u64,
    pub cpu_timestamp: u64,
    pub cpu_delta: u64,
}

/// `struct drm_xe_device_query`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct DeviceQuery {
    pub extensions: u64,
    pub query: u32,
    pub size: u32,
    pub data: u64,
    pub reserved: [u64; 2],
}

/// `DRM_XE_DEVICE_QUERY_*`.
pub mod query {
    pub const ENGINES: u32 = 0;
    pub const MEM_REGIONS: u32 = 1;
    pub const CONFIG: u32 = 2;
    pub const GT_LIST: u32 = 3;
    pub const HWCONFIG: u32 = 4;
    pub const GT_TOPOLOGY: u32 = 5;
    pub const ENGINE_CYCLES: u32 = 6;
}

/// `struct drm_xe_gem_create`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct GemCreate {
    pub extensions: u64,
    pub size: u64,
    /// Bit `i`: the region with `instance` `i` may hold the object.
    pub placement: u32,
    pub flags: u32,
    /// Non-zero: private to this VM (bound only there, never exported).
    pub vm_id: u32,
    pub handle: u32,
    pub cpu_caching: u16,
    pub pad: [u16; 3],
    pub reserved: [u64; 2],
}

/// `DRM_XE_GEM_CREATE_FLAG_*` and `DRM_XE_GEM_CPU_CACHING_*`.
pub mod gem {
    pub const FLAG_DEFER_BACKING: u32 = 1 << 0;
    pub const FLAG_SCANOUT: u32 = 1 << 1;
    /// Keep a VRAM object in the CPU-visible part (small BAR).
    pub const FLAG_NEEDS_VISIBLE_VRAM: u32 = 1 << 2;
    /// Write-back; not for objects that may live in VRAM.
    pub const CPU_CACHING_WB: u16 = 1;
    /// Write-combined; required for objects that may live in VRAM.
    pub const CPU_CACHING_WC: u16 = 2;
}

/// `struct drm_xe_gem_mmap_offset`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct GemMmapOffset {
    pub extensions: u64,
    pub handle: u32,
    pub flags: u32,
    /// The fake offset for `mmap` on the DRM fd.
    pub offset: u64,
    pub reserved: [u64; 2],
}

/// `struct drm_xe_vm_create`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct VmCreate {
    pub extensions: u64,
    pub flags: u32,
    pub vm_id: u32,
    pub reserved: [u64; 2],
}

/// `DRM_XE_VM_CREATE_FLAG_*`.
pub mod vm {
    /// Unbound addresses read the scratch page instead of faulting.
    pub const SCRATCH_PAGE: u32 = 1 << 0;
    /// Long-running: no dma-fence out-syncs. Not used here.
    pub const LR_MODE: u32 = 1 << 1;
    pub const FAULT_MODE: u32 = 1 << 2;
}

/// `struct drm_xe_vm_destroy`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct VmDestroy {
    pub vm_id: u32,
    pub pad: u32,
    pub reserved: [u64; 2],
}

/// `struct drm_xe_vm_bind_op`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct VmBindOp {
    pub extensions: u64,
    /// GEM handle; 0 for `UNMAP`.
    pub obj: u32,
    /// Platform-defined PAT entry written into the PTEs.
    pub pat_index: u16,
    pub pad: u16,
    /// The union of `obj_offset`, `userptr` and `cpu_addr_mirror_offset`.
    pub obj_offset: u64,
    pub range: u64,
    pub addr: u64,
    pub op: u32,
    pub flags: u32,
    pub prefetch_mem_region_instance: u32,
    pub pad2: u32,
    pub reserved: [u64; 3],
}

/// `DRM_XE_VM_BIND_OP_*` and `DRM_XE_VM_BIND_FLAG_*`.
pub mod bind {
    pub const OP_MAP: u32 = 0x0;
    pub const OP_UNMAP: u32 = 0x1;
    pub const OP_MAP_USERPTR: u32 = 0x2;
    pub const OP_UNMAP_ALL: u32 = 0x3;
    pub const OP_PREFETCH: u32 = 0x4;
    pub const FLAG_READONLY: u32 = 1 << 0;
    /// Implied on a VM without faults.
    pub const FLAG_IMMEDIATE: u32 = 1 << 1;
    pub const FLAG_NULL: u32 = 1 << 2;
    pub const FLAG_DUMPABLE: u32 = 1 << 3;
}

/// `struct drm_xe_vm_bind` with one operation inline (`num_binds` 1; the
/// union's other member, `vector_of_binds`, is for more).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct VmBind {
    pub extensions: u64,
    pub vm_id: u32,
    /// 0: the VM's default bind queue.
    pub exec_queue_id: u32,
    pub pad: u32,
    pub num_binds: u32,
    pub bind: VmBindOp,
    pub pad2: u32,
    pub num_syncs: u32,
    pub syncs: u64,
    pub reserved: [u64; 2],
}

/// `struct drm_xe_exec_queue_create`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct ExecQueueCreate {
    pub extensions: u64,
    pub width: u16,
    pub num_placements: u16,
    pub vm_id: u32,
    pub flags: u32,
    pub exec_queue_id: u32,
    /// Pointer to `width * num_placements` [`EngineClassInstance`]s.
    pub instances: u64,
    pub reserved: [u64; 2],
}

/// `struct drm_xe_exec_queue_destroy`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct ExecQueueDestroy {
    pub exec_queue_id: u32,
    pub pad: u32,
    pub reserved: [u64; 2],
}

/// `struct drm_xe_exec_queue_get_property`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct ExecQueueGetProperty {
    pub extensions: u64,
    pub exec_queue_id: u32,
    pub property: u32,
    pub value: u64,
    pub reserved: [u64; 2],
}

/// `DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN`: non-zero once the queue is banned.
pub const EXEC_QUEUE_GET_PROPERTY_BAN: u32 = 0;

/// The union in `struct drm_xe_sync`: a syncobj `handle` or a user fence
/// `addr`. A union, so the handle sits where C puts it on either endianness.
#[repr(C)]
#[derive(Clone, Copy)]
pub union SyncTarget {
    pub handle: u32,
    pub addr: u64,
}

impl Default for SyncTarget {
    fn default() -> SyncTarget {
        SyncTarget { addr: 0 }
    }
}

impl core::fmt::Debug for SyncTarget {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // SAFETY: both members are plain integers; `addr` covers all bytes.
        write!(f, "SyncTarget({:#x})", unsafe { self.addr })
    }
}

/// `struct drm_xe_sync`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Sync {
    pub extensions: u64,
    pub r#type: u32,
    pub flags: u32,
    pub target: SyncTarget,
    /// The point of a timeline syncobj; never 0 for one.
    pub timeline_value: u64,
    pub reserved: [u64; 2],
}

/// `DRM_XE_SYNC_TYPE_*` and `DRM_XE_SYNC_FLAG_*`.
pub mod sync {
    pub const TYPE_SYNCOBJ: u32 = 0x0;
    pub const TYPE_TIMELINE_SYNCOBJ: u32 = 0x1;
    pub const TYPE_USER_FENCE: u32 = 0x2;
    /// Signal (out-sync); without it the operation waits (in-sync).
    pub const FLAG_SIGNAL: u32 = 1 << 0;
}

impl Sync {
    /// Wait for (`signal` false) or signal point `value` of the timeline
    /// syncobj `handle`.
    #[must_use]
    pub fn timeline(handle: u32, value: u64, signal: bool) -> Sync {
        Sync {
            r#type: sync::TYPE_TIMELINE_SYNCOBJ,
            flags: if signal { sync::FLAG_SIGNAL } else { 0 },
            target: SyncTarget { handle },
            timeline_value: value,
            ..Sync::default()
        }
    }
}

/// `struct drm_xe_exec`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Exec {
    pub extensions: u64,
    pub exec_queue_id: u32,
    pub num_syncs: u32,
    pub syncs: u64,
    /// The batch's GPU address (`num_batch_buffer` 1).
    pub address: u64,
    pub num_batch_buffer: u16,
    pub pad: [u16; 3],
    pub reserved: [u64; 2],
}

/// `DRM_XE_MAX_SYNCS`.
pub const MAX_SYNCS: u32 = 1024;

/// `struct drm_xe_wait_user_fence`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct WaitUserFence {
    pub extensions: u64,
    pub addr: u64,
    pub op: u16,
    pub flags: u16,
    pub pad: u32,
    pub value: u64,
    pub mask: u64,
    pub timeout: i64,
    pub exec_queue_id: u32,
    pub pad2: u32,
    pub reserved: [u64; 2],
}

/// `DRM_XE_UFENCE_WAIT_*`.
pub mod ufence {
    pub const OP_EQ: u16 = 0x0;
    pub const OP_NEQ: u16 = 0x1;
    pub const OP_GT: u16 = 0x2;
    pub const OP_GTE: u16 = 0x3;
    pub const OP_LT: u16 = 0x4;
    pub const OP_LTE: u16 = 0x5;
    pub const FLAG_ABSTIME: u16 = 1 << 0;
}

const _: () = {
    assert!(size_of::<UserExtension>() == 16);
    assert!(size_of::<ExtSetProperty>() == 48);
    assert!(size_of::<EngineClassInstance>() == 8);
    assert!(size_of::<Engine>() == 32);
    assert!(size_of::<MemRegion>() == 88);
    assert!(size_of::<Gt>() == 96);
    assert!(size_of::<QueryEngineCycles>() == 40);
    assert!(size_of::<DeviceQuery>() == 40);
    assert!(size_of::<GemCreate>() == 56);
    assert!(size_of::<GemMmapOffset>() == 40);
    assert!(size_of::<VmCreate>() == 32);
    assert!(size_of::<VmDestroy>() == 24);
    assert!(size_of::<VmBindOp>() == 80);
    assert!(size_of::<VmBind>() == 136);
    assert!(size_of::<ExecQueueCreate>() == 48);
    assert!(size_of::<ExecQueueDestroy>() == 24);
    assert!(size_of::<ExecQueueGetProperty>() == 40);
    assert!(size_of::<Sync>() == 48);
    assert!(size_of::<Exec>() == 56);
    assert!(size_of::<WaitUserFence>() == 72);
};

pub const IOCTL_DEVICE_QUERY: u64 = iowr::<DeviceQuery>(0x00);
pub const IOCTL_GEM_CREATE: u64 = iowr::<GemCreate>(0x01);
pub const IOCTL_GEM_MMAP_OFFSET: u64 = iowr::<GemMmapOffset>(0x02);
pub const IOCTL_VM_CREATE: u64 = iowr::<VmCreate>(0x03);
pub const IOCTL_VM_DESTROY: u64 = iow::<VmDestroy>(0x04);
pub const IOCTL_VM_BIND: u64 = iow::<VmBind>(0x05);
pub const IOCTL_EXEC_QUEUE_CREATE: u64 = iowr::<ExecQueueCreate>(0x06);
pub const IOCTL_EXEC_QUEUE_DESTROY: u64 = iow::<ExecQueueDestroy>(0x07);
pub const IOCTL_EXEC_QUEUE_GET_PROPERTY: u64 = iowr::<ExecQueueGetProperty>(0x08);
pub const IOCTL_EXEC: u64 = iow::<Exec>(0x09);
pub const IOCTL_WAIT_USER_FENCE: u64 = iowr::<WaitUserFence>(0x0a);

#[cfg(test)]
mod tests;
