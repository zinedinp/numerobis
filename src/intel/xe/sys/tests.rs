//! `sys` against `drm/xe_drm.h`: every size, field offset, ioctl number
//! and constant, through clang (`runtime::os::abi`); skips without clang
//! or the header.

use super::*;
use crate::runtime::os::abi::{abi_check, check_constants};

const H: &str = "drm/xe_drm.h";

#[test]
fn structs_match_xe_drm_h() {
    abi_check!(["drm/xe_drm.h"];
        "struct drm_xe_user_extension" => UserExtension { next_extension, name, pad },
        "struct drm_xe_ext_set_property" => ExtSetProperty {
            base, base.name, property, pad, value, reserved
        },
        "struct drm_xe_engine_class_instance" => EngineClassInstance {
            engine_class, engine_instance, gt_id, pad
        },
        "struct drm_xe_engine" => Engine { instance, reserved },
        "struct drm_xe_query_engines" => QueryEngines { num_engines, pad },
        "struct drm_xe_mem_region" => MemRegion {
            mem_class, instance, min_page_size, total_size, used,
            cpu_visible_size, cpu_visible_used, reserved
        },
        "struct drm_xe_query_mem_regions" => QueryMemRegions { num_mem_regions, pad },
        "struct drm_xe_query_config" => QueryConfig { num_params, pad },
        "struct drm_xe_gt" => Gt {
            r#type = "type", tile_id, gt_id, pad, reference_clock,
            near_mem_regions, far_mem_regions, ip_ver_major, ip_ver_minor,
            ip_ver_rev, pad2, reserved
        },
        "struct drm_xe_query_gt_list" => QueryGtList { num_gt, pad },
        "struct drm_xe_query_topology_mask" => TopologyMask {
            gt_id, r#type = "type", num_bytes
        },
        "struct drm_xe_query_engine_cycles" => QueryEngineCycles {
            eci, clockid, width, engine_cycles, cpu_timestamp, cpu_delta
        },
        "struct drm_xe_device_query" => DeviceQuery {
            extensions, query, size, data, reserved
        },
        "struct drm_xe_gem_create" => GemCreate {
            extensions, size, placement, flags, vm_id, handle, cpu_caching,
            pad, reserved
        },
        "struct drm_xe_gem_mmap_offset" => GemMmapOffset {
            extensions, handle, flags, offset, reserved
        },
        "struct drm_xe_vm_create" => VmCreate { extensions, flags, vm_id, reserved },
        "struct drm_xe_vm_destroy" => VmDestroy { vm_id, pad, reserved },
        "struct drm_xe_vm_bind_op" => VmBindOp {
            extensions, obj, pat_index, pad, obj_offset, range, addr, op,
            flags, prefetch_mem_region_instance, pad2, reserved
        },
        "struct drm_xe_vm_bind" => VmBind {
            extensions, vm_id, exec_queue_id, pad, num_binds, bind,
            bind.obj_offset, bind.op, pad2, num_syncs, syncs, reserved
        },
        "struct drm_xe_exec_queue_create" => ExecQueueCreate {
            extensions, width, num_placements, vm_id, flags, exec_queue_id,
            instances, reserved
        },
        "struct drm_xe_exec_queue_destroy" => ExecQueueDestroy {
            exec_queue_id, pad, reserved
        },
        "struct drm_xe_exec_queue_get_property" => ExecQueueGetProperty {
            extensions, exec_queue_id, property, value, reserved
        },
        "struct drm_xe_sync" => Sync {
            extensions, r#type = "type", flags, target.handle = "handle",
            target.addr = "addr", timeline_value, reserved
        },
        "struct drm_xe_exec" => Exec {
            extensions, exec_queue_id, num_syncs, syncs, address,
            num_batch_buffer, pad, reserved
        },
        "struct drm_xe_wait_user_fence" => WaitUserFence {
            extensions, addr, op, flags, pad, value, mask, timeout,
            exec_queue_id, pad2, reserved
        },
    );
}

#[test]
fn ioctl_numbers_match_xe_drm_h() {
    let want: &[(&str, u64)] = &[
        ("DRM_IOCTL_XE_DEVICE_QUERY", IOCTL_DEVICE_QUERY),
        ("DRM_IOCTL_XE_GEM_CREATE", IOCTL_GEM_CREATE),
        ("DRM_IOCTL_XE_GEM_MMAP_OFFSET", IOCTL_GEM_MMAP_OFFSET),
        ("DRM_IOCTL_XE_VM_CREATE", IOCTL_VM_CREATE),
        ("DRM_IOCTL_XE_VM_DESTROY", IOCTL_VM_DESTROY),
        ("DRM_IOCTL_XE_VM_BIND", IOCTL_VM_BIND),
        ("DRM_IOCTL_XE_EXEC_QUEUE_CREATE", IOCTL_EXEC_QUEUE_CREATE),
        ("DRM_IOCTL_XE_EXEC_QUEUE_DESTROY", IOCTL_EXEC_QUEUE_DESTROY),
        (
            "DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY",
            IOCTL_EXEC_QUEUE_GET_PROPERTY,
        ),
        ("DRM_IOCTL_XE_EXEC", IOCTL_EXEC),
        ("DRM_IOCTL_XE_WAIT_USER_FENCE", IOCTL_WAIT_USER_FENCE),
    ];
    check_constants(&[H], want);
}

#[test]
fn query_and_engine_constants_match_xe_drm_h() {
    let want: &[(&str, u64)] = &[
        ("DRM_XE_ENGINE_CLASS_RENDER", class::RENDER.into()),
        ("DRM_XE_ENGINE_CLASS_COPY", class::COPY.into()),
        (
            "DRM_XE_ENGINE_CLASS_VIDEO_DECODE",
            class::VIDEO_DECODE.into(),
        ),
        (
            "DRM_XE_ENGINE_CLASS_VIDEO_ENHANCE",
            class::VIDEO_ENHANCE.into(),
        ),
        ("DRM_XE_ENGINE_CLASS_COMPUTE", class::COMPUTE.into()),
        ("DRM_XE_ENGINE_CLASS_VM_BIND", class::VM_BIND.into()),
        (
            "DRM_XE_MEM_REGION_CLASS_SYSMEM",
            MEM_REGION_CLASS_SYSMEM.into(),
        ),
        ("DRM_XE_MEM_REGION_CLASS_VRAM", MEM_REGION_CLASS_VRAM.into()),
        (
            "DRM_XE_QUERY_CONFIG_REV_AND_DEVICE_ID",
            config::REV_AND_DEVICE_ID as u64,
        ),
        ("DRM_XE_QUERY_CONFIG_FLAGS", config::FLAGS as u64),
        ("DRM_XE_QUERY_CONFIG_FLAG_HAS_VRAM", config::FLAG_HAS_VRAM),
        (
            "DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY",
            config::FLAG_HAS_LOW_LATENCY,
        ),
        (
            "DRM_XE_QUERY_CONFIG_FLAG_HAS_CPU_ADDR_MIRROR",
            config::FLAG_HAS_CPU_ADDR_MIRROR,
        ),
        (
            "DRM_XE_QUERY_CONFIG_MIN_ALIGNMENT",
            config::MIN_ALIGNMENT as u64,
        ),
        ("DRM_XE_QUERY_CONFIG_VA_BITS", config::VA_BITS as u64),
        (
            "DRM_XE_QUERY_CONFIG_MAX_EXEC_QUEUE_PRIORITY",
            config::MAX_EXEC_QUEUE_PRIORITY as u64,
        ),
        ("DRM_XE_QUERY_GT_TYPE_MAIN", GT_TYPE_MAIN.into()),
        ("DRM_XE_QUERY_GT_TYPE_MEDIA", GT_TYPE_MEDIA.into()),
        ("DRM_XE_TOPO_DSS_GEOMETRY", topo::DSS_GEOMETRY.into()),
        ("DRM_XE_TOPO_DSS_COMPUTE", topo::DSS_COMPUTE.into()),
        ("DRM_XE_TOPO_L3_BANK", topo::L3_BANK.into()),
        ("DRM_XE_TOPO_EU_PER_DSS", topo::EU_PER_DSS.into()),
        (
            "DRM_XE_TOPO_SIMD16_EU_PER_DSS",
            topo::SIMD16_EU_PER_DSS.into(),
        ),
        ("DRM_XE_DEVICE_QUERY_ENGINES", query::ENGINES.into()),
        ("DRM_XE_DEVICE_QUERY_MEM_REGIONS", query::MEM_REGIONS.into()),
        ("DRM_XE_DEVICE_QUERY_CONFIG", query::CONFIG.into()),
        ("DRM_XE_DEVICE_QUERY_GT_LIST", query::GT_LIST.into()),
        ("DRM_XE_DEVICE_QUERY_HWCONFIG", query::HWCONFIG.into()),
        ("DRM_XE_DEVICE_QUERY_GT_TOPOLOGY", query::GT_TOPOLOGY.into()),
        (
            "DRM_XE_DEVICE_QUERY_ENGINE_CYCLES",
            query::ENGINE_CYCLES.into(),
        ),
    ];
    check_constants(&[H], want);
}

#[test]
fn flags_match_xe_drm_h() {
    let want: &[(&str, u64)] = &[
        (
            "DRM_XE_GEM_CREATE_FLAG_DEFER_BACKING",
            gem::FLAG_DEFER_BACKING.into(),
        ),
        ("DRM_XE_GEM_CREATE_FLAG_SCANOUT", gem::FLAG_SCANOUT.into()),
        (
            "DRM_XE_GEM_CREATE_FLAG_NEEDS_VISIBLE_VRAM",
            gem::FLAG_NEEDS_VISIBLE_VRAM.into(),
        ),
        ("DRM_XE_GEM_CPU_CACHING_WB", gem::CPU_CACHING_WB.into()),
        ("DRM_XE_GEM_CPU_CACHING_WC", gem::CPU_CACHING_WC.into()),
        (
            "DRM_XE_VM_CREATE_FLAG_SCRATCH_PAGE",
            vm::SCRATCH_PAGE.into(),
        ),
        ("DRM_XE_VM_CREATE_FLAG_LR_MODE", vm::LR_MODE.into()),
        ("DRM_XE_VM_CREATE_FLAG_FAULT_MODE", vm::FAULT_MODE.into()),
        ("DRM_XE_VM_BIND_OP_MAP", bind::OP_MAP.into()),
        ("DRM_XE_VM_BIND_OP_UNMAP", bind::OP_UNMAP.into()),
        ("DRM_XE_VM_BIND_OP_MAP_USERPTR", bind::OP_MAP_USERPTR.into()),
        ("DRM_XE_VM_BIND_OP_UNMAP_ALL", bind::OP_UNMAP_ALL.into()),
        ("DRM_XE_VM_BIND_OP_PREFETCH", bind::OP_PREFETCH.into()),
        ("DRM_XE_VM_BIND_FLAG_READONLY", bind::FLAG_READONLY.into()),
        ("DRM_XE_VM_BIND_FLAG_IMMEDIATE", bind::FLAG_IMMEDIATE.into()),
        ("DRM_XE_VM_BIND_FLAG_NULL", bind::FLAG_NULL.into()),
        ("DRM_XE_VM_BIND_FLAG_DUMPABLE", bind::FLAG_DUMPABLE.into()),
        (
            "DRM_XE_EXEC_QUEUE_GET_PROPERTY_BAN",
            EXEC_QUEUE_GET_PROPERTY_BAN.into(),
        ),
        ("DRM_XE_SYNC_TYPE_SYNCOBJ", sync::TYPE_SYNCOBJ.into()),
        (
            "DRM_XE_SYNC_TYPE_TIMELINE_SYNCOBJ",
            sync::TYPE_TIMELINE_SYNCOBJ.into(),
        ),
        ("DRM_XE_SYNC_TYPE_USER_FENCE", sync::TYPE_USER_FENCE.into()),
        ("DRM_XE_SYNC_FLAG_SIGNAL", sync::FLAG_SIGNAL.into()),
        ("DRM_XE_MAX_SYNCS", MAX_SYNCS.into()),
        ("DRM_XE_UFENCE_WAIT_OP_EQ", ufence::OP_EQ.into()),
        ("DRM_XE_UFENCE_WAIT_OP_NEQ", ufence::OP_NEQ.into()),
        ("DRM_XE_UFENCE_WAIT_OP_GT", ufence::OP_GT.into()),
        ("DRM_XE_UFENCE_WAIT_OP_GTE", ufence::OP_GTE.into()),
        ("DRM_XE_UFENCE_WAIT_OP_LT", ufence::OP_LT.into()),
        ("DRM_XE_UFENCE_WAIT_OP_LTE", ufence::OP_LTE.into()),
        (
            "DRM_XE_UFENCE_WAIT_FLAG_ABSTIME",
            ufence::FLAG_ABSTIME.into(),
        ),
    ];
    check_constants(&[H], want);
}

/// The handle of a syncobj sits at the start of the union, so the
/// kernel reads it from the low 32 bits of the field on any endianness.
#[test]
fn sync_handle_sits_at_the_union_start() {
    let s = Sync::timeline(7, 3, true);
    assert_eq!(core::mem::offset_of!(Sync, target), 16);
    // SAFETY: plain integers.
    assert_eq!(unsafe { s.target.handle }, 7);
    assert_eq!(s.flags, sync::FLAG_SIGNAL);
    assert_eq!(s.timeline_value, 3);
}
