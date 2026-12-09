//! Xe-HPG: the compute pipe (ACM PRM).
//!
//! Prologue: on the render engine the flush before leaving 3D (ACM Vol 2a
//! p. 1166), `PIPELINE_SELECT` GPGPU (with systolic mode if a kernel needs
//! it), a flush before changing the coherency mode (p. 1306),
//! `STATE_COMPUTE_MODE`, `STATE_BASE_ADDRESS`, `CFE_STATE`, the start
//! timestamp. Per launch one `COMPUTE_WALKER`; between dependent launches
//! a `PIPE_CONTROL` with HDC pipeline and untyped L1 flush (p. 485).

use super::{
    Fence, Launch, Out, PerThread, Shape, Target, invalid, pipe_control, round_up, unsupported,
};
use crate::intel::cmd::gen12::{Pipeline, Rounding, Simd, pc as pc12};
use crate::intel::cmd::gen125::{
    CfeState, ComputeWalker, InterfaceDescriptorData, L1Cache, PipelineSelect, PostsyncData,
    StateBaseAddress, StateComputeMode, pc,
};
use crate::intel::cmd::{Base, PipeControl, PostSync, Size};
use crate::intel::platform::Platform;
use crate::runtime::error::Result;

/// HDC pipeline and untyped L1 flush: what a walker needs before it reads
/// an earlier walker's writes (ACM Vol 2a p. 485; the untyped flush needs
/// the HDC flush, p. 1156).
const DATAPORT_FLUSH: u32 = pc12::HDC_PIPELINE_FLUSH | pc::UNTYPED_DATAPORT_FLUSH;

/// `Force Non-Coherent` = 2: CPU-GPU coherency is not supported, so the
/// driver must force it off (ACM Vol 2a p. 1306).
const FORCE_GPU_NON_COHERENT: u32 = 2;

/// `Over Dispatch Control` = 2, the default "Normal" (ACM Vol 2a p. 472).
const OVER_DISPATCH_NORMAL: u32 = 2;

pub(super) fn encode(
    platform: &Platform,
    target: &Target,
    launches: &[Launch<'_>],
    shapes: &[Shape],
    fence: &Fence,
    out: &mut Out,
) -> Result<()> {
    let mocs = platform.mocs()?;
    let systolic = launches.iter().any(|launch| launch.kernel.systolic);
    if target.render {
        out.emit(
            &PipeControl::flags(
                pc12::HDC_PIPELINE_FLUSH,
                pc12::CS_STALL | pc12::RENDER_TARGET_CACHE_FLUSH | pc12::DEPTH_CACHE_FLUSH,
            )
            .pack(),
        );
    }
    out.emit(
        &PipelineSelect {
            pipeline: Pipeline::Gpgpu,
            systolic,
        }
        .pack(),
    );
    out.emit(&PipeControl::flags(DATAPORT_FLUSH, pc12::CS_STALL | pc12::DC_FLUSH).pack());
    out.emit(
        &StateComputeMode {
            large_grf: false,
            force_non_coherent: FORCE_GPU_NON_COHERENT,
        }
        .pack(),
    );
    out.emit(&state_base_address(target.window, mocs).pack());
    out.emit(
        &CfeState {
            scratch_surface: 0,
            max_threads: target.max_threads,
            over_dispatch: OVER_DISPATCH_NORMAL,
            single_slice: false,
            over_dispatch_disable: false,
            fused_dispatch: false,
        }
        .pack(),
    );
    out.emit(&pipe_control(0, pc12::CS_STALL, PostSync::Timestamp, fence.start).pack());

    for (i, (launch, shape)) in launches.iter().zip(shapes).enumerate() {
        if i > 0 && launch.after_previous {
            out.emit(&PipeControl::flags(DATAPORT_FLUSH, pc12::CS_STALL).pack());
        }
        let walker = walker(platform, launch, shape, out)?;
        out.emit(&walker.pack());
    }

    out.emit(
        &pipe_control(
            DATAPORT_FLUSH,
            pc12::CS_STALL | pc12::DC_FLUSH,
            PostSync::Timestamp,
            fence.end,
        )
        .pack(),
    );
    out.emit(
        &pipe_control(
            0,
            pc12::CS_STALL | pc12::PIPE_CONTROL_FLUSH,
            PostSync::Immediate(fence.seqno),
            fence.seqno_va,
        )
        .pack(),
    );
    Ok(())
}

/// Every base at the window, every size the largest, with `mocs`; the
/// untyped L1 caches reads and lets writes bypass (the default policy).
fn state_base_address(window: u64, mocs: u8) -> StateBaseAddress {
    let base = Base {
        address: window,
        mocs,
        modify: true,
    };
    StateBaseAddress {
        general: base,
        l1_cache: L1Cache::WriteBypass,
        stateless_mocs: mocs,
        stateless_compression: false,
        stateless_modify: true,
        surface: base,
        dynamic: base,
        indirect: base,
        instruction: base,
        general_size: Size::MAX,
        dynamic_size: Size::MAX,
        indirect_size: Size::MAX,
        instruction_size: Size::MAX,
        bindless_surface: Base::default(),
        bindless_surface_size: 0,
        bindless_sampler: Base::default(),
        bindless_sampler_size: 0,
    }
}

/// The walker of one launch; its indirect data goes into the state.
fn walker(
    platform: &Platform,
    launch: &Launch<'_>,
    shape: &Shape,
    out: &mut Out,
) -> Result<ComputeWalker> {
    let kernel = launch.kernel;
    let simd = Simd::of(kernel.simd).ok_or_else(|| invalid("SIMD"))?;

    // The first `inline_bytes` of the cross-thread data travel in the
    // command (ACM Vol 2a p. 494), the rest as indirect data, which the
    // kernel loads from the address in R0 (p. 487).
    let inline_bytes = kernel.inline_bytes as usize;
    if inline_bytes != 0 && kernel.inline_bytes != platform.inline_bytes {
        return Err(invalid("inline data size"));
    }
    let data = launch.cross_thread;
    let split = inline_bytes.min(data.len());
    let mut inline = [0u32; 8];
    for (dw, chunk) in inline.iter_mut().zip(data[..split].chunks(4)) {
        let mut bytes = [0; 4];
        bytes[..chunk.len()].copy_from_slice(chunk);
        *dw = u32::from_le_bytes(bytes);
    }
    let rest = &data[split..];
    let (indirect_length, indirect_offset) = if rest.is_empty() {
        (0, 0)
    } else {
        // A multiple of 64 bytes, at most 2^17 (p. 487).
        let length = round_up(rest.len(), 64);
        let offset = out.state(rest, length)?;
        let length = u32::try_from(length)
            .ok()
            .filter(|&n| n <= 1 << 17)
            .ok_or_else(|| invalid("indirect data larger than 128 KiB"))?;
        (length, offset)
    };

    // The walker generates the local IDs (p. 488): that needs, with Walk
    // Order 012, power-of-two X and Y sizes (a non-power-of-two dimension
    // must have the lowest priority, Z).
    let (generate_local_id, emit_local) = match kernel.per_thread {
        PerThread::None => (false, 0),
        PerThread::LocalIds { dims } => {
            if !launch.local[0].is_power_of_two() || !launch.local[1].is_power_of_two() {
                return Err(unsupported(
                    platform,
                    "local IDs for a local size with non-power-of-two X or Y",
                ));
            }
            (true, (1 << dims) - 1)
        }
    };

    Ok(ComputeWalker {
        systolic: kernel.systolic,
        indirect_length,
        indirect_offset,
        simd,
        generate_local_id,
        emit_local,
        emit_inline: inline_bytes != 0,
        walk_order: 0,
        message_simd: simd,
        execution_mask: shape.last_mask,
        local: launch.local,
        groups: launch.groups,
        start: [0; 3],
        descriptor: InterfaceDescriptorData {
            kernel_start: kernel.isa_offset,
            preemption_disable: false,
            denorms_by_kernel: true,
            single_program_flow: false,
            alternate_float: false,
            sampler_pointer: 0,
            sampler_count: 0,
            binding_table_pointer: 0,
            binding_table_count: 0,
            btd: false,
            barriers: u32::from(kernel.barrier),
            dispatch_size: 0,
            rounding: Rounding::Rtne,
            slm: shape.slm,
            threads: shape.threads,
            preferred_slm: 0,
        },
        post_sync: PostsyncData::NONE,
        inline,
    })
}
