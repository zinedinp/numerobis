//! Xe-LP: the GPGPU pipe of the render engine (TGL PRM).
//!
//! Prologue: the flushes `PIPELINE_SELECT` and `STATE_BASE_ADDRESS` ask for
//! (TGL Vol 2a pp. 1131, 1256), `PIPELINE_SELECT` GPGPU,
//! `STATE_BASE_ADDRESS`, a stalling `PIPE_CONTROL` before
//! `MEDIA_VFE_STATE` (TGL Vol 9 p. 322), `MEDIA_VFE_STATE`, the start
//! timestamp. Per launch: `MEDIA_STATE_FLUSH` (before new interface
//! descriptors, TGL Vol 2a p. 677), `MEDIA_INTERFACE_DESCRIPTOR_LOAD`,
//! `MEDIA_CURBE_LOAD` or indirect data, `GPGPU_WALKER`.

use super::{
    Fence, Launch, Out, PayloadOrder, PerThread, Shape, Target, invalid, local_ids, pipe_control,
    round_up, unsupported,
};
use crate::intel::cmd::gen12::{
    GpgpuWalker, InterfaceDescriptorData, MediaCurbeLoad, MediaInterfaceDescriptorLoad,
    MediaStateFlush, MediaVfeState, Pipeline, PipelineSelect, Rounding, Simd, StateBaseAddress, pc,
};
use crate::intel::cmd::{Base, PipeControl, PostSync, Size};
use crate::intel::platform::Platform;
use crate::runtime::error::Result;

/// The URB the VFE may use, in 32-byte registers: 32 KiB (TGL Vol 2a
/// p. 698, "The total URB allocation size cannot be greater than 32 KB").
const URB_REGISTERS: u32 = 1024;
/// The first 64 URB entries hold interface descriptors (TGL Vol 2a p. 698).
const URB_DESCRIPTORS: u32 = 64;
/// Bytes per register.
const GRF: usize = 32;

/// A launch's thread payload: cross-thread data, then each thread's data.
struct Payload {
    bytes: Vec<u8>,
    per_thread_registers: u32,
    cross_thread_registers: u32,
}

pub(super) fn encode(
    platform: &Platform,
    target: &Target,
    launches: &[Launch<'_>],
    shapes: &[Shape],
    fence: &Fence,
    out: &mut Out,
) -> Result<()> {
    let mocs = platform.mocs()?;
    let payloads = launches
        .iter()
        .zip(shapes)
        .map(|(launch, shape)| payload(platform, launch, shape))
        .collect::<Result<Vec<_>>>()?;
    let vfe = vfe_state(platform, target, launches, &payloads)?;

    // A render context may still be in the 3D pipeline: flush render
    // target, depth and HDC with a stall first (TGL Vol 2a p. 1131).
    let render = if target.render {
        pc::RENDER_TARGET_CACHE_FLUSH
    } else {
        0
    };
    if target.render {
        out.emit(
            &PipeControl::flags(
                pc::HDC_PIPELINE_FLUSH,
                pc::CS_STALL | render | pc::DEPTH_CACHE_FLUSH,
            )
            .pack(),
        );
    }
    out.emit(
        &PipelineSelect {
            pipeline: Pipeline::Gpgpu,
        }
        .pack(),
    );
    // CS stall, render target flush and HDC flush before STATE_BASE_ADDRESS
    // in GPGPU mode (TGL Vol 2a p. 1256); the render target flush is not
    // allowed on a compute engine (p. 1120).
    out.emit(&PipeControl::flags(pc::HDC_PIPELINE_FLUSH, pc::CS_STALL | render).pack());
    out.emit(&state_base_address(target.window, mocs).pack());
    out.emit(&PipeControl::flags(0, pc::CS_STALL).pack());
    out.emit(&vfe.pack());
    out.emit(&pipe_control(0, pc::CS_STALL, PostSync::Timestamp, fence.start).pack());

    for (i, ((launch, shape), payload)) in launches.iter().zip(shapes).zip(&payloads).enumerate() {
        if i > 0 && launch.after_previous {
            out.emit(&PipeControl::flags(pc::HDC_PIPELINE_FLUSH, pc::CS_STALL).pack());
        }
        dispatch(launch, shape, payload, out)?;
    }
    out.emit(&MediaStateFlush::default().pack());
    end(fence, out);
    Ok(())
}

/// One launch: its descriptor and payload into the state, then
/// `MEDIA_STATE_FLUSH`, `MEDIA_INTERFACE_DESCRIPTOR_LOAD`, the CURBE load
/// if the payload goes that way, and `GPGPU_WALKER`.
fn dispatch(launch: &Launch<'_>, shape: &Shape, payload: &Payload, out: &mut Out) -> Result<()> {
    let kernel = launch.kernel;
    let descriptor = InterfaceDescriptorData {
        kernel_start: u64::from(kernel.isa_offset),
        preemption_disable: false,
        denorms_by_kernel: true,
        single_program_flow: false,
        high_priority: false,
        alternate_float: false,
        sampler_pointer: 0,
        sampler_count: 0,
        binding_table_pointer: 0,
        binding_table_count: 0,
        per_thread_registers: payload.per_thread_registers,
        constant_offset: 0,
        rounding: Rounding::Rtne,
        barrier: kernel.barrier,
        slm: shape.slm,
        over_dispatch: 0,
        threads: shape.threads,
        cross_thread_registers: payload.cross_thread_registers,
    };
    let descriptor_offset = out.state(&le_bytes(&descriptor.pack()), 64)?;
    let length = u32::try_from(payload.bytes.len()).map_err(|_| invalid("payload"))?;
    let data_offset = if length == 0 {
        0
    } else {
        out.state(&payload.bytes, round_up(payload.bytes.len(), 64))?
    };
    out.emit(&MediaStateFlush::default().pack());
    out.emit(
        &MediaInterfaceDescriptorLoad {
            length: 32,
            offset: descriptor_offset,
        }
        .pack(),
    );
    let (indirect_length, indirect_offset) = match kernel.order {
        PayloadOrder::CrossThreadFirst => {
            if length != 0 {
                out.emit(
                    &MediaCurbeLoad {
                        length,
                        offset: data_offset,
                    }
                    .pack(),
                );
            }
            (0, 0)
        }
        PayloadOrder::PerThreadFirst => {
            // Indirect Data Start Address covers 0..512 MiB, bits 31:29 MBZ
            // (TGL Vol 2a p. 466).
            if data_offset >= 1 << 29 {
                return Err(invalid("indirect data beyond 512 MiB into the window"));
            }
            (length, data_offset)
        }
    };
    let simd = Simd::of(kernel.simd).ok_or_else(|| invalid("SIMD"))?;
    out.emit(
        &GpgpuWalker {
            interface_descriptor: 0,
            indirect_length,
            indirect_offset,
            simd,
            threads: [shape.threads, 1, 1],
            start: [0; 3],
            groups: launch.groups,
            right_mask: shape.last_mask,
            bottom_mask: u32::MAX >> (32 - kernel.simd),
        }
        .pack(),
    );
    Ok(())
}

/// The end: flush the data port and L3, write the end timestamp, then the
/// sequence number once that write is done (Pipe Control Flush Enable).
fn end(fence: &Fence, out: &mut Out) {
    out.emit(
        &pipe_control(
            pc::HDC_PIPELINE_FLUSH,
            pc::CS_STALL | pc::DC_FLUSH,
            PostSync::Timestamp,
            fence.end,
        )
        .pack(),
    );
    out.emit(
        &pipe_control(
            0,
            pc::CS_STALL | pc::PIPE_CONTROL_FLUSH,
            PostSync::Immediate(fence.seqno),
            fence.seqno_va,
        )
        .pack(),
    );
}

/// Every base at the window, every size the largest, with `mocs`.
fn state_base_address(window: u64, mocs: u8) -> StateBaseAddress {
    let base = Base {
        address: window,
        mocs,
        modify: true,
    };
    StateBaseAddress {
        general: base,
        stateless_mocs: mocs,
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

/// Lays out one launch's payload: the cross-thread data padded to whole
/// registers, then each thread's local IDs. In CURBE and in indirect data
/// the cross-thread part comes first and each dispatch takes the next
/// per-thread part (TGL Vol 2d p. 650; Vol 9 pp. 318-319).
fn payload(platform: &Platform, launch: &Launch<'_>, shape: &Shape) -> Result<Payload> {
    let kernel = launch.kernel;
    if kernel.inline_bytes != 0 {
        return Err(invalid("Xe-LP walkers have no inline data"));
    }
    let cross = round_up(launch.cross_thread.len(), GRF);
    let mut bytes = launch.cross_thread.to_vec();
    bytes.resize(cross, 0);
    let dims = match kernel.per_thread {
        PerThread::None => 0,
        PerThread::LocalIds { dims } => usize::from(dims),
    };
    for thread in 0..shape.threads {
        bytes.extend(local_ids(launch.local, dims, kernel.simd, thread, GRF));
    }
    let registers = |n: usize| u32::try_from(n / GRF).map_err(|_| invalid("payload"));
    let cross_thread_registers = registers(cross)?;
    let per_thread_registers = registers((bytes.len() - cross) / shape.threads as usize)?;
    // DW5 31:16 is 0..=63, DW7 7:0 0..=127 (TGL Vol 2d pp. 650, 652); R0
    // and both parts must fit into the thread's registers (TGL Vol 9 p. 97).
    if per_thread_registers > 63
        || cross_thread_registers > 127
        || 1 + per_thread_registers + cross_thread_registers > platform.grf_count
    {
        return Err(unsupported(
            platform,
            "thread payload larger than the registers",
        ));
    }
    if kernel.order == PayloadOrder::PerThreadFirst
        && cross_thread_registers > 0
        && per_thread_registers == 0
    {
        // Cross-thread data without per-thread data works only with CURBE
        // (TGL Vol 2d p. 650).
        return Err(invalid("indirect cross-thread data needs per-thread data"));
    }
    if kernel.order == PayloadOrder::CrossThreadFirst {
        bytes.resize(round_up(bytes.len(), 64), 0);
    }
    Ok(Payload {
        bytes,
        per_thread_registers,
        cross_thread_registers,
    })
}

/// `MEDIA_VFE_STATE` for every launch of the batch: the URB entry holds the
/// largest indirect payload, the CURBE the largest CURBE payload, and as
/// many entries as fit (TGL Vol 2a pp. 696-698).
fn vfe_state(
    platform: &Platform,
    target: &Target,
    launches: &[Launch<'_>],
    payloads: &[Payload],
) -> Result<MediaVfeState> {
    let mut entry = 1;
    let mut curbe = 0;
    for (launch, payload) in launches.iter().zip(payloads) {
        let registers =
            u32::try_from(payload.bytes.len().div_ceil(GRF)).map_err(|_| invalid("payload"))?;
        match launch.kernel.order {
            PayloadOrder::PerThreadFirst => entry = entry.max(registers),
            PayloadOrder::CrossThreadFirst => curbe = curbe.max(registers),
        }
    }
    // Each entry takes whole 64-byte units.
    let footprint = entry.next_multiple_of(2);
    let free = URB_REGISTERS.saturating_sub(URB_DESCRIPTORS + curbe);
    let entries = (free / footprint).min(128);
    if entries == 0 {
        return Err(unsupported(platform, "payload larger than the URB"));
    }
    Ok(MediaVfeState {
        scratch_pointer: 0,
        stack_size: 0,
        per_thread_scratch: 0,
        max_threads: target.max_threads,
        urb_entries: entries,
        legacy_dispatch: false,
        dispatch_load_balance: false,
        max_dual_subslices: 0,
        urb_entry_size: entry,
        curbe_size: curbe,
    })
}

fn le_bytes(dws: &[u32]) -> Vec<u8> {
    dws.iter().flat_map(|dw| dw.to_le_bytes()).collect()
}
