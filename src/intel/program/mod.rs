//! Intel kernel programs: the zebin `ocloc` builds from `kernels/src/all.cl`
//! (`scripts/build-kernels.sh`, `kernels/bin/intel/<device>-emulated.bin`).
//!
//! A zebin is an ELF64 file for `EM_INTELGT` with one `.text.<kernel>`
//! section of ISA per kernel and a `.ze_info` section of YAML metadata
//! (execution environment, payload layout). [`zebin`] reads the ELF level,
//! [`zeinfo`] the metadata (through the YAML subset in [`yaml`]); both
//! cite the public spec they follow. Only kernels built with
//! `-cl-intel-greater-than-4GB-buffer-required` (stateless A64 buffers) and
//! without scratch, SLM or linking pass; everything else is
//! [`Error::BadBinary`].
//!
//! [`Program`] is what the driver keeps: per kernel the ISA, SIMD width,
//! register count, where each argument goes in the cross-thread payload
//! ([`Kernel::payload`] fills it) and the per-thread local id layout.

mod yaml;
mod zebin;
mod zeinfo;

// Its ELF writer builds the Intel driver's test programs too.
#[cfg(test)]
pub(crate) mod tests;

pub(crate) use zebin::Target;

use crate::runtime::error::{Error, Result};

fn invalid(what: String) -> Error {
    Error::InvalidArgument(what)
}

// The model `zeinfo` reads `.ze_info` into (names and meanings: ZE Info,
// see `zeinfo`).

/// An implicit argument the runtime fills in the payload (ZE Info,
/// "Supported argument types"). The three-component ones are `int32x3`;
/// a payload entry of size 4 or 8 holds only `.x` or `.x, .y`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Implicit {
    /// `global_id_offset`: the global work offset (0 for every numerobis launch).
    GlobalIdOffset,
    /// `local_size`: work items per group.
    LocalSize,
    /// `enqueued_local_size`: the group size the launch asked for
    /// (`get_enqueued_local_size`); equal to `LocalSize` for uniform groups.
    EnqueuedLocalSize,
    /// `group_count`: groups in each dimension.
    GroupCount,
    /// `global_size`: work items in each dimension.
    GlobalSize,
    /// `work_dimensions` (`int32`): the number of launch dimensions.
    WorkDimensions,
}

/// What a payload slot holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Slot {
    /// `arg_bypointer`, `addrmode: stateless`: the 64-bit GPU address of
    /// kernel argument `index`.
    Pointer {
        index: u32,
    },
    /// `arg_byvalue`: bytes `source_offset..source_offset + size` of kernel
    /// argument `index` (`source_offset` is 0 unless the argument is a
    /// flattened aggregate).
    Value {
        index: u32,
        source_offset: u32,
    },
    Implicit(Implicit),
}

/// One `payload_arguments` entry: where a slot sits in the cross-thread
/// payload. Offsets count from the start of the payload, inline data
/// included (ZE Info, `cross_thread_load_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Placement {
    pub(crate) offset: u32,
    pub(crate) size: u32,
    pub(crate) slot: Slot,
}

/// Per-thread payload (ZE Info, "Per Thread Payload Arguments").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PerThread {
    /// No per-thread data: the kernel reads no local ids.
    None,
    /// `local_id`: `int16 x simd x dims`, each dimension GRF aligned;
    /// resolved by [`Kernel::local_ids`].
    LocalIds { offset: u32, size: u32 },
    /// `packed_local_ids` (SIMD1 only): `int16x3`, x, y, z.
    PackedLocalIds { offset: u32, size: u32 },
}

/// `thread_scheduling_mode`: the suggested thread arbitration policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThreadScheduling {
    AgeBased,
    RoundRobin,
    RoundRobinStall,
}

/// The container's `l1_cache_policy` (ZE Info, "Supported L1 caching policy").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum L1CachePolicy {
    /// `wbp`: write bypass.
    WriteBypass,
    /// `uc`
    Uncached,
    /// `wb`
    WriteBack,
    /// `wt`
    WriteThrough,
    /// `ws`
    WriteStreaming,
}

/// The `execution_env` attributes a launch depends on. Defaults are the
/// spec's.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the spec's flags, one field each"
)]
pub(crate) struct ExecEnv {
    /// `simd_size`: 1, 8, 16 or 32.
    pub(crate) simd: u32,
    /// `grf_count`: registers per thread.
    pub(crate) grf_count: u32,
    pub(crate) barrier_count: u32,
    /// `inline_data_payload_size`: bytes at the start of the payload that go
    /// in the walker's inline data (0: none).
    pub(crate) inline_data_size: u32,
    /// `cross_thread_load_size`: end of the payload that is in GRFs at kernel
    /// entry (0: all of it).
    pub(crate) cross_thread_load_size: u32,
    pub(crate) offset_to_skip_per_thread_data_load: u32,
    pub(crate) offset_to_skip_set_ffid_gp: u32,
    /// `required_sub_group_size` (0: none).
    pub(crate) required_sub_group_size: u32,
    /// `required_work_group_size`, `None` for the default `[0, 0, 0]`.
    pub(crate) required_work_group_size: Option<[u32; 3]>,
    /// `work_group_walk_order_dimensions`, one of the documented orders.
    pub(crate) walk_order: [u8; 3],
    /// `eu_thread_count` (0: derive it from `grf_count`).
    pub(crate) eu_thread_count: u32,
    /// `generate_local_id`: the hardware generates the local ids.
    pub(crate) generate_local_id: bool,
    pub(crate) has_4gb_buffers: bool,
    pub(crate) has_dpas: bool,
    pub(crate) has_global_atomics: bool,
    pub(crate) has_no_stateless_write: bool,
    pub(crate) has_lsc_stores_with_non_default_l1_cache_controls: bool,
    pub(crate) disable_mid_thread_preemption: bool,
    pub(crate) require_disable_eufusion: bool,
    pub(crate) thread_scheduling: Option<ThreadScheduling>,
}

/// One kernel's metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KernelInfo {
    pub(crate) name: String,
    pub(crate) env: ExecEnv,
    /// `payload_arguments`, in file order, non-overlapping.
    pub(crate) payload: Vec<Placement>,
    pub(crate) per_thread: PerThread,
}

/// The whole `.ze_info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ZeInfo {
    /// `version`, as `(major, minor)`.
    pub(crate) version: (u32, u32),
    pub(crate) kernels: Vec<KernelInfo>,
    pub(crate) l1_cache_policy: Option<L1CachePolicy>,
}

/// An explicit argument value for [`Kernel::payload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Word {
    /// A GPU virtual address, for a [`Slot::Pointer`].
    Ptr(u64),
    /// 32 bits, for a [`Slot::Value`] (a `uint`, `int` or `float`).
    B32(u32),
}

/// The launch shape the implicit arguments describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dispatch {
    /// Work groups per dimension.
    pub(crate) groups: [u32; 3],
    /// Work items per group and dimension.
    pub(crate) group: [u32; 3],
    /// Dimensions in use, 1 to 3; the others have one group of one item.
    pub(crate) dims: u32,
}

/// Where the local ids sit in one thread's per-thread data: for each
/// dimension `d < dims`, `simd` little-endian `u16`s (one per lane) at
/// `offset + d * stride`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalIdLayout {
    pub(crate) offset: u32,
    pub(crate) dims: u32,
    /// Bytes from one dimension's ids to the next: `row` rounded up to a GRF.
    pub(crate) stride: u32,
    /// Bytes of ids per dimension, `2 * simd`.
    pub(crate) row: u32,
}

/// One kernel of a [`Program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Kernel {
    info: KernelInfo,
    isa: Vec<u8>,
}

impl Kernel {
    /// The kernel symbol (`nb_convert`, ...).
    pub(crate) fn name(&self) -> &str {
        &self.info.name
    }

    /// The instructions of `.text.<name>`; the kernel starts at offset 0
    /// (elf.md, "ZE symbols": the kernel symbol points to offset 0).
    pub(crate) fn isa(&self) -> &[u8] {
        &self.isa
    }

    /// The execution environment (SIMD width, GRF count, flags).
    pub(crate) fn env(&self) -> &ExecEnv {
        &self.info.env
    }

    pub(crate) fn simd(&self) -> u32 {
        self.info.env.simd
    }

    pub(crate) fn grf_count(&self) -> u32 {
        self.info.env.grf_count
    }

    /// Every payload slot, explicit and implicit.
    pub(crate) fn placements(&self) -> &[Placement] {
        &self.info.payload
    }

    /// Cross-thread payload bytes, inline data included: the end of the
    /// last slot, each slot's allocation aligned to 4 (ZE Info, `size`).
    /// The encoder rounds it up to what the walker loads.
    pub(crate) fn payload_size(&self) -> u32 {
        self.info
            .payload
            .iter()
            .map(|p| (p.offset + p.size).next_multiple_of(4))
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn per_thread(&self) -> PerThread {
        self.info.per_thread
    }

    /// Per-thread payload bytes before GRF rounding (0 without local ids).
    pub(crate) fn per_thread_size(&self) -> u32 {
        match self.info.per_thread {
            PerThread::None => 0,
            PerThread::LocalIds { offset, size } | PerThread::PackedLocalIds { offset, size } => {
                offset + size
            }
        }
    }

    /// The `local_id` layout on a device with `grf_bytes`-byte registers
    /// (`None` when the kernel has no `local_id` argument).
    ///
    /// ZE Info gives `local_id` as `int16 x simd x dims` with each
    /// dimension GRF aligned, and the size as what is programmed (64, 128,
    /// 192 bytes for x, xy, xyz at SIMD32). Whether the last dimension's
    /// padding counts is not said; both readings are accepted, and they
    /// never give the same size for different `dims`.
    ///
    /// # Errors
    ///
    /// [`Error::BadBinary`] if the size fits neither reading for 1 to 3
    /// dimensions, or `grf_bytes` is 0.
    pub(crate) fn local_ids(&self, grf_bytes: u32) -> Result<Option<LocalIdLayout>> {
        let PerThread::LocalIds { offset, size } = self.info.per_thread else {
            return Ok(None);
        };
        if grf_bytes == 0 {
            return Err(Error::BadBinary("GRF size 0".into()));
        }
        // open: zeinfo.md does not say whether `size` includes the last
        // dimension's GRF padding. Both readings are accepted (they never
        // collide); a third would be rejected, not guessed.
        let row = 2 * self.info.env.simd;
        let stride = row.next_multiple_of(grf_bytes);
        (1..=3)
            .find(|&n| size == n * stride || size == (n - 1) * stride + row)
            .map(|dims| {
                Some(LocalIdLayout {
                    offset,
                    dims,
                    stride,
                    row,
                })
            })
            .ok_or_else(|| {
                Error::BadBinary(format!(
                    "{}: local_id size {size} at SIMD{} with {grf_bytes}-byte GRFs",
                    self.info.name, self.info.env.simd
                ))
            })
    }

    /// The cross-thread payload for one launch: `args` are the kernel's
    /// explicit arguments by index (a [`Word::Ptr`] per buffer, a
    /// [`Word::B32`] per 32-bit value), the implicit slots come from `d`
    /// (`global_id_offset` is always 0). Arguments the compiler dropped
    /// because the kernel never reads them have no slot and are ignored.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when a slot's argument is missing or of
    /// the wrong kind, `d` has 0 or more than 3 dimensions, an empty or
    /// overflowing size, unused dimensions other than 1, or a group size
    /// other than the kernel's `required_work_group_size`.
    pub(crate) fn payload(&self, args: &[Word], d: &Dispatch) -> Result<Vec<u8>> {
        let name = &self.info.name;
        let dims = d.dims as usize;
        let shape_ok = (1..=3).contains(&dims)
            && d.groups.iter().chain(&d.group).all(|&v| v > 0)
            && d.groups[dims..]
                .iter()
                .chain(&d.group[dims..])
                .all(|&v| v == 1);
        if !shape_ok {
            return Err(invalid(format!("{name}: launch shape {d:?}")));
        }
        if self
            .info
            .env
            .required_work_group_size
            .is_some_and(|r| r != d.group)
        {
            return Err(invalid(format!(
                "{name}: group {:?}, the kernel requires {:?}",
                d.group, self.info.env.required_work_group_size
            )));
        }
        let mut global = [0u32; 3];
        for i in 0..3 {
            global[i] = d.groups[i]
                .checked_mul(d.group[i])
                .ok_or_else(|| invalid(format!("{name}: global size overflows")))?;
        }
        let mut out = vec![0u8; self.payload_size() as usize];
        for p in &self.info.payload {
            let arg = |index: u32| {
                args.get(index as usize)
                    .copied()
                    .ok_or_else(|| invalid(format!("{name}: argument {index} missing")))
            };
            let mut bytes = [0u8; 12];
            let src: &[u8] = match p.slot {
                Slot::Pointer { index } => match arg(index)? {
                    Word::Ptr(va) => {
                        bytes[..8].copy_from_slice(&va.to_le_bytes());
                        &bytes[..8]
                    }
                    Word::B32(_) => {
                        return Err(invalid(format!("{name}: argument {index} is a buffer")));
                    }
                },
                Slot::Value {
                    index,
                    source_offset,
                } => match arg(index)? {
                    Word::B32(v) => {
                        bytes[..4].copy_from_slice(&v.to_le_bytes());
                        let at = source_offset as usize;
                        bytes
                            .get(at..at + p.size as usize)
                            .filter(|_| at + p.size as usize <= 4)
                            .ok_or_else(|| {
                                invalid(format!(
                                    "{name}: argument {index} has {} bytes at {at}, not 32 bits",
                                    p.size
                                ))
                            })?
                    }
                    Word::Ptr(_) => {
                        return Err(invalid(format!("{name}: argument {index} is a value")));
                    }
                },
                Slot::Implicit(i) => {
                    let v = match i {
                        Implicit::GlobalIdOffset => [0; 3],
                        Implicit::LocalSize | Implicit::EnqueuedLocalSize => d.group,
                        Implicit::GroupCount => d.groups,
                        Implicit::GlobalSize => global,
                        Implicit::WorkDimensions => [d.dims, 0, 0],
                    };
                    for (c, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(v) {
                        c.copy_from_slice(&x.to_le_bytes());
                    }
                    &bytes[..p.size as usize]
                }
            };
            let at = p.offset as usize;
            out[at..at + src.len()].copy_from_slice(src);
        }
        Ok(out)
    }
}

/// A parsed zebin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Program {
    kernels: Vec<Kernel>,
    target: Target,
    version: (u32, u32),
    l1_cache_policy: Option<L1CachePolicy>,
}

impl Program {
    /// Parses a zebin: its ELF sections, `.ze_info` and kernels.
    ///
    /// # Errors
    ///
    /// [`Error::BadBinary`] for anything but a zebin whose kernels all run
    /// as stateless A64 code without linking, scratch or SLM, and whose
    /// `.text.<name>` sections and `.ze_info` kernels match one to one.
    pub(crate) fn parse(image: &[u8]) -> Result<Program> {
        let bin = zebin::read(image)?;
        let info = zeinfo::parse(bin.ze_info)?;
        if let Some((name, _)) = bin
            .texts
            .iter()
            .find(|(t, _)| !info.kernels.iter().any(|k| k.name == *t))
        {
            return Err(Error::BadBinary(format!(
                ".text.{name}: no kernel of that name in .ze_info"
            )));
        }
        let kernels = info
            .kernels
            .into_iter()
            .map(|k| {
                let isa = bin
                    .texts
                    .iter()
                    .find(|(t, _)| *t == k.name)
                    .ok_or_else(|| Error::BadBinary(format!("{}: no .text section", k.name)))?
                    .1
                    .to_vec();
                Ok(Kernel { info: k, isa })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Program {
            kernels,
            target: bin.target,
            version: info.version,
            l1_cache_policy: info.l1_cache_policy,
        })
    }

    /// The kernel called `symbol`.
    pub(crate) fn kernel(&self, symbol: &str) -> Option<&Kernel> {
        self.kernels.iter().find(|k| k.info.name == symbol)
    }

    pub(crate) fn has_kernel(&self, symbol: &str) -> bool {
        self.kernel(symbol).is_some()
    }

    pub(crate) fn kernels(&self) -> &[Kernel] {
        &self.kernels
    }

    /// What the binary was built for (`.note.intelgt.compat`).
    pub(crate) fn target(&self) -> &Target {
        &self.target
    }

    /// The `.ze_info` version, `(major, minor)`.
    pub(crate) fn version(&self) -> (u32, u32) {
        self.version
    }

    /// The container's `l1_cache_policy`, if it states one.
    pub(crate) fn l1_cache_policy(&self) -> Option<L1CachePolicy> {
        self.l1_cache_policy
    }
}
