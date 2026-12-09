//! The `.ze_info` metadata of a zebin, read into what the encoder needs.
//!
//! Attribute names, types, defaults and meanings are facts from the ZE Info
//! spec in the intel-graphics-compiler repository,
//! `IGC/ZEBinWriter/zebin/spec/zeinfo.md` ("ZE Info" below; tables
//! "Container", "Kernel Attributes", "Supported attributes in execution
//! environment", "Supported attributes in payload arguments", "Supported
//! argument types", "Per Thread Payload Arguments", "Per Thread Memory
//! Buffer"), and `version.md` next to it ("ZEBIN Version").
//!
//! Only kernels the raw driver can run without extra setup pass: stateless
//! A64 buffers, no scratch, no SLM, no printf, assert, sync or implicit-args
//! buffers, no images, samplers or binding tables, no stack or indirect
//! calls. Every attribute is either understood or fails closed with
//! [`Error::BadBinary`]; so are unknown keys.

use super::yaml::{self, Value};
use super::{
    ExecEnv, Implicit, KernelInfo, L1CachePolicy, PerThread, Placement, Slot, ThreadScheduling,
    ZeInfo,
};
use crate::runtime::error::{Error, Result};

fn bad(what: impl Into<String>) -> Error {
    Error::BadBinary(what.into())
}

/// The ZE Info major version this reader follows ("ZEBIN Version": the
/// major number changes with non-backward-compatible changes).
const MAJOR: u32 = 1;

/// Sanity bound on payload and per-thread offsets: far above any real
/// payload (a few hundred bytes), low enough that sizes never overflow.
const MAX_PAYLOAD: u32 = 1 << 20;

/// A mapping's entries with a key check: anything not in `known` fails.
struct Fields<'a> {
    what: String,
    entries: &'a [(String, Value)],
}

impl<'a> Fields<'a> {
    fn new(v: &'a Value, what: impl Into<String>, known: &[&str]) -> Result<Fields<'a>> {
        let what = what.into();
        let entries = v.map(&what)?;
        if let Some((k, _)) = entries.iter().find(|(k, _)| !known.contains(&k.as_str())) {
            return Err(bad(format!("{what}: unsupported attribute `{k}`")));
        }
        Ok(Fields { what, entries })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn ctx(&self, key: &str) -> String {
        format!("{}.{key}", self.what)
    }

    fn need(&self, key: &str) -> Result<&'a Value> {
        self.get(key)
            .ok_or_else(|| bad(format!("{}: `{key}` missing", self.what)))
    }

    fn int(&self, key: &str, default: i64) -> Result<i64> {
        self.get(key).map_or(Ok(default), |v| v.int(&self.ctx(key)))
    }

    /// A non-negative `int32`.
    fn u32(&self, key: &str, default: u32) -> Result<u32> {
        let v = self.int(key, i64::from(default))?;
        u32::try_from(v)
            .ok()
            .filter(|&v| i32::try_from(v).is_ok())
            .ok_or_else(|| bad(format!("{}: {v} out of range", self.ctx(key))))
    }

    fn bool(&self, key: &str) -> Result<bool> {
        self.get(key).map_or(Ok(false), |v| v.bool(&self.ctx(key)))
    }

    fn str(&self, key: &str) -> Result<Option<&'a str>> {
        self.get(key).map(|v| v.str(&self.ctx(key))).transpose()
    }

    /// Fails if a bool attribute is `true`.
    fn deny(&self, key: &str, why: &str) -> Result<()> {
        if self.bool(key)? {
            return Err(bad(format!("{}: {why}", self.ctx(key))));
        }
        Ok(())
    }

    /// Fails if an int attribute is not 0.
    fn zero(&self, key: &str, why: &str) -> Result<()> {
        let v = self.int(key, 0)?;
        if v != 0 {
            return Err(bad(format!("{} = {v}: {why}", self.ctx(key))));
        }
        Ok(())
    }

    /// An `int32x3`, `None` when absent.
    fn int3(&self, key: &str) -> Result<Option<[i64; 3]>> {
        let Some(v) = self.get(key) else {
            return Ok(None);
        };
        let ctx = self.ctx(key);
        let items = v.seq(&ctx)?;
        let [a, b, c] = items else {
            return Err(bad(format!("{ctx}: expected three integers")));
        };
        Ok(Some([a.int(&ctx)?, b.int(&ctx)?, c.int(&ctx)?]))
    }
}

/// Parses the text of a `.ze_info` section.
///
/// # Errors
///
/// [`Error::BadBinary`] for YAML outside the subset (see `yaml`), a version
/// other than 1.x, and any kernel the raw driver cannot run as is.
pub(crate) fn parse(text: &str) -> Result<ZeInfo> {
    let root = yaml::parse(text)?;
    let top = Fields::new(
        &root,
        ".ze_info",
        &[
            "version",
            "kernels",
            "functions",
            "global_host_access_table",
            "kernels_misc_info",
            "kernels_cost_info",
            "l1_cache_policy",
            "igca_target",
        ],
    )?;
    let version = top
        .str("version")?
        .ok_or_else(|| bad(".ze_info: `version` missing"))?;
    let version = version
        .split_once('.')
        .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
        .ok_or_else(|| bad(format!(".ze_info: version `{version}`")))?;
    if version.0 != MAJOR {
        return Err(bad(format!(
            ".ze_info: version {}.{} (only {MAJOR}.x is understood)",
            version.0, version.1
        )));
    }
    // External functions live in `.text` and need linking; the global host
    // access table names `.data.global` variables, which are rejected too.
    for key in ["functions", "global_host_access_table"] {
        if top.get(key).is_some_and(|v| {
            v.seq(key).is_ok_and(|s| !s.is_empty()) || !matches!(v, Value::Null | Value::Seq(_))
        }) {
            return Err(bad(format!(".ze_info: `{key}` needs linking")));
        }
    }
    let l1_cache_policy = top
        .str("l1_cache_policy")?
        .map(|p| match p {
            "wbp" => Ok(L1CachePolicy::WriteBypass),
            "uc" => Ok(L1CachePolicy::Uncached),
            "wb" => Ok(L1CachePolicy::WriteBack),
            "wt" => Ok(L1CachePolicy::WriteThrough),
            "ws" => Ok(L1CachePolicy::WriteStreaming),
            _ => Err(bad(format!(".ze_info: l1_cache_policy `{p}`"))),
        })
        .transpose()?;
    let mut kernels: Vec<KernelInfo> = Vec::new();
    for k in top.need("kernels")?.seq(".ze_info.kernels")? {
        let k = kernel(k)?;
        if kernels.iter().any(|o| o.name == k.name) {
            return Err(bad(format!(".ze_info: kernel `{}` twice", k.name)));
        }
        kernels.push(k);
    }
    Ok(ZeInfo {
        version,
        kernels,
        l1_cache_policy,
    })
}

fn kernel(v: &Value) -> Result<KernelInfo> {
    let f = Fields::new(
        v,
        "kernel",
        &[
            "name",
            "user_attributes",
            "execution_env",
            "payload_arguments",
            "per_thread_payload_arguments",
            "binding_table_indices",
            "per_thread_memory_buffers",
            "inline_samplers",
            "experimental_properties",
            "debug_env",
        ],
    )?;
    let name = f
        .str("name")?
        .ok_or_else(|| bad(".ze_info: kernel without `name`"))?
        .to_string();
    let what = format!("kernel `{name}`");
    // `user_attributes` repeat what the execution environment says, except
    // `invalid_kernel`, which marks a kernel that must not run.
    if let Some(u) = f.get("user_attributes")
        && u.map(&what)?.iter().any(|(k, _)| k == "invalid_kernel")
    {
        return Err(bad(format!("{what}: marked invalid_kernel")));
    }
    for (key, why) in [
        ("binding_table_indices", "stateful buffers"),
        ("inline_samplers", "samplers"),
    ] {
        if !f.get(key).map_or(Ok(&[][..]), |v| v.seq(&what))?.is_empty() {
            return Err(bad(format!("{what}: {key} ({why})")));
        }
    }
    for b in f
        .get("per_thread_memory_buffers")
        .map_or(Ok(&[][..]), |v| v.seq(&what))?
    {
        let b = Fields::new(
            b,
            format!("{what}.per_thread_memory_buffers"),
            &["type", "usage", "size", "slot", "is_simt_thread"],
        )?;
        b.zero("size", "scratch, private or SLM memory is not set up")?;
    }
    let env = exec_env(f.need("execution_env")?, &what)?;
    let mut payload: Vec<Placement> = Vec::new();
    for a in f
        .get("payload_arguments")
        .map_or(Ok(&[][..]), |v| v.seq(&what))?
    {
        let p = payload_arg(a, &what)?;
        let end = |q: &Placement| q.offset + q.size;
        if let Some(o) = payload
            .iter()
            .find(|q| p.offset < end(q) && q.offset < end(&p))
        {
            return Err(bad(format!(
                "{what}: payload slots at {} and {} overlap",
                o.offset, p.offset
            )));
        }
        payload.push(p);
    }
    let per_thread = per_thread(&f, &what, env.simd)?;
    Ok(KernelInfo {
        name,
        env,
        payload,
        per_thread,
    })
}

/// Every `execution_env` attribute of the spec's table.
const EXEC_ENV_KEYS: &[&str] = &[
    "barrier_count",
    "cross_thread_load_size",
    "rounding_mode",
    "disable_mid_thread_preemption",
    "grf_count",
    "has_4gb_buffers",
    "has_device_enqueue",
    "has_dpas",
    "has_fence_for_image_access",
    "has_global_atomics",
    "has_multi_scratch_spaces",
    "has_no_stateless_write",
    "has_stack_calls",
    "has_printf_calls",
    "require_assert_buffer",
    "require_sync_buffer",
    "has_indirect_calls",
    "require_disable_eufusion",
    "indirect_stateless_count",
    "inline_data_payload_size",
    "offset_to_skip_per_thread_data_load",
    "offset_to_skip_set_ffid_gp",
    "required_sub_group_size",
    "required_work_group_size",
    "simd_size",
    "slm_size",
    "slm_alloc_mode",
    "private_size",
    "spill_size",
    "subgroup_independent_forward_progress",
    "thread_scheduling_mode",
    "work_group_walk_order_dimensions",
    "eu_thread_count",
    "has_sample",
    "has_rtcalls",
    "quantum_size",
    "quantum_walk_order",
    "quantum_partition_dimension",
    "generate_local_id",
    "has_lsc_stores_with_non_default_l1_cache_controls",
    "require_iab",
    "has_bindless_image_read",
];

/// The documented `work_group_walk_order_dimensions`: x, xy, xyz, yx, zyx.
const WALK_ORDERS: [[i64; 3]; 5] = [[0, 0, 0], [0, 1, 0], [0, 1, 2], [1, 0, 0], [2, 1, 0]];

/// The `per_thread_payload_arguments`: at most one, local ids.
fn per_thread(f: &Fields<'_>, what: &str, simd: u32) -> Result<PerThread> {
    let mut per_thread = PerThread::None;
    for a in f
        .get("per_thread_payload_arguments")
        .map_or(Ok(&[][..]), |v| v.seq(what))?
    {
        let a = Fields::new(
            a,
            format!("{what}.per_thread_payload_arguments"),
            &["arg_type", "offset", "size"],
        )?;
        let (offset, size) = (a.u32("offset", 0)?, a.u32("size", 0)?);
        if offset + size > MAX_PAYLOAD {
            return Err(bad(format!(
                "{what}: per-thread data beyond the size limit"
            )));
        }
        let kind = a.need("arg_type")?.str(&a.what)?;
        let next = match kind {
            // int16 x simd x dims, dims 1..=3: a multiple of one id row.
            "local_id" if size > 0 && size.is_multiple_of(2 * simd) => {
                PerThread::LocalIds { offset, size }
            }
            "packed_local_ids" if simd == 1 && size == 6 => {
                PerThread::PackedLocalIds { offset, size }
            }
            _ => {
                return Err(bad(format!(
                    "{what}: per-thread argument `{kind}` of size {size} at SIMD{simd}"
                )));
            }
        };
        if per_thread != PerThread::None {
            return Err(bad(format!("{what}: more than one per-thread argument")));
        }
        per_thread = next;
    }
    Ok(per_thread)
}

fn exec_env(v: &Value, what: &str) -> Result<ExecEnv> {
    let f = Fields::new(v, format!("{what}.execution_env"), EXEC_ENV_KEYS)?;
    f.deny(
        "has_stack_calls",
        "stack calls need the implicit arg buffer",
    )?;
    f.deny("require_iab", "the implicit arg buffer is not set up")?;
    f.deny("has_printf_calls", "printf")?;
    f.deny("require_assert_buffer", "assert buffer")?;
    f.deny("require_sync_buffer", "sync buffer")?;
    f.deny("has_indirect_calls", "indirect calls")?;
    f.deny("has_device_enqueue", "device enqueue")?;
    f.deny("has_rtcalls", "ray tracing calls")?;
    f.deny("has_bindless_image_read", "bindless images")?;
    f.deny("has_multi_scratch_spaces", "scratch")?;
    f.zero("slm_size", "SLM is not set up")?;
    f.zero("private_size", "scratch (private memory) is not set up")?;
    f.zero("spill_size", "scratch (spills) is not set up")?;
    // open: quantum dispatch (ZE Info 1.49) is described only as "enabled
    // and set to the provided quantum size"; how a walker programs it is
    // not in the public spec, so kernels that ask for it are rejected.
    f.zero("quantum_size", "quantum dispatch")?;
    f.zero("quantum_walk_order", "quantum dispatch")?;
    f.zero("quantum_partition_dimension", "quantum dispatch")?;
    // Absent means `re` (round to nearest even), the hardware default; other
    // modes would need the encoder to program them.
    if let Some(m) = f.str("rounding_mode")?
        && m != "re"
    {
        return Err(bad(format!("{}: rounding mode `{m}`", f.what)));
    }
    let simd = f.u32("simd_size", 0)?;
    f.need("simd_size")?;
    if !matches!(simd, 1 | 8 | 16 | 32) {
        return Err(bad(format!("{}: simd_size {simd}", f.what)));
    }
    let grf_count = f.u32("grf_count", 0)?;
    if grf_count == 0 {
        return Err(bad(format!("{}: grf_count missing or 0", f.what)));
    }
    let u3 = |key: &str, v: [i64; 3]| -> Result<[u32; 3]> {
        let c = |x: i64| u32::try_from(x).map_err(|_| bad(format!("{}: {key}", f.what)));
        Ok([c(v[0])?, c(v[1])?, c(v[2])?])
    };
    let required_work_group_size = f
        .int3("required_work_group_size")?
        .map(|v| u3("required_work_group_size", v))
        .transpose()?
        .filter(|v| *v != [0; 3]);
    if required_work_group_size.is_some_and(|v| v.contains(&0)) {
        return Err(bad(format!("{}: required_work_group_size", f.what)));
    }
    let walk_order = match f.int3("work_group_walk_order_dimensions")? {
        None => [0, 1, 2],
        Some(o) if WALK_ORDERS.contains(&o) => o.map(|d| u8::try_from(d).unwrap_or_default()),
        Some(o) => {
            return Err(bad(format!("{}: walk order {o:?}", f.what)));
        }
    };
    let thread_scheduling = f
        .str("thread_scheduling_mode")?
        .map(|m| match m {
            "age_based" => Ok(ThreadScheduling::AgeBased),
            "round_robin" => Ok(ThreadScheduling::RoundRobin),
            "round_robin_stall" => Ok(ThreadScheduling::RoundRobinStall),
            _ => Err(bad(format!("{}: thread_scheduling_mode `{m}`", f.what))),
        })
        .transpose()?;
    // Read for their type only: `has_fence_for_image_access`, `has_sample`
    // (images, which a stateless kernel cannot have), `slm_alloc_mode`
    // (SLM is 0), `indirect_stateless_count` (stateless accesses through
    // loaded pointers, which A64 allows),
    // `subgroup_independent_forward_progress`.
    f.bool("has_fence_for_image_access")?;
    f.bool("has_sample")?;
    f.bool("subgroup_independent_forward_progress")?;
    f.u32("slm_alloc_mode", 0)?;
    f.u32("indirect_stateless_count", 0)?;
    Ok(ExecEnv {
        simd,
        grf_count,
        barrier_count: f.u32("barrier_count", 0)?,
        inline_data_size: f.u32("inline_data_payload_size", 0)?,
        cross_thread_load_size: f.u32("cross_thread_load_size", 0)?,
        offset_to_skip_per_thread_data_load: f.u32("offset_to_skip_per_thread_data_load", 0)?,
        offset_to_skip_set_ffid_gp: f.u32("offset_to_skip_set_ffid_gp", 0)?,
        required_sub_group_size: f.u32("required_sub_group_size", 0)?,
        required_work_group_size,
        walk_order,
        eu_thread_count: f.u32("eu_thread_count", 0)?,
        generate_local_id: f.bool("generate_local_id")?,
        has_4gb_buffers: f.bool("has_4gb_buffers")?,
        has_dpas: f.bool("has_dpas")?,
        has_global_atomics: f.bool("has_global_atomics")?,
        has_no_stateless_write: f.bool("has_no_stateless_write")?,
        has_lsc_stores_with_non_default_l1_cache_controls: f
            .bool("has_lsc_stores_with_non_default_l1_cache_controls")?,
        disable_mid_thread_preemption: f.bool("disable_mid_thread_preemption")?,
        require_disable_eufusion: f.bool("require_disable_eufusion")?,
        thread_scheduling,
    })
}

fn payload_arg(v: &Value, what: &str) -> Result<Placement> {
    let ctx = format!("{what}.payload_arguments");
    let f = Fields::new(
        v,
        ctx.clone(),
        &[
            "arg_type",
            "offset",
            "size",
            "arg_index",
            "addrmode",
            "addrspace",
            "access_type",
            "source_offset",
            "is_ptr",
            "is_pipe",
        ],
    )?;
    let kind = f.need("arg_type")?.str(&ctx)?;
    let offset = f.u32("offset", 0)?;
    f.need("offset")?;
    let size = f.u32("size", 0)?;
    let fail = |why: &str| Err(bad(format!("{ctx}: `{kind}` at {offset}: {why}")));
    // Which of the optional attributes each type may carry (ZE Info,
    // "Supported attributes in payload arguments": "Present when ...").
    let allowed: &[&str] = match kind {
        "arg_bypointer" => &[
            "addrmode",
            "addrspace",
            "access_type",
            "arg_index",
            "is_pipe",
        ],
        "arg_byvalue" => &["arg_index", "source_offset", "is_ptr"],
        _ => &[],
    };
    if let Some((k, _)) = f.entries.iter().find(|(k, _)| {
        !matches!(k.as_str(), "arg_type" | "offset" | "size") && !allowed.contains(&k.as_str())
    }) {
        return fail(&format!("attribute `{k}`"));
    }
    let index = || -> Result<u32> {
        f.need("arg_index")?;
        f.u32("arg_index", 0)
    };
    let slot = match kind {
        "arg_bypointer" => {
            if f.str("addrmode")? != Some("stateless") {
                return fail("only stateless (A64) buffers are supported");
            }
            if !matches!(f.str("addrspace")?, Some("global" | "constant")) {
                return fail("only global and constant buffers are supported");
            }
            if let Some(a) = f.str("access_type")?
                && !matches!(a, "readonly" | "writeonly" | "readwrite")
            {
                return fail("access_type");
            }
            f.deny("is_pipe", "pipes")?;
            if size != 8 {
                return fail("a stateless pointer must be 8 bytes");
            }
            Slot::Pointer { index: index()? }
        }
        "arg_byvalue" => {
            f.bool("is_ptr")?;
            // -1 (the default) when the argument is not an aggregate element.
            let source_offset = match f.int("source_offset", -1)? {
                -1 => 0,
                s => u32::try_from(s).map_err(|_| bad(format!("{ctx}: source_offset {s}")))?,
            };
            if size == 0 {
                return fail("size 0");
            }
            Slot::Value {
                index: index()?,
                source_offset,
            }
        }
        "work_dimensions" => {
            if size != 4 {
                return fail("expected 4 bytes");
            }
            Slot::Implicit(Implicit::WorkDimensions)
        }
        _ => {
            let i = match kind {
                "global_id_offset" => Implicit::GlobalIdOffset,
                "local_size" => Implicit::LocalSize,
                "enqueued_local_size" => Implicit::EnqueuedLocalSize,
                "group_count" => Implicit::GroupCount,
                "global_size" => Implicit::GlobalSize,
                // printf_buffer, implicit_arg_buffer, private_base_stateless,
                // buffer_address / buffer_offset (stateful), images,
                // samplers, sync / assert / rt buffers, const_base /
                // global_base (.data.*), scratch_pointer, ...
                _ => return fail("unsupported argument type"),
            };
            // int32x3, partially programmed by size (ZE Info, after
            // "Supported argument types").
            if !matches!(size, 4 | 8 | 12) {
                return fail("expected 4, 8 or 12 bytes");
            }
            Slot::Implicit(i)
        }
    };
    if offset + size > MAX_PAYLOAD {
        return fail("beyond the payload size limit");
    }
    Ok(Placement { offset, size, slot })
}
