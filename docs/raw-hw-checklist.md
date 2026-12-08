# Raw core: hardware checklist

The raw backends now share one core (`src/runtime/raw`): `RawBackend<D>`
implements `Backend` once, each vendor brings a `Driver`. The core runs
locally against a simulated driver (`runtime::raw::sim`, and the whole
Emulated suite through `tests/common/hostcl.rs::raw_sim`) and on the
RTX 3080. Everything below needs hardware this machine doesn't have.

Run every item with `NUMEROBIS_TRACE=1` once: each submission is printed
with its timeline, value and the points it waits for.

## AMD (Radeon 680M, gfx1035)

The core path is the default; the backend from before it is still there,
`NUMEROBIS_AMD_LEGACY=1` opens it (`src/amd/legacy.rs`, to be deleted once
this list is green).

- [ ] `cargo test --features amd --test amd_raw` and `--test emulated`,
      each with `NUMEROBIS_AMD_COPY=sdma`, `=drm`, `=cpu`.
- [ ] `--ignored copies_over_one_gib` (about 6 GiB of RAM).
- [ ] The same with `NUMEROBIS_AMD_LEGACY=1`, for comparison.
- [ ] Upload/download throughput, core vs legacy:
      `cargo test --release --features amd --test raw_bench -- --ignored --nocapture`.

What changed against the legacy backend, worth watching:

- Copies go in chunks of 32 MiB through the core's staging pool (legacy:
  the same sizes, its own pool). The fence of a split transfer times the
  whole span (`elapsed_between` from the first chunk's start).
- The CPU copy path waits only for the work on the buffer itself, not for
  the whole compute queue.
- The self-test at open is new: an empty submission on each timeline
  (an AQL barrier, an SDMA submission without copies), then 64 bytes up
  and back. A failing device now fails to open.
- `done`, `wait` and `elapsed` read the signals without the lock
  (`signals::Progress`, atomics); before, every wait held the backend's
  lock.

## Tenstorrent (Blackhole)

Default: core path; `NUMEROBIS_TT_LEGACY=1` opens `src/tt/legacy.rs`.

- [ ] `cargo test --features tt --test tt_memory` and `--test emulated`.
- [ ] Self-test at open: the 64-byte round trip goes through `host_io`.
- [ ] The same with `NUMEROBIS_TT_LEGACY=1`.

## NVIDIA under Windows (2x RTX 4090) and Intel B580

Not raw: NVIDIA's and AMD's private kernel-driver data are not public.
What runs there is the vendor-neutral D3DKMT part (phase 5): adapters,
LUIDs, memory budgets, monitored fences.

- [ ] `examples/probe.rs`: every adapter with LUID, PCI ids, bus address,
      segment budgets; the LUIDs match DXGI and Vulkan.
- [ ] Monitored-fence round trip and a paging queue on every adapter.
- [ ] `tests/abi_windows.rs` against the SDK headers.
- [ ] B580: GMM investigation, then the Intel suite (phase 8).

## Intel under Linux (xe)

- [ ] Self-test stages one by one: empty batch, `MI_STORE_DATA_IMM`,
      `nb_convert` over 16 elements.
- [ ] Emulated suite, `export_dmabuf`, `sync_file`.
