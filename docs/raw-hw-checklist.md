# Raw core: hardware checklist

The raw backends now share one core (`src/runtime/raw`): `RawBackend<D>`
implements `Backend` once, each vendor brings a `Driver`. The core runs
locally against a simulated driver (`runtime::raw::sim`, and the whole
Emulated suite through `tests/common/hostcl.rs::raw_sim`), on the
RTX 3080 (raw NVIDIA and `cuda`) and on the RTX 2070 SUPER (`cuda`,
Windows). Everything below needs hardware the Linux machine doesn't have.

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

## Windows (D3DKMT, `numerobis::wddm`)

Not raw: NVIDIA's and AMD's private kernel-driver data are not public.
What runs there is the vendor-neutral D3DKMT part. Done on the Arc B580
(adapters, LUIDs) and the RTX 2070 SUPER (devices, paging queues,
monitored fences, GPU VA, allocations over host pages, x64 and x86).

- [ ] The same on the 2x RTX 4090: `examples/probe.rs`, the `os::windows`
      tests (monitored-fence round trip, paging queue, `existing_heap`
      map/resident/lock) on each adapter.
- [ ] Monitored fence and allocations on the B580 (only its adapter probe
      ran there).

## Intel under Linux (xe)

Xe-LP (12.0) only; needs `ocloc` for `kernels/bin/intel/tgllp-emulated.bin`
(`scripts/build-kernels.sh`) and `NUMEROBIS_INTEL_PAYLOAD`.

- [ ] Self-test stages one by one: empty batch, `MI_STORE_DATA_IMM`,
      `nb_convert` over 16 elements.
- [ ] Which payload order ocloc's Xe-LP kernels expect:
      `NUMEROBIS_INTEL_PAYLOAD=per-thread-first` vs `cross-thread-first`
      with `nb_convert`; then fix it in `intel::driver::Options`.
- [ ] xe accepts PAT 0 (write-back) for system memory and PAT 3 (uncached)
      for device memory on Tiger Lake; timestamps from `PIPE_CONTROL` give
      sane `elapsed` at the GT's reference clock.
- [ ] The `tgllp` zebin on Rocket/Alder/Raptor Lake (assumed, not checked).
- [ ] Emulated suite, `export_dmabuf` (needs `exportable`), `sync_file`.
