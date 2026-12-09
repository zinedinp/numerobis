# Raw backends: open work

What is left of the raw-core plan (one `RawBackend<D: Driver>` under every
vendor path, plus vendor-neutral Windows). Hardware runs are listed in
`docs/raw-hw-checklist.md`; which Intel documents exist in
`docs/intel-prm-sources.md`.

## Intel

- **Kernels:** `scripts/build-kernels.sh` has an Intel part that never ran
  (no `ocloc` here). Its ocloc flags, device names, disassembly file names
  and the float-`mad` check are assumed; confirm them on the first run, then
  check `kernels/bin/intel/*.bin` in. `build.rs` embeds what is there.
- **Payload order on Xe-LP:** per-thread or cross-thread data first is not
  public; the backend refuses to open without `NUMEROBIS_INTEL_PAYLOAD`.
  Settle it on hardware, then make it the default.
- **Generations:** DG1 and DG2 need the uncached MOCS index and the PAT
  table; Xe-LPG, Xe2 (B580, Lunar Lake) and Xe3 need a public PRM at all.
  Everything else for DG1/DG2 is encoded and tested bit for bit.
- **Copies:** CPU only (`Copies::Cpu`); the blitter (BCS) as timeline 1
  needs an encoder for its copy command.
- **`export_dmabuf`:** the backend opens with `exportable: false`
  (VM-private buffers can't be exported); offer exportable buffers.
- **xe open points** (in `intel::xe`): PAT values per platform, the VA
  window, `NEEDS_VISIBLE_VRAM` on small BARs, the ban check after each
  wait, ENOMEM vs ENOSPC, only the first CCS.
- **Windows (WDDM):** an Intel transport needs Intel's private adapter,
  context and command-buffer data and GMM (`igdgmm64.dll`): a research
  step, and for the B580 the Xe2 facts above as well.

## NVIDIA and CUDA

- **Driver 620.85.02** passes the whole suite on the RTX 3080 with
  `NUMEROBIS_NV_ANY_DRIVER=1`; add it to `TESTED_DRIVERS` once its
  `open-gpu-kernel-modules` headers are checked against the layouts.
- **Tensor-core tier:** `Tier::Nvidia(Sm80…)` is advertised, but the raw
  core and `cuda` load only Emulated kernels. An `mma.sync` tier
  (`nb_nv.h`), through `cuda` first.

## AMD and Tenstorrent

- After `docs/raw-hw-checklist.md` is green on the 680M and a Blackhole,
  delete `src/amd/legacy.rs` and `src/tt/legacy.rs` (and the
  `NUMEROBIS_*_LEGACY` switches).
