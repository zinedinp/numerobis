# Nächster Schritt: numerobis Raw-Unterbau auf Windows mit Arc B580

Übergabe für die nächste Claude-Sitzung auf dem Windows-Rechner (Intel Arc
B580). Diese Datei steht für sich: Die Unterhaltung, in der der Plan
entstand, und das Gedächtnis der Linux-Sitzung sind dort nicht verfügbar.

## Regeln des Nutzers (gelten weiter)

- Antworten auf Deutsch.
- **Keine Commits.** Versionen und Commits macht der Nutzer selbst.
- **Nur selbst geschriebener Code.** Kein kopierter oder erzeugter Code aus
  Mesa, NEO, gmmlib, mingw oder dem Windows SDK. Layouts von Hand aus der
  Microsoft-Doku (`d3dkmthk`, `d3dukmdt`, `d3dkmdt`) und den öffentlichen
  Intel-PRMs. Header dürfen zum **Prüfen** dienen (clang `_Static_assert`),
  nicht als Vorlage.
- `/mnt/ssd/Minecraft/Melon/Melon-Client/crates/melon-core/src/math/angle.rs`
  nicht ändern; „nicht alles von Melon übernehmen“.
- Pakete installiert der Nutzer selbst. Vor dem Löschen außerhalb eigener
  Scratch-Ordner fragen.

## Was vorher passiert ist (Linux, RTX 3080)

Ziel ist ein universeller Raw-Unterbau, auf dem die einzelnen Aufrufschichten
sitzen: NVIDIA RM/UVM, AMD KFD, Tenstorrent und später Intel (`xe` unter
Linux, WDDM unter Windows). Dazu kommt herstellerneutrales Windows über D3DKMT.

Alles liegt **uncommittet** im Arbeitsbaum von `numerobis/`, auf Basis von
Commit `1048ec8` (Version 0.9.2, `rust-version = "1.100.1"`, miraculix
0.8.3). Wichtig beim Übertragen: Die **neuen, ungetrackten Dateien** müssen
mit.

### Fertig

| Phase | Inhalt | Geprüft |
|---|---|---|
| 0 | `runtime/os/{mod,linux,drm,abi}.rs`, `runtime/mem.rs` (`View`, OS-neutral), `Error::NtStatus(i32)`, ABI-Prüfung per clang | Linux x86_64, i686, aarch64 (qemu), RTX 3080 |
| 1 | Kern `runtime/raw/`: `RawBackend<D: Driver>` implementiert `Backend` einmal; Simulator `raw/sim.rs` | 25 Kern-Tests; Emulated-Suite läuft zusätzlich durch den Kern (`tests/common/hostcl.rs::raw_sim`) |
| 2 | NVIDIA über den Kern (`nvidia/driver.rs`, `NvBackend` ist Newtype) | RTX 3080: 309 Tests grün; Wait blockiert keine Abgabe mehr; Upload 2–5× schneller |
| 3 | AMD über den Kern (`amd/driver.rs`, `signals::Progress` lock-frei) | nur kompiliert und per Simulator; alter Code in `amd/legacy.rs` |
| 4 | TT über den Kern (`tt/driver.rs`, `host_io`, synchron) | nur kompiliert; alter Code in `tt/legacy.rs` |

Hardware-Checkliste für AMD, TT, Windows und Intel:
`numerobis/docs/raw-hw-checklist.md`.

### Der Kern in Kürze (`numerobis/src/runtime/raw/`)

- `driver.rs`: `pub(crate) trait Driver`
  - Speicher: `alloc(bytes, MemKind{Device, Staging})`, `free`, `addr`,
    `size`, `cpu() -> Option<View>`.
  - Kernel und Abgabe: `has_kernel(symbol)`;
    `submit(&mut Queues, timeline, Work{Nop | Copy(&[Region]) | Launch(&[Item])}, after: &[Point]) -> u64`.
    `submit` läuft **unter** dem Kern-Lock.
  - Fertigmeldung: `done`, `wait`, `elapsed`, `elapsed_between` (ohne Lock).
  - Optional: `host_io`. Dazu `close`, und nur unter Linux `export`,
    `import`, `sync_file`.
  - `Info { features, timelines, compute, copies: Copies{Engine(t) | Cpu | HostIo} }`.
- `backend.rs`: `RawBackend` übernimmt den Rest:
  - Handle-Tabellen und Bereichsprüfung mit `checked_add`;
  - je Puffer die letzte Nutzung pro Zeitlinie (daraus die `after`-Punkte)
    und verzögertes `free`;
  - Staging-Pool, Chunking (32 MiB) und Retire;
  - `dispatch_batch` als eine Abgabe;
  - Selbsttest beim Öffnen: Nop je Zeitlinie, dann 64 Byte hin und zurück;
  - Geräteverlust bleibt bestehen.
  - Fence-Kodierung: `(timeline + 1) << 56 | value`; `0xFF << 56` steht für Host-Fences.
- Weitere Dateien:
  - `registry.rs` (`open_once(vendor, key, open)`);
  - `policy.rs` (`DriverPolicy { tested, any_env }`);
  - `poll.rs`, `owned.rs`, `alloc.rs` (`Ranges`), `staging.rs`;
  - `trace.rs` (`NUMEROBIS_TRACE=1`).
- Vendor-Typen sind Newtypes:
  `pub struct XyBackend(RawBackend<XyDriver>); delegate_backend!(XyBackend);`

### Umgebungsvariablen

| Variable | Wirkung |
|---|---|
| `NUMEROBIS_TRACE=1` | jede Abgabe des Kerns auf stderr |
| `NUMEROBIS_NV_ANY_DRIVER=1` | NVIDIA-Treiber außerhalb `TESTED_DRIVERS` öffnen |
| `NUMEROBIS_AMD_LEGACY=1` / `NUMEROBIS_TT_LEGACY=1` | alter Backend-Code statt Kern |
| `NUMEROBIS_AMD_COPY=sdma\|drm\|cpu` | AMD-Kopierweg |

## Einrichtung auf dem Windows-Rechner

1. Rust 1.100.1, Toolchain `x86_64-pc-windows-msvc`, mit Clippy und rustfmt.
   Zusätzliches Target für Clippy: `aarch64-pc-windows-msvc`.
2. Visual Studio Build Tools mit **Windows SDK**. `d3dkmthk.h` und
   `d3dukmdt.h` suchen (je nach SDK/WDK-Version unter `Windows Kits\10\Include\<ver>\um`,
   `\shared` oder `\km`; mit `dir /s d3dkmthk.h` prüfen).
3. LLVM/clang (für `tests/common/hostcl.rs` und die ABI-Prüfung).
   `hostcl.rs` findet `%ProgramFiles%\LLVM\bin\clang.exe` auch ohne PATH.
4. Aktueller Intel-Arc-Treiber. Für Phase 6 dazu `ocloc` (Intel Compute
   Runtime für Windows bzw. oneAPI Base Toolkit).

Zuerst prüfen, dass der Stand dort grün ist:

```
cd numerobis
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --all-targets --all-features --target aarch64-pc-windows-msvc -- -D warnings
set RUSTDOCFLAGS=-D warnings && cargo doc --no-deps --all-features
cargo test --all-features
cargo test
```

Die Simulator-Tests (`runtime::raw::sim::tests`, Threads und Condvars) und
`raw_sim` in der Emulated-Suite sind auf Windows **noch nie gelaufen**. Das
ist der erste echte Test dort.

## Stand auf Windows (2026-12-08, Arc B580)

- Einrichtung geprüft: Rust 1.100.1, clang 23.1.6, SDK 10.0.26100.0
  (`d3dkmthk.h`/`d3dukmdt.h` liegen unter `Include\10.0.26100.0\shared`).
  **`ocloc` fehlt noch** (erst für Phase 6 nötig).
- Grün-Check bestanden. Die Simulator-Tests und `raw_sim` laufen auch
  unter Windows.
- **Schritt 17 fertig:**
  - `os/windows/{mod,kmt,types}.rs`. `os/mod.rs` gated `linux`/`drm` auf
    Linux, `runtime/mod.rs` `os` auf Linux oder Windows.
  - `abi.rs` kann Windows: MSVC-Triples, Header-Suche im neuesten SDK,
    clang-Fallback `%ProgramFiles%\LLVM\bin`. Feldnamen per
    `rust_feld = "CName"`, auch Pfade wie `"NodeData.EngineType"`. Auf
    Windows prüft er zusätzlich `_Alignof`.
  - Alle Layouts und Enum-Werte stimmen auf **x64 und i686** mit dem SDK
    (`cargo test --target i686-pc-windows-msvc --lib -- runtime::os`).
  - Befund: `D3DKMT_NODEMETADATA`/`DXGK_NODEMETADATA` sind im SDK
    **byte-gepackt** (78 Byte); die Doku sagt das nicht.
  - Bitfeld-Positionen (`ADAPTERTYPE`, `WDDM_2_7_CAPS`) lassen sich per
    `_Static_assert` nicht prüfen. Sie stammen nur aus der Doku.
- **Schritt 18 fertig:**
  - `os/windows/adapter.rs` mit `OpenAdapter` (RAII, crate-intern) und
    öffentlich `numerobis::wddm::{adapters, adapter, Adapter, …}`.
  - `examples/probe.rs` gibt alles aus. Live auf der B580: LUID, PCI
    `8086:e20b` an `03:00.0`, WDDM 3.2, Treiber 32.0.101.9175, HAGS an,
    11,83 GiB VRAM, 15 Nodes (5 = „Compute“, 2/7 = Copy), D3D12-UMD-Pfad,
    Verknüpfung zu `pci::bar` (16 GiB BAR).
  - Test: Vulkans `deviceLUID` findet denselben Adapter mit denselben
    PCI-IDs. DXGI hat im Crate keine Aufzählung, nur `Adapter::luid`
    (gleiche Form).
- **Schritt 20 ist erledigt, anders als geplant:** Die Layout-Tests stehen
  in `types.rs`/`kmt.rs` (`mod tests`), wie bei `drm.rs`. Ein
  `tests/abi_windows.rs` könnte die crate-internen Typen nicht sehen.
- **Ausbau nach Schritt 18 (Vorarbeit für 19):**
  - Aufbau: `kmt.rs` + `kmt/{status,table}.rs`; `types.rs` +
    `types/{adapter,device,memory,sync,submit}.rs`; `adapter.rs` +
    `adapter/{read,kinds}.rs`; `abi.rs` + `abi/run.rs`.
  - Vorgabe: keine Datei über 1000 Zeilen ohne Tests. Die größte hat
    derzeit 377.
  - **Alle Structs für Schritt 19** sind geschrieben und gegen das SDK
    geprüft, auf x64 und i686:
    - Device, PagingQueue, Escape;
    - CreateAllocation2/AllocationInfo2, DestroyAllocation2, Lock2/Unlock2;
    - Reserve/Map/FreeGpuVa, MakeResident, Evict;
    - CreateSynchronizationObject2 (Monitored Fence, als Rust-`union`);
    - Wait/Signal von CPU und GPU;
    - CreateContextVirtual, DestroyContext, CreateHwQueue/DestroyHwQueue,
      SubmitCommand, SubmitCommandToHwQueue.
  - Die Thunks dazu stehen in Gruppen in `kmt/table.rs`. Hier laden alle.
  - **Bitfelder werden jetzt geprüft:** `abi_bits!` baut ein kleines
    C-Programm mit clang und führt es aus. Alle Flag-Masken (Adapter,
    Device, Escape, Alloc, Protection, Residency, Sync, Context, HwQueue,
    Submit, Node) stimmen.
  - Doku-Befunde:
    - `D3DKMT_SUBMITCOMMAND` endet mit `NumHistoryBuffers` und
      `HistoryBufferArray` (384 Byte auf x64).
    - `ReservationType` in `RESERVEGPUVIRTUALADDRESS` ist veraltet;
      `Reserved0` muss 0 sein.
  - Rust-Enums für die Werte, die der Kernel liest: `Qai`, `UmdVersion`,
    `EngineType`, `SegmentGroup`, `PagingQueuePriority`, `EscapeType`,
    `SyncObjectType`, `ClientHint`. Die Struct-Felder bleiben `u32`,
    weil der Kernel beliebige Werte zurückschreiben darf.
  - `wddm::Adapter` hat jetzt:
    - `physical: Vec<Physical>` mit IDs und Budget je physischem Adapter;
    - `nodes` je physischem Adapter, mit `NodeFlags`
      (u. a. `user_mode_submission()`);
    - `umd: Vec<UserModeDriver>` für D3D9 bis D3D12.
  - Die Auflistung nimmt Display-only-Adapter mit auf. Befund: Ein
    USB-Monitor (indirekter Display-Treiber) hat eine eigene LUID, meldet
    aber IDs, Speicher und Engines der B580. Für die Geräteauswahl deshalb
    nach `kind.render()` filtern. Keine Engine der B580 meldet
    User-Mode-Submission.
- (Erledigt, siehe unten:) Schritt 19 mit RAII in `device.rs` und
  `fence.rs`.

## Stand auf Windows (2026-12-09, RTX 2070 SUPER)

Die B580 ist ausgebaut. Im Rechner steckt jetzt eine **RTX 2070 SUPER**
(Turing TU104, `10de:1e84`, CC 7.5, Treiber 621.47 = INF 32.0.16.2147,
PCIe 3.0 x16, 256-MiB-BAR). Das ist der erste NVIDIA-Lauf unter Windows;
vorher lief NVIDIA nur unter Linux. Turing hat keinen Raw-Tier (der fängt
bei `sm_80` an), der Raw-Kern läuft hier also nicht.

- **Erkennung korrigiert:**
  - Treiberversion: NVIDIAs Vulkan-Packung ist unter Windows zweiteilig
    (`621.47`, `pci::driver_version`). `pci::vendor_driver_version`
    rechnet die INF-Nummer in die Herstellerform um (NVIDIA
    `32.0.16.2147` → `621.47`, Intel `32.0.101.9175` → `101.9175`).
    Probe, `pci::bar` und Vulkan zeigen jetzt dieselbe Zahl
    (`wddm::Adapter::vendor_driver`, `bar::Driver::vendor_version`).
  - ReBAR: Windows zeigt die Fähigkeit nicht. Jetzt füllt
    `Architecture::resizable_bar()` die Lücke: NVIDIA vor Ampere ergibt
    „not capable“ statt „unknown“. Ein positives „capable“ gibt es aus
    der Architektur nie, denn die Firmware entscheidet.
  - Matrix: Der Turing-Treiber meldet `bf16 x bf16 -> f32 16x16x16`, das
    `sm_75` nicht in Hardware kann. Das steht jetzt in einer eigenen
    Tabelle (`Engine::driver_only`, `Comparison::driver_only`), nicht in
    der HW-Tabelle und nie in einer Route. `matrix_probe` endet mit 0.
    f16/i8/u8 laufen bit-identisch zum Mock (f16→f32 4096³: 9,2 TFLOPS).
    Turing-Tabelle ist damit `WINDOWS_TESTED`.
- **Schritt 19, der herstellerneutrale Teil, läuft live auf der NVIDIA:**
  - `os/windows/device.rs`: `Device` (öffnet den Adapter selbst und merkt
    sich das Speichermodell) und `PagingQueue` mit ihrer Fence.
  - `os/windows/fence.rs`: `FenceView` (Wert über das CPU-Mapping, Wait
    mit Timeout über ein Event) und `MonitoredFence` (create, CPU-Signal).
    Der Test weckt einen Wait auch aus einem anderen Thread.
  - `os/windows/event.rs`: das Win32-Event für `hAsyncEvent`.
  - `os/windows/va.rs`: `VaRange` reserviert und gibt frei.
  - Neu: `KMTQAITYPE_WDDM_2_0_CAPS` → `wddm::MemoryModel`
    (`GpuMmu`/`IoMmu`, Bits gegen den Header geprüft). Die NVIDIA ist
    `GpuMmu`. Der Basic Render Driver ist `IoMmu` und lehnt
    `ReserveGpuVirtualAddress` mit `STATUS_INVALID_PARAMETER` ab; jetzt
    kommt dort vorher `Unsupported`.
  - Geprüft auf x64 und i686 (live).
- **Allokation ohne Treiberdaten, live auf der NVIDIA (x64 und x86):**
  - `os/windows/host.rs`: `HostPages` (`VirtualAlloc`, 64-KiB-Regionen).
  - `os/windows/allocation.rs`: `Allocation::existing_heap` über die
    Seiten (`STANDARD_ALLOCATION | EXISTING_SYS_MEM`,
    `D3DKMT_CREATESTANDARDALLOCATION`). Dazu `map` in eine `VaRange`,
    `make_resident`, `evict` (jeweils mit Paging-Fence) und `lock`
    (`Locked`, zeigt dieselben Bytes).
  - Befund: `ExistingHeapData.Size` ist `D3DKMT_SIZE_T`, also
    zeigergroß; die Struktur hat 24 Byte auf x64 und 12 auf x86. Erst der
    i686-Lauf hat das gezeigt (die NVIDIA lehnte mit
    `INVALID_PARAMETER` ab, der Header-Check ebenso).
  - Der Basic Render Driver kann Existing Heap und Lock, aber kein Map
    (IoMmu).
- **Bleibt für Phase 8:** Context und HW-Queue brauchen Treiberdaten im
  Herstellerformat. Ohne sie gibt es kein GPU-Signal und keine
  Submission.
- **CUDA-Erkennung (Feature `cuda`, `src/cuda/`), live:**
  - `api.rs`: die Driver-API-Aufrufe und `CUdevice_attribute`-Nummern,
    von Hand aus NVIDIAs Referenz. Seit das Toolkit installiert ist,
    prüft `declarations_match_cuda_h` sie gegen `cuda.h`
    (`abi::check_constants_in`, Toolkit-Suche in `cuda/toolkit.rs`:
    `CUDA_PATH`, sonst das neueste unter `ProgramW6432`), auf x64 und
    i686. Live: CC 7.5, 40 SMs, Warp 32, PCI 01:00.0, LUID = WDDM-LUID.
  - `library.rs`: `nvcuda.dll` bzw. `libcuda.so.1` zur Laufzeit.
  - `device.rs`: `CudaDevice` mit `ComputeCapability` (`sm()`,
    `tier()`, der Raw-Tier, dessen Cubins dort laufen), PCI, LUID, UUID
    und TCC. Dazu `bar()` (PCI-Scan nach Adresse), `engine()` (über die
    PCI-Device-ID, weil 7.5 sowohl TU10x mit als auch TU11x ohne Tensor
    Cores ist), `matches_wddm` und `matches_vulkan`.
  - `probe.rs`: `cuda::probe()` liefert `Missing`, `NoInit` (mit
    `cuGetErrorName`) oder `Found`.
  - Hier: Treiber CUDA 13.5 (64 Bit). Das 32-Bit-`nvcuda.dll` aus
    SysWOW64 meldet 13.0 und findet dieselbe Karte.
  - `examples/probe.rs` zeigt den CUDA-Abschnitt mit `--features cuda`.
- **Kernels für Turing:** `scripts/build-kernels.sh` baut jetzt auch
  `sm_75-emulated.cubin` und behält das PTX als
  `compute_75-emulated.ptx` (`NV_PTX=sm_75`). Hier gebaut mit clang
  23.1.6 und ptxas 13.5. `tests/binaries.rs` zählt 6 Cubins und prüft die
  Entry-Points im PTX.
- **`cuda`-Komfort-Backend, live auf der 2070 SUPER (nur 64 Bit):**
  - `calls.rs`: die Backend-Aufrufe (Primary Context, Stream, Speicher,
    Modul, `cuLaunchKernel`, Events) und die `CUresult`-Werte, die es
    unterscheidet. Alles gegen `cuda.h` geprüft (`calls_match_cuda_h`).
  - `table.rs`: lädt sie als `Run` neben der Erkennungstabelle
    (`_v2`-Exporte; `cuFuncGetParamInfo` ist optional, ab 12.4).
  - `context.rs`: Primary Context (RAII), vor jedem Aufruf
    `cuCtxSetCurrent`. `check` ordnet zu: `OUT_OF_MEMORY` →
    `Error::OutOfMemory`, 700 und 714–719 → `DeviceLost`, sonst neu
    `Error::Cuda(CUresult)`.
  - `memory.rs`: `cuMemAlloc` für Buffer; Staging ist gepinnter
    Host-Speicher (`cuMemHostAlloc` PORTABLE|DEVICEMAP) mit
    Geräteadresse.
  - `module.rs`: das Cubin der eigenen Major-Version mit der höchsten
    passenden Minor-Version, sonst ab 7.5 das PTX (JIT). Funktionen
    werden gecacht, Argumente per `cuFuncGetParamInfo` geprüft (Buffer
    8 Byte, B32 4 Byte).
  - `timeline.rs`: ein Stream (`NON_BLOCKING`), ein Ring aus 512
    Event-Paaren. Ein Slot wird erst wieder benutzt, wenn seine alte
    Submission fertig ist. `done` über `cuEventQuery`, Zeiten über
    `cuEventElapsedTime`.
  - `driver.rs`: `CudaDriver` für den Raw-Kern, wie der Raw-NVIDIA-Pfad
    (Block 128, eine Timeline, `Copies::Engine(0)`). `backend.rs`:
    `CudaBackend`, `probe()`/`open_all()` über die Registry.
    `Device::all` nimmt es auf.
  - Der Raw-Kern wurde nur erweitert: `runtime/mod.rs` baut `raw` auch
    mit `cuda`. Am Kern selbst hat sich nichts geändert.
  - Tests: `tests/cuda.rs` mit 8 Tests (Round-Trip, Timing, 640+
    Launches durch den Ring, GEMM bit-gleich zum Orakel, Ordnung ohne
    Warten, 48 MiB mit GPU-Zeit, Wiederöffnen, Placement).
    `tests/emulated.rs` läuft jetzt auch auf der 2070 SUPER.
    `ptx_kernels_compile_and_run` testet den PTX-Weg (JIT plus
    Selbsttest in 0,5 s).
  - Werte: gemm f32 512³ (Emulated) 4,5 ms ≈ 60 GFLOP/s; 48 MiB Download
    6 ms GPU-Zeit.
  - Clippy sauber: x64/i686 Windows, x64/i686/aarch64 Linux (dort mit
    `nvidia`). Auf aarch64 ist `c_char` vorzeichenlos;
    `device.rs` wandelt deshalb jetzt portabel um (`byte`).
- **Offen:**
  - Mit `nvidia` und `cuda` zusammen erscheint eine Ampere/Ada-Karte
    unter Linux zweimal in `Device::all` (raw und CUDA). Klären, ob
    CUDA dort nur Karten ohne Raw-Pfad übernehmen soll.
  - Das Backend auf Linux und der RTX 3080 testen.
  - Tier `Nvidia(Sm80…)` steht in den Features, aber der Kern lädt nur
    Emulated. Ein `mma.sync`-Tier kommt über CUDA zuerst.

## Phase 5: Herstellerneutrales Windows (D3DKMT)

Ort: `numerobis/src/runtime/os/windows/` mit `mod.rs`, `kmt.rs`,
`types.rs`, `adapter.rs`, `device.rs`, `fence.rs`.

Vorbereitung im Bestand:

- `runtime/mod.rs` gated `os` auf `target_os = "linux"`. `os/mod.rs` muss
  zu `#[cfg(linux)] mod linux` plus `#[cfg(windows)] pub(crate) mod windows`
  werden, die Linux-Teile (`drm`, Re-Exporte) bleiben Linux-gated.
- `os/abi.rs` (Testhilfe, nur `cfg(test)`):
  - Heute ist sie Linux-gebunden: `/usr/include`, Triple aus `cfg`.
  - Für Windows erweitern: Include-Pfad des SDK und `--target=x86_64-pc-windows-msvc`.
  - Damit jedes selbst geschriebene Struct gegen den SDK-Header prüfen
    (Größe, Offsets, Enum-Werte). Bisher ist das Makro `abi_check!`.
- Vorbilder:
  - der Windows-Loader-Stil in `src/vulkan/loader.rs` (ca. Zeile 280);
  - die kleinen D3DKMT-Deklarationen in `examples/xess_probe.rs` (ca. Zeile 98–130):
    `OpenAdapterFromLuid`, `QueryAdapterInfo`, `UMDRIVERNAME`.

Schritte:

17. **`kmt.rs` und `types.rs`:**
    - Funktionen **lazy** über `LoadLibraryA("gdi32.dll")` + `GetProcAddress`
      laden, in einer `OnceLock<Option<Kmt>>`. Kein statischer Import, damit
      ältere Windows-Builds starten.
    - Structs selbst schreiben, mit Größen-Asserts je Pointerbreite: EnumAdapters2
      (EnumAdapters3 optional), OpenAdapterFromLuid, CloseAdapter,
      QueryAdapterInfo mit ADAPTERTYPE, DRIVERVERSION, ADAPTERADDRESS,
      PHYSICALADAPTERDEVICEIDS, GETSEGMENTSIZE, WDDM_2_7_CAPS und NODEMETADATA;
      dazu QueryVideoMemoryInfo.
    - NTSTATUS → `Error`:
      - NO_MEMORY und GRAPHICS_NO_VIDEO_MEMORY → `OutOfMemory`;
      - DEVICE_REMOVED → `DeviceLost`;
      - TIMEOUT → `Timeout`;
      - sonst `NtStatus`.
18. **`adapter.rs`:**
    - Liefert LUID, PCI-IDs, Busadresse und Segment-Budgets.
    - Verknüpft LUID mit `pci::bar` (`src/pci/bar/windows.rs`) und den
      LUIDs von DXGI und Vulkan.
    - `examples/probe.rs` gibt alles aus. Live auf der B580 prüfen.
19. **`device.rs` und `fence.rs`** als RAII (Vorlage: `raw/owned.rs`):
    - CreateDevice, CreatePagingQueue;
    - CreateSynchronizationObject2 (Monitored Fence) mit Signal und Wait
      von CPU (mit Event) und GPU;
    - Reserve/Map/FreeGpuVirtualAddress, MakeResident/Evict;
    - CreateAllocation2, Lock2, Unlock2, DestroyAllocation2;
    - CreateContextVirtual, CreateHwQueue, SubmitCommand(ToHwQueue), Escape.
    - Herstellerneutraler Test: Monitored-Fence-Roundtrip und PagingQueue
      auf jedem Adapter.
20. **`tests/abi_windows.rs`** (nur `cfg(windows)`): Layout-Vergleich mit
    den SDK-Headern. Auf diesem Rechner geht er erstmals wirklich.

Hinweise zur Doku: Die Learn-Seiten haben Slugs **mit Unterstrich**, z. B.
`learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/ns-d3dkmthk-_d3dkmt_enumadapters2`.
Die Enum-Seite `ne-d3dkmthk-_kmtqueryadapterinfotype` nennt **keine
Zahlenwerte**, und die Nummerierung hat Lücken. Die Werte deshalb aus dem
SDK-Header bestätigen, nicht aus der Reihenfolge ableiten. Bereits gelesen:

```
D3DKMT_ENUMADAPTERS2    { ULONG NumAdapters; D3DKMT_ADAPTERINFO *pAdapters; }
D3DKMT_ADAPTERINFO      { D3DKMT_HANDLE hAdapter; LUID AdapterLuid; ULONG NumOfSources;
                          BOOL bPrecisePresentRegionsPreferred; }            // ab Win 8
D3DKMT_QUERYADAPTERINFO { D3DKMT_HANDLE hAdapter; KMTQUERYADAPTERINFOTYPE Type;
                          VOID *pPrivateDriverData; UINT PrivateDriverDataSize; }
D3DKMT_CREATEDEVICE     { union { D3DKMT_HANDLE hAdapter; VOID *pAdapter; };
                          D3DKMT_CREATEDEVICEFLAGS Flags; D3DKMT_HANDLE hDevice;
                          VOID *pCommandBuffer; UINT CommandBufferSize;
                          D3DDDI_ALLOCATIONLIST *pAllocationList; UINT AllocationListSize;
                          D3DDDI_PATCHLOCATIONLIST *pPatchLocationList; UINT PatchLocationListSize; }
D3DKMT_CREATESYNCHRONIZATIONOBJECT2 { D3DKMT_HANDLE hDevice;
                          D3DDDI_SYNCHRONIZATIONOBJECTINFO2 Info; D3DKMT_HANDLE hSyncObject; }
```

## Phase 6: Intel, OS-neutral (ohne GPU testbar)

21. **ocloc-Build:** `scripts/build-kernels.sh` bekommt einen Intel-Teil (unter
    Windows ggf. als PowerShell-Variante oder per Git-Bash).
    - Ausgabe: `kernels/bin/intel/<gerät>-emulated.bin`, gebaut aus
      `kernels/src/all.cl`.
    - Flags: `-I kernels/include -cl-std=CL2.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-greater-than-4GB-buffer-required`.
    - Geräte: tgllp und adl (Xe-LP), dg2, mtl/arl, bmg, lnl, dazu Xe3 (ptl),
      sofern ocloc es kennt.
    - `ocloc.version` mitschreiben.
    - Disassembly prüfen: kein `mad` in Kerneln ohne `nb_fma`.
22. **`intel/program/{zebin,zeinfo}.rs`:**
    - ELF mit `machine::INTEL_GT` (vorhanden in `loader/elf.rs`) und ein
      selbst geschriebener YAML-Teilmengen-Parser für `.ze_info`.
    - Nur stateless A64. Abgelehnt mit `BadBinary`: unbekannte Payload-Typen,
      Scratch, SLM, `.data.const`, Relocations.
    - Test: alle 11 `abi::SYMBOLS` in jeder Datei.
23. **`intel/cmd/{gen12,gen125,gen20}.rs`** von Hand aus den PRMs:
    - Jedes Kommando ist ein Struct mit `pack()`/`unpack()`; die PRM-Tabelle
      steht mit Band und Seite als Kommentar daneben.
    - Tests: Roundtrip, dazu von Hand nachgerechnete Bitmuster.
24. **`intel/platform.rs`** nach IP-Version: PAT, MOCS, Threads je EU, SIMD.
    Unbekanntes wird abgelehnt. Xe3 in `pci/arch/intel.rs` eintragen.
25. **`intel/encode.rs`:** Vorspann, Walker, Barrieren, Timestamp/Seqno,
    `MI_BATCH_BUFFER_END`; mit Snapshot-Tests.
26. **`intel/driver.rs`:** `IntelDriver<T: Transport>` über einem nachgebildeten
    Transport. Er besitzt das Programm und die Batch-, Indirect- und ISA-Arenen.
    Alle `STATE_BASE_ADDRESS`-Basen zeigen in ein 4-GiB-ausgerichtetes Fenster W.

## Phase 8: Intel über WDDM (B580, Forschungsschritt)

33. **`intel/wddm/sys.rs`:** selbst geschriebene Deklarationen
    (ADAPTER_INFO_KMD, PLATFORM_KMD, GT_SYSTEM_INFO, SKU/WA-Tabellen,
    Context-Private-Data, COMMAND_BUFFER_HEADER, GMM-Parameter). Die Größen
    zur Laufzeit gegen `KMTQAITYPE_UMDRIVERPRIVATE` prüfen.
34. **Probe:** Plattform → `IntelArch`; `ftrWddmHwQueues` und HAGS;
    Allow-List-`DriverPolicy` mit `NUMEROBIS_INTEL_ANY_DRIVER`.
35. **GMM-Untersuchung:** `igdgmm64.dll` über den UMD-Pfad finden (wie in
    `examples/xess_probe.rs`), die Exporte lesen, eine lineare
    Puffer-Ressource anlegen. Das Ergebnis dokumentieren, auch wenn es nicht geht.
36. **`Transport`:**
    - W in Heap32, Daten in Standard64KB;
    - CreateAllocation2 → Map → MakeResident (Paging-Fence abwarten) → Lock2;
    - Context bzw. HW-Queue, Monitored Fence, COMMAND_BUFFER_HEADER.
37. Volle Emulated-Suite auf der B580.

## Was auf Linux zurückbleibt

- Phase 7 (`xe`-Transport) braucht Linux mit Intel-GPU, z. B. die B580
  unter Linux.
- AMD (680M) und TT: Checkliste in `numerobis/docs/raw-hw-checklist.md`.
  Danach `amd/legacy.rs` und `tt/legacy.rs` löschen.
- Änderungen am Kern (`runtime/raw/`) brauchen den NVIDIA-Gegentest auf
  der RTX 3080. Auf Windows den Kern deshalb möglichst nur erweitern, nicht
  umbauen.
- Phase 9: `Device::all` nach PCI-Adresse entdoppeln, README, `platform::Support`,
  `plan.md` aktualisieren. Offen ist auch noch, die veralteten Zeilen 15 und 21
  in `plan.md` zu korrigieren (vom Nutzer noch nicht bestätigt).
