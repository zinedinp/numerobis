# Intel GPU encoder: public sources per generation

The command encoder in `src/intel/cmd` and `src/intel/encode` is written by
hand from Intel's public Programmer's Reference Manuals (PRMs) only. No
code or table is taken from Mesa, NEO/compute-runtime, IGC, gmmlib or the
i915/xe kernel sources. A fact no public Intel document gives stays open,
and the generation stays refused (`Error::Unsupported`).

The PRMs are listed on Intel's "Graphics for Linux Developer Reference"
(document ID 772629, version 1.0), hardware specifications page:
<https://www.intel.com/content/www/us/en/docs/graphics-for-linux/developer-reference/1-0/hardware-specs.html>.
Volumes download from `https://cdrdv2.intel.com/v1/dl/getcontent/<id>`.
Page numbers in the code are the ones printed in the PDF footers.

Last checked: 2026-12-09.

## What `Platform::for_ip` accepts

| IP | Generation | Status |
|---|---|---|
| 12.0 | Xe-LP (Tiger Lake, Rocket Lake) | Encoded and accepted. |
| 12.10 | Xe-LP discrete (DG1) | Refused: MOCS/PAT table unpublished. |
| 12.55 | Xe-HPG (DG2: Arc A-series, Flex) | Encoded; the encoder refuses for lack of the uncached MOCS index. |
| 12.70, 12.71, 12.74 | Xe-LPG (Meteor Lake, Arrow Lake) | Refused: no PRM. |
| 20.01, 20.02, 20.04 | Xe2 (Battlemage, Lunar Lake) | Refused: no PRM. |
| 30.x | Xe3 (Panther Lake) | Refused: no PRM. |

## Xe-LP, 12.0: Tiger Lake

"Intel Iris Xe and UHD Graphics Open Source PRM for the Tiger Lake
platform", Doc Ref IHD-OS-TGL-Vol *-12.21 (Vol 6: revision 2.0 of May 2023,
IHD-OS-TGL-Vol 6-5.23).
Page: `.../developer-reference/1-0/tiger-lake.html`. The Rocket Lake page
(`rocket-lake.html`) points to the same manual.

| Volume | ID | Facts taken |
|---|---|---|
| 2a Command Reference: Instructions | 703042 | All commands: `MI_*`, `PIPE_CONTROL`, `PIPELINE_SELECT`, `STATE_BASE_ADDRESS`, `MEDIA_VFE_STATE`, `MEDIA_CURBE_LOAD`, `MEDIA_INTERFACE_DESCRIPTOR_LOAD`, `MEDIA_STATE_FLUSH`, `GPGPU_WALKER`; URB limit of 32 KB (p. 698). |
| 2d Command Reference: Structures | 703050 | `INTERFACE_DESCRIPTOR_DATA` (pp. 647-652), `MEMORY_OBJECT_CONTROL_STATE` (p. 674). |
| 4 Configurations | 703057 | Threads / EU = 7 (p. 3). |
| 6 Memory Views | 703060 | "Required PAT & MOCS Tables" (pp. 20-21): MOCS 3 uncached, PAT 3 UC, PAT 0 WB. |
| 8 Command Stream Programming | 703062 | Command streamer list (p. 30). |
| 9 Render Engine | 703063 | 128 GRFs of 32 bytes (p. 333), payload layout (pp. 318-319, 345-346), 512 bytes of instruction prefetch padding (p. 418). |

Open: whether Xe-LP iGPUs have a compute engine (Vol 8 p. 30 lists a CCS0
register base, Vol 4 lists no compute engine), so `ccs` is `None` and the
transport's engine query decides.

## Xe-LP discrete, 12.10: DG1 (Iris Xe MAX)

"Intel Iris Xe MAX Graphics Open Source PRM for the 2020 Discrete GPU
formerly named DG1", Revision 1.0 (February 2021), Doc Ref
IHD-OS-DG1-Vol *-2.21. Page: `.../developer-reference/1-0/discrete-gpu.html`.

| Volume | ID |
|---|---|
| 1 Preface | 682674 |
| 2a Command Reference: Instructions | 682681 |
| 2b Command Reference: Enumerations | 682682 |
| 2c Registers Part 1 / Part 2 | 682683 / 682684 |
| 2d Command Reference: Structures | 682685 |
| 3 GPU Overview | 682686 |
| 4 Configurations | 682687 |
| 5 Memory Data Formats | 682688 |
| 6 Memory Views | 682689 |
| 7 Memory Cache | 682690 |
| 8 Command Stream Programming | 682691 |
| 9 Render Engine | 682692 |
| 10 Copy Engine | 682693 |
| 11 Media Engine | 682695 |
| 12 Display Engine | 682696 |
| 13 General Assets | 682697 |
| 14 Workarounds | 682698 |

Checked against the TGL layouts the Xe-LP encoder uses, field by field
(dword, bits, name, default):

- Same in DG1 Vol 2a: `PIPELINE_SELECT` (pp. 1091-1093),
  `STATE_BASE_ADDRESS` (pp. 1207-1215), `MEDIA_VFE_STATE` (pp. 675-678;
  the 32 KB URB limit on p. 678), `MEDIA_CURBE_LOAD` (pp. 656-657),
  `MEDIA_INTERFACE_DESCRIPTOR_LOAD` (pp. 658-659), `MEDIA_STATE_FLUSH`
  (pp. 673-674), `GPGPU_WALKER` (pp. 454-457), `MI_NOOP` (p. 989),
  `MI_BATCH_BUFFER_END` (p. 929), `MI_STORE_DATA_IMM` (pp. 1014-1016).
- `PIPE_CONTROL` (pp. 1081-1090): same, except DW1 bit 19 (Global Snapshot
  Count Reset) is reserved on DG1. The encoder does not set it.
- Same in DG1 Vol 2d: `INTERFACE_DESCRIPTOR_DATA` (pp. 666-671),
  `MEMORY_OBJECT_CONTROL_STATE` (p. 695).
- Vol 4 p. 3: Threads / EU = 7. Vol 9 p. 339: 128 GRFs of 32 bytes. Vol 9
  p. 426: 512 bytes of instruction prefetch padding. Vol 8 p. 30: a CCS0
  register base, as on TGL.

Open, so DG1 stays refused:

- The uncached MOCS index. DG1 Vol 6 has no "Required PAT & MOCS Tables"
  section, and no other volume gives the table. Vol 14 p. 19
  (workaround 1608975824) only says MOCS 0 "is usually reserved" and
  mentions MOCS 3; the TGL table is stated for TGL and is not reprinted
  for DG1.
- The PAT table: DG1 Vol 2c has no `PAT_INDEX` registers and no volume
  gives the table for VM binds.

## Xe-HPG, 12.55: DG2 (Alchemist, Arctic Sound-M)

"Intel Arc A-Series Graphics and Intel Data Center GPU Flex Series
Open-Source PRM for the discrete GPUs code named Alchemist and Arctic
Sound-M", Revision 1.0 (March 2023), Doc Ref IHD-OS-ACM-Vol *-3.23. Page:
`.../developer-reference/1-0/alchemist-arctic-sound-m.html`.

| Volume | ID | Facts taken |
|---|---|---|
| 1 Preface | 774452 | Scope: Alchemist and Arctic Sound-M only. |
| 2a Command Reference: Instructions | 774473 | `COMPUTE_WALKER` (pp. 488-494, inline data DW31..38), `CFE_STATE`, `STATE_COMPUTE_MODE`, `STATE_BASE_ADDRESS` (pp. 1294-1301), `PIPE_CONTROL` (pp. 1155-1165), `MI_*`; Large GRF needs Run Alone (p. 1304). |
| 2b Command Reference: Enumerations | 774480 | |
| 2c Registers Part 1 / Part 2 | 774481 / 774482 | `PAT_INDEX` register format (Part 2 pp. 986-987), `LNCFCMOCS0..31` register format (Part 2 pp. 49-51). |
| 2d Command Reference: Structures | 774485 | `INTERFACE_DESCRIPTOR_DATA` (p. 714), `POSTSYNC_DATA`, `MEMORY_OBJECT_CONTROL_STATE` (p. 745). |
| 3 GPU Overview | 774488 | |
| 4 Configurations | 774496 | Threads / EU = 8 (p. 3). |
| 5 Memory Data Formats | 774501 | |
| 6 Memory Views | 774502 | |
| 7 Memory Cache | 774503 | MOCS bits 6:1 index the tables at B020h (pp. 3-4). |
| 8 Command Stream Programming | 774516 | CCS0..CCS3 (p. 33). |
| 9 Render Engine | 774517 | 512 bytes of instruction prefetch padding (p. 401). |
| 10-14 (Copy, Media, Display, SW/HW Interface, Workarounds) | 774518, 774519, 774520, 774521, 774522 | Searched for MOCS/PAT: nothing. |

Open, so the encoder refuses 12.55:

- The uncached MOCS index. All 18 volumes were searched for MOCS and PAT.
  Vol 6 has no "Required PAT & MOCS Tables" section (TGL Vol 6 has one).
  Vol 2c gives only the `LNCFCMOCSx` register format and reset values;
  reset values are not the table the kernel driver programs. Vol 2d p. 745
  and Vol 7 pp. 3-4 only say the index selects a programmable table.
- The PAT table for VM binds: Vol 2c pp. 986-987 gives the `PAT_INDEX`
  register (reset value WB), not the values drivers program.

## Xe-LPG, 12.70 / 12.71 / 12.74: Meteor Lake, Arrow Lake

No PRM. The developer reference lists nothing newer than Alchemist/Arctic
Sound-M, x.org's mirror of Intel's PRMs (`https://www.x.org/docs/intel/`)
has no newer directory, and the ACM preface names only Alchemist and
Arctic Sound-M.

Open: every command layout, the MOCS and PAT tables, threads per EU, the
inline data size.

## Xe2, 20.01 / 20.02 / 20.04: Battlemage, Lunar Lake

No PRM. Not on the developer reference or x.org. On Intel's community
forum, the thread "Xe2 Programmer's Reference Manual" (August 2025,
<https://community.intel.com/t5/Graphics/Xe2-Programmer-s-Reference-Manual/td-p/1708752>)
got only a support reply promising to research it, and "When will Intel
release the PRM for BMG gpu?"
(<https://community.intel.com/t5/Graphics/When-will-Intel-release-the-PRM-for-BMG-gpu/m-p/1750644>)
was still unanswered in June 2026. Intel's Xe2 material that is public
(e.g. the Tech Tour deck "Xe2 and Lunar Lake GPU Deep Dive", document
824434) is architecture marketing without command layouts.

Open: everything listed in `src/intel/cmd/gen20.rs`.

## Xe3, 30.x: Panther Lake

No PRM, as for Xe2.

Open: everything listed in `src/intel/cmd/gen20.rs`.
