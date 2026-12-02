#!/usr/bin/env python3
"""Generates src/pci/arch/generated.rs: the device ids of the GPU generations
that no longer get new ones, from the lists drivers keep.

    python scripts/gen-pci.py PCI_IDS MESA_PCI_IDS_DIR AMDGPU_DRV_C          # write
    python scripts/gen-pci.py PCI_IDS MESA_PCI_IDS_DIR AMDGPU_DRV_C --check  # fail if out of date

- Intel Gen6 to Gen11: Mesa's `include/pci_ids/crocus_pci_ids.h` and
  `iris_pci_ids.h` (`CHIPSET(id, family, ...)`).
- AMD TeraScale 1 to 3: Mesa's `r600_pci_ids.h`; GCN 1 to 5: Mesa's
  `radeonsi_pci_ids.h` and the kernel's
  `drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c` (`.driver_data = CHIP_...`).
- NVIDIA Tesla, Fermi, Kepler: pci.ids (https://pci-ids.ucw.cz), whose
  NVIDIA names start with the chip (`GF108 [GeForce GT 430]`); nouveau
  keeps no id list.

Newer generations keep hand-written ranges in their vendor module, so ids
that ship after a table was made still land. Only the standard library is
used; the output goes through rustfmt.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "pci" / "arch" / "generated.rs"

# Mesa's Intel family prefix -> IntelArch variant.
INTEL = {
    "snb": "Gen6",
    "ivb": "Gen7",
    "byt": "Gen7",
    "hsw": "Gen7_5",
    "bdw": "Gen8",
    "chv": "Gen8",
    "skl": "Gen9",
    "kbl": "Gen9",
    "cfl": "Gen9",
    "bxt": "Gen9",
    "glk": "Gen9",
    "icl": "Gen11",
    "ehl": "Gen11",
}

# AMD family (Mesa's name, the kernel's without `CHIP_`) -> AmdArch variant.
AMD = {
    **{f: "TeraScale1" for f in [
        "R600", "RV610", "RV620", "RV630", "RV635", "RV670", "RS780", "RS880",
        "RV710", "RV730", "RV740", "RV770"]},
    **{f: "TeraScale2" for f in [
        "CEDAR", "REDWOOD", "JUNIPER", "CYPRESS", "HEMLOCK", "PALM", "SUMO",
        "SUMO2", "BARTS", "TURKS", "CAICOS"]},
    **{f: "TeraScale3" for f in ["CAYMAN", "ARUBA"]},
    **{f: "Gcn1" for f in ["TAHITI", "PITCAIRN", "VERDE", "OLAND", "HAINAN"]},
    **{f: "Gcn2" for f in ["BONAIRE", "KAVERI", "KABINI", "HAWAII", "MULLINS"]},
    **{f: "Gcn3" for f in ["TOPAZ", "TONGA", "CARRIZO", "FIJI", "STONEY"]},
    **{f: "Gcn4" for f in ["POLARIS10", "POLARIS11", "POLARIS12", "VEGAM"]},
    **{f: "Gcn5" for f in ["VEGA10", "VEGA12", "VEGA20", "RAVEN", "RENOIR"]},
}

# pci.ids chip prefix -> NvidiaArch variant (matched on the name's first word).
NVIDIA = [
    (re.compile(r"^(G8[046]|G9[2468]|GT200|GT21[5678]|C7[789AB]|MCP7[789]|MCP89)"), "Tesla"),
    (re.compile(r"^GF1[01]\d"), "Fermi"),
    (re.compile(r"^GK(10[467]|110|180|208|210|20A)"), "Kepler"),
]
# Only the graphics functions: their names carry a product in brackets.
NVIDIA_GPU = re.compile(r"\[(GeForce|Quadro|NVS|Tesla|ION|GRID)[^\]]*\]")

CHIPSET = re.compile(r"CHIPSET\(\s*0x([0-9a-fA-F]+)\s*,\s*(\w+)")
R600 = re.compile(r"CHIPSET\(\s*0x([0-9a-fA-F]+)\s*,\s*\w+\s*,\s*(\w+)\s*\)")
AMDGPU = re.compile(r"PCI_DEVICE\(0x1002,\s*0x([0-9a-fA-F]+)\)\s*,\s*\.driver_data\s*=\s*CHIP_(\w+)")


def fail(msg):
    print(f"gen-pci: {msg}", file=sys.stderr)
    sys.exit(1)


def put(table, device, arch, source):
    if table.get(device, arch) != arch:
        fail(f"{source}: 0x{device:04x} is both {table[device]} and {arch}")
    table[device] = arch


def intel(mesa):
    table = {}
    for name in ["crocus_pci_ids.h", "iris_pci_ids.h"]:
        for m in CHIPSET.finditer((mesa / name).read_text(encoding="utf-8")):
            arch = INTEL.get(m.group(2).split("_")[0])
            if arch:
                put(table, int(m.group(1), 16), arch, name)
    return table


def amd(mesa, amdgpu):
    table = {}
    for m in R600.finditer((mesa / "r600_pci_ids.h").read_text(encoding="utf-8")):
        arch = AMD.get(m.group(2))
        if arch:
            put(table, int(m.group(1), 16), arch, "r600_pci_ids.h")
    radeonsi = re.compile(r"CHIPSET\(\s*0x([0-9a-fA-F]+)\s*,\s*(\w+)\s*\)")
    for m in radeonsi.finditer((mesa / "radeonsi_pci_ids.h").read_text(encoding="utf-8")):
        arch = AMD.get(m.group(2))
        if arch:
            put(table, int(m.group(1), 16), arch, "radeonsi_pci_ids.h")
    for m in AMDGPU.finditer(amdgpu.read_text(encoding="utf-8")):
        arch = AMD.get(m.group(2))
        if arch:
            put(table, int(m.group(1), 16), arch, "amdgpu_drv.c")
    return table


def nvidia(pci_ids):
    table = {}
    vendor = None
    for line in pci_ids.read_text(encoding="utf-8", errors="replace").splitlines():
        if line and not line.startswith(("\t", "#")):
            vendor = line[:4]
            continue
        if vendor != "10de" or not line.startswith("\t") or line.startswith("\t\t"):
            continue
        device, _, name = line.strip().partition("  ")
        if not NVIDIA_GPU.search(name):
            continue
        for pattern, arch in NVIDIA:
            if pattern.match(name):
                put(table, int(device, 16), arch, "pci.ids")
                break
    return table


def arms(table):
    """`a..=b | c` per architecture, in the order of the ids."""
    by_arch = {}
    for device in sorted(table):
        by_arch.setdefault(table[device], []).append(device)
    out = {}
    for arch, ids in by_arch.items():
        runs = []
        for d in ids:
            if runs and runs[-1][1] == d - 1:
                runs[-1][1] = d
            else:
                runs.append([d, d])
        out[arch] = " | ".join(
            f"0x{a:04X}" if a == b else f"0x{a:04X}..=0x{b:04X}" for a, b in runs
        )
    return out


def emit(vendor, enum, doc, table, order):
    lines = [f"/// {doc}", f"pub(super) const fn {vendor}(device: u32) -> Option<{enum}> {{",
             "    Some(match device {"]
    arms_ = arms(table)
    for arch in order:
        if arch in arms_:
            lines.append(f"        {arms_[arch]} => {enum}::{arch},")
    lines += ["        _ => return None,", "    })", "}"]
    return lines


def generate(pci_ids, mesa, amdgpu):
    out = [
        "//! Device ids of the GPU generations that get no new ones. Generated by",
        "//! `scripts/gen-pci.py` from Mesa's `include/pci_ids`, the kernel's",
        "//! `amdgpu_drv.c` and pci.ids; do not edit.",
        "",
        "#![allow(clippy::too_many_lines, reason = \"tables: one arm per generation\")]",
        "",
        "use super::{AmdArch, IntelArch, NvidiaArch};",
        "",
    ]
    out += emit("intel", "IntelArch", "Intel Gen6 to Gen11.", intel(mesa),
                ["Gen6", "Gen7", "Gen7_5", "Gen8", "Gen9", "Gen11"])
    out.append("")
    out += emit("amd", "AmdArch", "AMD TeraScale 1 to GCN 5.", amd(mesa, amdgpu),
                ["TeraScale1", "TeraScale2", "TeraScale3", "Gcn1", "Gcn2", "Gcn3", "Gcn4", "Gcn5"])
    out.append("")
    out += emit("nvidia", "NvidiaArch", "NVIDIA Tesla to Kepler.", nvidia(pci_ids),
                ["Tesla", "Fermi", "Kepler"])
    return "\n".join(out) + "\n"


def rustfmt(source):
    try:
        out = subprocess.run(
            ["rustfmt", "--edition", "2024", "--emit", "stdout"],
            input=source.encode(), capture_output=True, check=True,
        )
    except FileNotFoundError:
        fail("rustfmt not found (rustup component add rustfmt)")
    except subprocess.CalledProcessError as e:
        fail(f"rustfmt failed:\n{e.stderr.decode()}")
    return out.stdout.decode().replace("\r\n", "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pci_ids", type=Path, help="pci.ids")
    ap.add_argument("mesa", type=Path, help="Mesa's include/pci_ids")
    ap.add_argument("amdgpu", type=Path, help="the kernel's amdgpu_drv.c")
    ap.add_argument("--check", action="store_true", help="fail if the file is out of date")
    args = ap.parse_args()
    source = rustfmt(generate(args.pci_ids, args.mesa, args.amdgpu))
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != source:
            fail(f"{OUT.relative_to(ROOT)} is out of date; run without --check")
        print(f"{OUT.relative_to(ROOT)} is up to date")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(source, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
