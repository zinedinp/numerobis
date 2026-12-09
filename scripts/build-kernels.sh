#!/usr/bin/env bash
# Builds the Emulated kernels (kernels/src/all.cl) for every target, and the
# cooperative matrix GEMMs (kernels/vulkan). Output is checked in under
# kernels/bin, so no toolchain is needed at run time.
#
#   scripts/build-kernels.sh           build into kernels/bin
#   scripts/build-kernels.sh --check   rebuild into a temp dir, fail if kernels/bin differs
#
# Needs: clang (amdgcn, nvptx, spirv64, riscv32 targets) and lld, ptxas for
# cubins, ocloc (Intel compute-runtime) for Intel zebins, glslc (Vulkan SDK)
# for kernels/vulkan, spirv-val (optional). Environment: CLANG, PTXAS,
# OCLOC, GLSLC.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
CLANG=${CLANG:-clang}
PTXAS=${PTXAS:-ptxas}
GLSLC=${GLSLC:-glslc}
OCLOC=${OCLOC:-ocloc}

# The specific targets, and one generic code object per family for the rest
# of it (loaded by the raw `amd` backend):
#   gfx9-generic     Vega (gfx900..gfx90c, incl. the Raven / Renoir APUs)
#   gfx9-4-generic   CDNA 3 (gfx940, gfx941)
#   gfx10-1-generic  RDNA 1 (gfx1010..gfx1013)
#   gfx10-3-generic  RDNA 2 (gfx1030..gfx1036, incl. Rembrandt / Van Gogh / Raphael)
#   gfx11-generic    RDNA 3 and 3.5 (gfx1101..gfx1103, gfx1150..gfx1153)
#   gfx12-generic    RDNA 4 (gfx1201)
AMD_ARCHS=(gfx908 gfx90a gfx942 gfx950 gfx1100 gfx1200
    gfx9-generic gfx9-4-generic gfx10-1-generic gfx10-3-generic gfx11-generic gfx12-generic)
# Intel zebins for the raw `intel` backend (src/intel/program), by ocloc
# device name (check with `ocloc ids <name>`; ocloc versions that don't know
# one are skipped with a warning):
#   tgllp           Tiger Lake (Xe-LP, 12.0)
#   adl-s adl-p     Alder Lake S / P (Xe-LP, 12.0)
#   dg2             Alchemist (Xe-HPG, 12.55)
#   mtl-u mtl-h     Meteor Lake (Xe-LPG, 12.70 / 12.71)
#   arl-h           Arrow Lake H (Xe-LPG, 12.74)
#   bmg             Battlemage (Xe2-HPG, 20.01)
#   lnl-m           Lunar Lake (Xe2-LPG, 20.04)
#   ptl-h ptl-u     Panther Lake (Xe3, 30.x)
# build.rs lists the same names (INTEL_DEVICES): keep both in step.
INTEL_DEVICES=(tgllp adl-s adl-p dg2 mtl-u mtl-h arl-h bmg lnl-m ptl-h ptl-u)
# Kernels whose source never calls nb_fma (only nb_math.h, used by image.cl,
# and nb_emulated.h's nb_mma, used by nb_gemm_f, do). Their float math must
# not be contracted into a float `mad`; integer `mad` is exact and allowed.
INTEL_NO_FMA=(nb_convert nb_int_convert nb_nvfp4_tensor_scale nb_quantize nb_dequantize nb_absmax_block nb_gemm_i)

# sm_75 (Turing) only for the `cuda` backend; the raw path starts at sm_80.
NV_ARCHS=(sm_75 sm_80 sm_89 sm_90 sm_100 sm_120)
# Kept as PTX too: the `cuda` backend lets the driver JIT it on a GPU with
# no cubin of its own (any compute capability from 7.5 up).
NV_PTX=sm_75

check=0
[[ ${1:-} == --check ]] && check=1

out="$root/kernels/bin"
if ((check)); then
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
fi

src="$root/kernels/src/all.cl"
common=(-cl-std=CL2.0 -O3 -nogpulib -ffp-contract=off -cl-fp32-correctly-rounded-divide-sqrt
    -I "$root/kernels/include" -Wall -Werror -Wno-unused-function)

mkdir -p "$out/amd" "$out/nvidia" "$out/spirv" "$out/tt"

# clang links amdgcn with ld.lld; without it the rust-lld of the Rust
# toolchain does the same when it is called by that name.
if ! command -v ld.lld >/dev/null; then
    rust_lld=$(ls "$HOME"/.rustup/toolchains/*/lib/rustlib/*/bin/rust-lld 2>/dev/null | head -1 || true)
    if [[ -n $rust_lld ]]; then
        lld_dir=$(mktemp -d)
        ln -s "$rust_lld" "$lld_dir/ld.lld"
        export PATH="$lld_dir:$PATH"
    fi
fi

for a in "${AMD_ARCHS[@]}"; do
    "$CLANG" "${common[@]}" -target amdgcn-amd-amdhsa -mcpu="$a" "$src" -o "$out/amd/$a-emulated.hsaco"
done

if command -v "$PTXAS" >/dev/null; then
    for a in "${NV_ARCHS[@]}"; do
        ptx="$out/nvidia/$a-emulated.ptx"
        # No jump tables: they become .nv.global.init data plus a .nv.constant4
        # relocation, which the raw loader would have to link.
        "$CLANG" "${common[@]}" -fno-jump-tables -target nvptx64-nvidia-cuda -march="$a" -S "$src" -o "$ptx"
        "$PTXAS" -arch="$a" "$ptx" -o "$out/nvidia/$a-emulated.cubin"
        if [[ $a == "$NV_PTX" ]]; then
            mv "$ptx" "$out/nvidia/compute_${a#sm_}-emulated.ptx"
        else
            rm "$ptx"
        fi
    done
else
    echo "warning: $PTXAS not found, skipping NVIDIA cubins" >&2
fi

"$CLANG" "${common[@]}" -target spirv64 -c "$src" -o "$out/spirv/emulated.spv"

# Intel: stateless A64 buffers only (-cl-intel-greater-than-4GB-buffer-required);
# the loader rejects stateful and bindless ones. ocloc splits -options at
# spaces, so it runs in $root with relative include paths.
if command -v "$OCLOC" >/dev/null; then
    mkdir -p "$out/intel"
    ocl_options="-I kernels/include -cl-std=CL2.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-greater-than-4GB-buffer-required"
    "$OCLOC" --version >"$out/intel/ocloc.version" 2>&1
    for d in "${INTEL_DEVICES[@]}"; do
        if ! "$OCLOC" ids "$d" >/dev/null 2>&1; then
            echo "warning: $OCLOC does not know device $d, skipping it" >&2
            continue
        fi
        work=$(mktemp -d)
        (cd "$root" && "$OCLOC" compile -file kernels/src/all.cl -device "$d" -options "$ocl_options" \
            -out_dir "$work" -output emulated -output_no_suffix)
        mv "$work/emulated.bin" "$out/intel/$d-emulated.bin"
        # No float mad (fused multiply-add) where the source has no nb_fma.
        # TODO: the dump's file names and IGA's operand syntax (`:f`, `:hf`,
        # `:df` float types) are not checked against real ocloc output yet;
        # a missing dump fails the build rather than passing silently.
        "$OCLOC" disasm -file "$out/intel/$d-emulated.bin" -device "$d" -dump "$work/asm" >/dev/null
        for k in "${INTEL_NO_FMA[@]}"; do
            mapfile -t asm < <(find "$work/asm" -name "*$k*.asm")
            if ((${#asm[@]} == 0)); then
                echo "error: $d: no disassembly of $k in $work/asm" >&2
                exit 1
            fi
            if grep -E '(^|[^.[:alnum:]_])mad([^[:alnum:]_]|$).*:(f|hf|df)([^[:alnum:]_]|$)' "${asm[@]}" >&2; then
                echo "error: $d: $k contracts float math into mad" >&2
                exit 1
            fi
        done
        rm -rf "$work"
    done
else
    echo "warning: $OCLOC not found, skipping Intel zebins" >&2
fi

# Matrix engines through Vulkan cooperative matrices (kernels/vulkan): one
# SPIR-V per input / accumulator type, as examples/matrix_probe runs them.
if command -v "$GLSLC" >/dev/null; then
    #        name  acc  A_T        C_T        S_T
    while read -r a acc at ct st; do
        "$GLSLC" --target-env=vulkan1.3 -fshader-stage=compute -O \
            -DA_T="$at" -DC_T="$ct" -DS_T="$st" "$root/kernels/vulkan/gemm_coopmat.comp" \
            -o "$out/spirv/gemm_coopmat_${a}_${a}_${acc}.spv"
    done <<'TYPES'
f16 f32 float16_t float float
f16 f16 float16_t float16_t float
i8 i32 int8_t int32_t int
u8 i32 uint8_t uint32_t int
TYPES
else
    echo "warning: $GLSLC not found, skipping the cooperative matrix kernels" >&2
fi

# Tenstorrent: the same sources as freestanding C for the Tensix BRISC core
# (RV32IM, no FPU: kernels/tt/softfloat.c), linked at L1 address 0 with the
# mailbox runtime (kernels/tt/runtime.c).
"$CLANG" --target=riscv32-unknown-elf -march=rv32im -mabi=ilp32 -std=c11 -O2 -ffreestanding -nostdlib \
    -ffp-contract=off -fno-jump-tables -ffunction-sections -DNB_HOST -Wall -Werror -Wno-unused-function \
    -I "$root/kernels/include" -fuse-ld=lld -Wl,-T,"$root/kernels/tt/tensix.ld" -Wl,--gc-sections -Wl,--build-id=none \
    -o "$out/tt/blackhole-emulated.elf" "$root/kernels/tt/runtime.c" "$root/kernels/tt/softfloat.c"
if command -v spirv-val >/dev/null; then
    spirv-val --target-env spv1.4 "$out/spirv/emulated.spv"
    for f in "$out"/spirv/gemm_coopmat_*.spv; do
        [[ -e $f ]] && spirv-val --target-env vulkan1.3 "$f"
    done
fi

if ((check)); then
    if ! diff -r "$root/kernels/bin" "$out" >/dev/null; then
        diff -rq "$root/kernels/bin" "$out" || true
        echo "kernels/bin is stale: run scripts/build-kernels.sh" >&2
        exit 1
    fi
    echo "kernels/bin is up to date"
else
    du -ach "$out"/*/* | tail -1
fi
