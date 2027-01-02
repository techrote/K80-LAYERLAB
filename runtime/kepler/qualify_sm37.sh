#!/usr/bin/env bash
# Compile-only witness. Uses provisioned, independently verified toolchains;
# never fetches packages, installs a driver, or launches the CUDA executable.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "usage: bash qualify_sm37.sh CUDA_ROOT HOST_GXX HOST_SYSROOT NEW_OUTPUT_DIR" >&2
    exit 2
fi
cuda=$(realpath "$1")
cxx=$(realpath "$2")
sysroot=$(realpath "$3")
if [[ -e "$4" || -L "$4" ]]; then
    echo "FAIL output must not already exist" >&2
    exit 2
fi
out=$(realpath -m "$4")
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
nvcc="$cuda/bin/nvcc"
dump="$cuda/bin/cuobjdump"
[[ -x "$nvcc" && -x "$dump" && -x "$cxx" && -d "$sysroot/usr/include" ]]
if [[ -f "$cuda/lib/libcudart_static.a" ]]; then
    lib="$cuda/lib"
else
    lib="$cuda/lib64"
fi
[[ -f "$lib/libcudart_static.a" && -f "$lib/libcudadevrt.a" ]]
# Refuse existing output, including symbolic links: never overwrite a witness.
[[ ! -e "$out" && ! -L "$out" ]]
mkdir -- "$out"
export PATH="$cuda/bin:$(dirname "$cxx"):$PATH"
"$nvcc" --version | tee "$out/nvcc-version.txt"
grep -Eq 'release 11\.[0-9]+' "$out/nvcc-version.txt"
"$cxx" --version | tee "$out/host-version.txt"
"$dump" --version > "$out/cuobjdump-version.txt"
flags=(-std=c++17 -O2 -ccbin "$cxx" -Xcompiler "--sysroot=$sysroot"
       -gencode arch=compute_37,code=sm_37 --fmad=false --ftz=false -Xptxas=-v)
"$nvcc" "${flags[@]}" -c "$src/packed_cuda.cu" -o "$out/packed_cuda.o" 2>&1 | tee "$out/compile.log"
"$nvcc" "${flags[@]}" -L"$lib" "$src/owner_witness.cu" "$out/packed_cuda.o" \
    -o "$out/owner-witness" 2>&1 | tee "$out/link.log"
"$dump" --list-elf "$out/owner-witness" | tee "$out/elf.txt"
"$dump" --list-ptx "$out/owner-witness" 2>&1 | tee "$out/ptx.txt"
"$dump" --dump-sass "$out/owner-witness" > "$out/owner.sass"
python3 - "$out" <<'PY'
import collections
import pathlib
import re
import sys

out = pathlib.Path(sys.argv[1])
elf = (out / "elf.txt").read_text()
ptx = (out / "ptx.txt").read_text()
sass = (out / "owner.sass").read_text()
images = re.findall(r"^ELF file\s+\d+: (.+)$", elf, re.MULTILINE)
arches = re.findall(r"^arch = (\S+)$", sass, re.MULTILINE)
if not images or not all(i.endswith(".sm_37.cubin") for i in images):
    sys.exit("FAIL missing or mixed native ELF targets")
if not arches or set(arches) != {"sm_37"} or "packed_kernel" not in sass:
    sys.exit("FAIL missing packed kernel or mixed SASS targets")
if "No PTX file found" not in ptx or re.search(r"^PTX file\s+\d+:", ptx, re.MULTILINE):
    sys.exit("FAIL PTX-only fallback or indeterminate native-only evidence")
ops = collections.Counter(re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?P\d\s+)?([A-Z][A-Z0-9_.]*)", sass))
if any(not ops[x] for x in ("FADD", "FMUL", "BAR.SYNC")):
    sys.exit("FAIL expected FP32 shared-reduction instructions absent")
if any(k.split(".")[0] in {"FFMA", "DP4A", "HMMA", "IMMA"} for k in ops):
    sys.exit("FAIL unexpected fused FP32 or later-architecture instructions")
print(f"SM37 COMPILE PASS cubins={len(images)} instructions={sum(ops.values())} "
      f"FADD={ops['FADD']} FMUL={ops['FMUL']} BAR.SYNC={ops['BAR.SYNC']} "
      "ptx=none gpu_execution=NOT_RUN")
PY
(cd -- "$out" && sha256sum packed_cuda.o owner-witness owner.sass > SHA256SUMS)
