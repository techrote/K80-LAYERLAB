# Native SM3.7 packed expert-matvec reference — Draft/HOLD

This is an intentionally small **ordinary arithmetic** operator path for GK210,
not a completed inference engine or a performance-optimized Strata backend.
No Tensor Core, DP4A, half arithmetic intrinsic, CUB, warp-mask, NCCL or
modern memory API is required. Half scales are decoded from little-endian bytes;
all multiply/accumulate and shared-memory tree reductions are FP32. Weights
remain packed in their allocated bank, with no expanded full matrix.

## Contract

- Four standard GGML formats: Q6_K (210 bytes/256 values), Q5_K (176/256),
  Q4_K (144/256), and Q8_0 (34/32). Strata packs or MXFP4/IQ layouts are NOT
  implicitly interchangeable. Unsupported formats reject.
- A bank is contiguous **local expert slot → output row → packed input-width
  blocks**, fast-first GGML dimension order. Dense use is one slot. Each
  invocation consumes one token and ordered *local* selected slot indices;
  the caller derives slot mapping and exact byte extents from its authenticated
  tensor metadata. Repeated slots are valid distinct requests at this layer.
- Each CUDA block evaluates one (selected route, output row); exactly 128
  threads accumulate strided packed dot partials, then reduce a shared tree.
  No assumption that contiguous expert IDs have equal GPU residency beyond the
  supplied actual local bank. Only current-device, nonoverlapping, caller-owned
  buffers and stream are accepted. Their declared extents must be exact;
  pointer allocation validity and device identity are caller responsibilities.
  No transfer, allocation, context selection, synchronization or fallback is
  hidden in launch_packed. The CUDA error is launch-only; callers complete the
  stream and inspect every status. A failed slot/numeric value produces zero
  and a non-OK status. No invalid result may be consumed.
- Shared input by default (gate/up projections). Set Shape.route_inputs for
  route-major activations, e.g. gated expert-specific vectors for down.
  Outputs are route-major, unweighted. Host join_routes receives each
  recovered route's original ordinal, exact precomputed router weight and
  optional shared contribution. Out-of-order completions are reassembled in
  canonical route order. No top-k selection, gate normalization, SiLU or other
  activation formula is invented. Missing/duplicate routes, failed status or
  nonfinite values reject without changing the caller's joined output.
- Host and GPU reference share arithmetic, with contraction disabled for the
  intended native compiler. Independent fixture construction/checks use
  analytic scalar expected values, not a second copy of the tested decoder.

## KAT-Coder Q6_K workstream

The KAT fabric lane's separately verified GGUF header identifies qwen35moe,
40 decoder blocks, hidden width 2048, 128 routed experts and 8 selected experts,
FF width 512; payload has both Q6_K and F32 tensors. For packed routed
gate/up matrices [2048,512,128] (fastest dimension first), each row uses
8*210=1680 bytes and each expert 512*1680=860160 bytes. Routed down
[512,2048,128] uses 2*210=420 bytes per row, again 860160 bytes/expert.
CPU witness uses those exact row/column/selected-count dimensions with eight
synthetic local experts and distinct route-major down input vectors.

During whole-layer placement each local GPU evaluates its own resident Q6_K
bank using this kernel, with an explicitly transferred activation at a layer
boundary. Fabric owns the actual placement/memory/copy contract. Separate
route-bank partition is exposed to qualify an alternative, not a mandate to
split experts across PCIe or to add repeated traffic. Each bank's outputs can
be copied to CPU and joined in original route order; tests include two
synthetic local-bank partitions. No peer connection or board identity is
inferred from device ordinal. No throughput, real model generation or complete
KAT graph claim: the full attention/recurrent/DeltaNet and F32 operations,
router, gated FFN activation, graph mapping, model/tokenizer loader and
runtime-integrated copy accounting remain required.

## Build and qualify — only where tools are already approved and installed

CPU-only C++17, no CUDA runtime needed:
```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  runtime/kepler/test_packed.cpp -o /tmp/layerlab-packed-test
/tmp/layerlab-packed-test
```

Optional compile-only CUDA target is OFF by default. When existing NVIDIA
CUDA 11.x and compatible host compiler/CMake are available, use:
```sh
cmake -S runtime -B /path/to/new-build -DLAYERLAB_BUILD_SM37=ON \
  -DCMAKE_CUDA_COMPILER=/path/to/existing/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/path/to/matched/host-cxx
cmake --build /path/to/new-build --target layerlab-kepler layerlab-kepler-owner-witness
/path/to/existing/cuobjdump --dump-sass /path/to/new-build/layerlab-kepler-owner-witness
```
Inspect for actual sm_37 code/SASS; compilation alone is not native execution.
CMake sets 37-real and source rejects other device architectures. Disable
FMA contraction and flush-to-zero in CUDA; legacy driver/runtime/native-code
compatibility must be separately proven. Do not install/upgrade drivers or
toolkits automatically or execute the GPU witness during build/CTest.

A second build-only path for Linux using already provisioned, independently
verified CUDA 11.x and a compatible host compiler/sysroot is:

```sh
bash runtime/kepler/qualify_sm37.sh /path/to/cuda /path/to/g++ \
  /path/to/compatible/sysroot /path/to/new-output
```

This requires Bash, Python 3, GNU coreutils and NVIDIA's `cuobjdump`; it
never runs the witness. It preserves compiler output, cubin/PTX listings,
SASS and binary SHA-256 digests. It checks native-only SM3.7 images, presence
of the packed kernel/shared reduction, and absence of PTX fallback,
FP32 FMA or later dot/tensor instructions in the emitted SASS. The independently
verified compile-only checkpoint on CUDA 11.8.89, GCC 11.3.0 and a Debian
Bookworm glibc 2.36 sysroot is recorded in
[the January 1 receipt](../../evidence/runtime/native-sm37-compile-20270101.md).
It does not establish native device execution or Windows portability.

An independent, expressly owner-authorized bounded device stage can run the
small synthetic witness with **explicit observed device ordinals**. It refuses
without the exact `--owner-approved-gk210 --devices <ordinal> [<ordinal>]`
argument shape and checks selected compute capability 3.7 before allocations.
It does not assume two selected ordinals share a board. Single device covers
all four formats, route-local inputs and invalid routes/nonfinite inputs;
two-device mode also evaluates independently staged Q6_K route banks with a
host result join. Each transfer is explicit; printed requested byte lengths
are not wire measurements. Physically qualify cooling, power, device health
and native runtime per AGENTS.md before owner-operated execution. No open-ended
stress or automatic progression. See the separate evidence receipt.

## Sources and limitations

Block layout verified against existing LayerLab runtime/reference.cpp
and pinned [GGML common layout](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/ggml/src/ggml-common.h)
and [scalar dequantization definitions](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/ggml/src/ggml-quants.c).
The standalone implementation is local and introduces no vendor patch or
redistributed upstream source. Strata's resident expert/heterogeneous
architecture is an inspiration; no unsupported Strata packet format is
claimed compatible. See [CUDA 11.8 Programming Guide](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html)
and [NVIDIA architecture matrix](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html).
`cudaPeekAtLastError` is not dispatch proof. The shared reduction is designed
for compatibility/reference correctness, not claimed optimal. Actual native
build and hardware qualification are separate gates.

## Optional resident strided warp path (CPU-qualified; native compilation HOLD)

`packed_strided.hpp` describes a separate view with explicit row/slot byte
strides and optional route input stride in FP32 elements. Buffer spans are
exact from the beginning through the last physically required byte/value,
excluding trailing alignment padding. Adjacent rows/slots/inputs may not
overlap. A logical tail must have a complete stored packed block; only its
logical values are decoded and multiplied. A shared input must have stride
zero. Router IDs remain caller-translated local slots.

`launch_strided` in `packed_strided_cuda.hpp` accepts the existing persistent
device buffer arrangement directly; it allocates nothing or copies nothing.
Outputs and statuses remain dense route-major. It is an opt-in candidate,
never the default or an automatic fallback. Each 128-thread block evaluates
four output rows via four complete warps, reducing with Kepler-compatible
legacy shuffle rather than a full-block shared-memory tree. Q8_0 decodes
one half scale per warp/block and broadcasts it; Q4_K/Q5_K/Q6_K retain
the existing verified scalar byte decoder. The ordering differs from
the original 128-lane path, hence arbitrary FP32 results need not be
bit-identical; the CPU warp ordering plus independent analytic fixtures
are the reference. No speedup is established before physical measurement.

This lane does not implement device memory ownership, graph mapping, PLE
lookup or GGUF loading; integration can retain its existing owned buffers and
pass the explicit view once a compatible build and device witness succeed.
Host allocation/device-alias legality remains the owner of the resident
context. The CUDA 11.4/MSVC host compiler mismatch currently blocks a native
object; do not use the optional path as an admitted GPU implementation.
See [strided receipt](../../evidence/runtime/strided-sm37-20270101.md).
