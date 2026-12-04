# Kepler runtime lane — experimental / Draft-HOLD

This lane delivers a native C++ scalar packed-weight reference, a pinned upstream build profile, a conservative placement adapter, and a bounded local CPU completion witness. It is **not** a successfully built llama.cpp backend or a runnable K80 inference system. No owner GPU access or model acquisition occurred.

## Reproduce the executed host controls

From the LayerLab repository root, with existing C++17/CMake/Ninja/Python tools:

```sh
cmake -S runtime -B /tmp/layerlab-ref-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/layerlab-ref-release --parallel 2
ctest --test-dir /tmp/layerlab-ref-release -V
cmake -S runtime -B /tmp/layerlab-ref-ubsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=undefined -fno-sanitize-recover=all"
cmake --build /tmp/layerlab-ref-ubsan --parallel 2
ctest --test-dir /tmp/layerlab-ref-ubsan -V
python3 runtime/test_interfaces.py -v
python3 runtime/test_cpu_control.py -v
python3 runtime/placement.py contracts/examples/topology.synthetic.json contracts/examples/placement.synthetic.json
```

The first eight commands were executed against the seven source files bound to the qualification receipt. The last is an illustrative integration command; the actual repository examples were read remotely, not materialized into this isolated build environment. The interface tests use independent synthetic v1-shaped fixtures. The adapter performs semantic checks, not full JSON Schema validation; apply the integration-owned schemas separately. Its proposals always remain BLOCKED.

The scalar reference supports F32, F16-storage and packed Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K. It reads byte-aligned or unaligned little-endian blocks and computes in FP32 without expanding complete weight rows. The fixture suite uses deterministic analytic expected weights and dot products, simple RMSNorm, rotary pair, single-head attention, two-layer dense matvec/logits and top-k packed MoE with shared expert controls. These are synthetic operator-level checks, not real GGUF inference, grouped-query attention, full transformer/MoE graph, token generation or model-quality evidence. No experimental binary-basis arithmetic is mixed in.

## Pinned upstream build, not yet executed successfully

See [compatibility/source and gate ledger](../compatibility/STATUS.md). Supply a clean, already acquired and reviewed llama.cpp checkout at the selected exact commit/tree. The build script verifies these and rejects any local changes or extra ignored/untracked content. It requests an external fresh build directory and disconnected FetchContent. It records tools, flags and produced artifact hashes after a successful build. Do not automatically acquire models or install dependencies.

CPU profile example (replace paths with existing reviewed tools):

```sh
python3 compatibility/build.py build --pin qwen4 \
  --source /path/to/pinned-llama.cpp --build /path/to/new-cpu-build \
  --cmake /usr/bin/cmake --ninja /usr/bin/ninja \
  --cc /usr/bin/gcc --cxx /usr/bin/g++
```

For CUDA build-only preparation, use an existing complete CUDA 11.8 toolkit, matching GCC/G++ 11.x and explicit paths. This command does not execute any GPU kernels; actual positive compilation is unverified. Do not install or activate hardware as part of it.

```sh
python3 compatibility/build.py build --pin qwen4 \
  --source /path/to/pinned-llama.cpp --build /path/to/new-cuda-build \
  --cmake /usr/bin/cmake --ninja /usr/bin/ninja \
  --cc /usr/bin/gcc-11 --cxx /usr/bin/g++-11 \
  --cuda --cuda-root /path/to/existing-cuda-11.8
```

After successful compilation, inspect the actual ggml-cuda shared library, not the CLI or a PTX-only image:

```sh
python3 compatibility/build.py inspect \
  --artifact /path/to/new-cuda-build/bin/libggml-cuda.so \
  --cuobjdump /path/to/existing-cuda-11.8/bin/cuobjdump
```

Preserve complete build/inspection logs locally. A native cubin and nonempty sm_37 SASS are necessary but do not establish dispatch/operator fidelity. Verify the actual linked CUDA/cuBLAS libraries and driver compatibility before owner-controlled execution. The old donor can be selected with --pin older for a conventional dense comparison, never assumed Qwen4-capable. No upstream patches have been introduced.

## First real CPU completion gate (not run)

Commissioning #3 must supply an approved, small dense single-shard GGUF (up to 2 GiB), exact model revision and SHA-256, tokenizer/template and license record. After the above CPU-only build succeeds, and only after specific owner approval for that local model:

```sh
python3 runtime/cpu_control.py \
  --build /path/to/new-cpu-build --model /path/to/approved-model.gguf \
  --model-id exact-registry-id --revision exact-model-revision \
  --sha256 exact-64-character-sha256 --output /path/to/new-local-receipt \
  --max-seconds 60 --owner-approved-local-cpu
```

The wrapper verifies the manifest and all listed binary hashes, model magic/size/hash, CPU-only flags and exact binary help before invoking a raw completion, 512 context, 16 generated token cap, fixed seed, two CPU threads, F16 K/V, flash attention off, no fit/context shifts/warmup, no device or server. It uses a clean local environment and never downloads weights. A zero process exit is **INCONCLUSIVE**, not model PASS: compare tokens/logits, inspect actual backend, enforce effective limits and verify loaded tensor identities. Receipts contain local paths and must be sanitized before publication. Seven wrapper tests used a fake parser and fictional GGUF bytes; they are not runtime/model tests. The wrapper trusts an independently reviewed build manifest and does not itself prove dynamic linker resolution or model structural validity.

## Placement/copy handoff to Fabric and Commissioning

`runtime/placement.py` consumes contract v1 topology/placement; exact canonical input digests, alias order, proposed flags, modelled per-layer assignment, input and output owners are returned. It checks budgets separately per device and host, complete nonoverlapping intervals, known identities and resident-mode restrictions. No CUDA ordinal is treated as a physical identity.

**Output-layer correction:** pinned llama.cpp `src/llama-model.cpp` counts the output projection as an additional offload layer. Its GPU starting index is max(n_layer_all + 1 - n_gpu_layers, 0). For a conventional four-layer plan with two decoder layers on each GPU, proposed --gpu-layers is 5 and --tensor-split is 2,3, not 4 and 2,2. The final share includes the output projection, which must be separately budgeted by #2. Input is assigned to CPU in the pinned source. The adapter reproduces the source float32 split normalization and upper_bound rule and refuses mismatches. It does not infer actual tensor placement or resolve device names; use exact binary --help/--list-devices under appropriate authorization and map stable sanitized aliases independently. Use --fit off to avoid silent automatic fitting. The source inserts CPU buffer types as fallback; actual allocation and dispatch must prove no unapproved fallback. GPU argv is incomplete until these gates and output-layer budget are bound.

The conservative build disables peer copy, CUDA graphs, FA, NCCL and VMM. Actual host staging implementation and measured transfers are unqualified. The bounded byte-copy fixture models two host-staging legs, separate logical bytes and copy counts, with observed wire bytes explicitly unavailable. Do not treat Python fixture copies as PCIe observations. Log actual load/prefill/decode separately, including weight/activation/PLE/cache/recurrent traffic and CPU fallback.

Qwen4 PLE placement is deliberately not inferred. The pinned parser recognizes --ple as an alias for --shard and --override-tensor; the exact PLE tensor name, GGUF pairing, override destination and effective CPU/GPU residency still require #4/#3 evidence. No flagship model run is authorized by this lane.

## Handoff state

Source-bound receipt: [qualification](../evidence/runtime/host-qualification.txt), [benchmark receipt](../evidence/runtime/host-operator.json). See the [gate ledger](../compatibility/STATUS.md) for remaining blockers. Keep the PR Draft/HOLD, issue open and main untouched. 
