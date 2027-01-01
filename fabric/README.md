# Fabric laboratory — PCIE-X1-LAYER-FABRIC-001 / Draft-HOLD

Owned source: fabric/, benchmarks/pcie/, evidence/fabric/. No driver, hardware, model-download or merge authority. The Node ESM host implementation is dependency-free; CUDA C++ is a separate bounded owner-operated benchmark. Node 22 is a candidate local replay toolchain; host execution receipt distinguishes V8 function-body evaluation from Node module/CLI execution.

## Inputs and replay

From repository root:
```sh
node fabric/cli.mjs test
node fabric/cli.mjs validate-topology fabric/fixtures/6-shared.json
node fabric/cli.mjs plan fabric/fixtures/6-shared.json fabric/fixtures/model-40.json 6 link-aware
node fabric/cli.mjs simulate fabric/fixtures/6-shared.json fabric/fixtures/model-40.json fabric/fixtures/placement-6-shared.json fabric/fixtures/schedule-options.json
node fabric/cli.mjs load fabric/fixtures/6-shared.json fabric/fixtures/model-40.json fabric/fixtures/placement-6-shared.json fabric/fixtures/schedule-options.json
node fabric/cli.mjs compare fabric/fixtures/6-shared.json fabric/fixtures/model-40.json fabric/fixtures/schedule-options.json
```

Topology v1 comes from #3. Stable sanitized IDs and board aliases are supplied by commissioning, not inferred from ordinal; private PCI/UUID mapping remains local. Generation/width are interpreted as negotiated values when supplied with observed provenance, never inferred from nominal slot width. Null/unknown means no bandwidth estimate. v1 cannot encode nominal and negotiated separately, nor CPU/chipset root kind; propose a future additive contract with explicit link provenance/root kind and verified route paths. Synthetic fixtures span 1/2/4/6 devices, reversed ordinals, 1/2/3 boards, native/x1/shared/mixed links and two NUMA nodes. Shared upstream is serialized by resource ID; a verified peer API capability alone never establishes wire route.

Model input is a lane-local manifest shaped like model-40.json. It includes complete model id/revision/shard SHA256s, requested context and cache dtype, per-layer named **whole tensors** (exact integer byte sizes, including experts), per-layer KV/recurrent allocation, compute estimates, explicit embedding/output tensors, host-resident PLE tensor names/bytes/dtype, workspace/reserve/backend allocations and host staging. For observed plans require `tensor_source: authenticated_manifest`, exact `tensor_manifest_sha256`, runtime build identity and `device_max_tensor_bytes` per admitted alias. These are caller-supplied provenance from #3/#1, not independent proof of GGUF file bytes or allocation maxima. Missing actual data BLOCKS admission. Compute estimates are assumptions. A real manifest must derive bytes from actual authenticated tensor metadata rather than published model sizes, account for tied weights without double counting, represent all non-decoder allocations and identify actual host tensor placement. The current planner owns whole GPU decoder layers plus host tensors; mixed CPU-layer/expert-cache research is not admitted here.

DP state is (device mask, last device, covered prefix); up to six devices and 128 layers. Each segment has one half-open interval, includes first/last embedding/head, and checks memory and maximum tensor allocation. Equal-layer, byte-balanced, compute-aware and link-aware scores are explicitly heuristic additive objectives, not guaranteed measured throughput optima. Link-aware score uses synthetic transfer cost and board-transition penalty. Exact brute-force reference covers small cases across all four objective modes. Plan ID is SHA256 over canonical topology, input manifest and placement content. Recomputed identity detects changed context, bytes or assignment. FIT_ESTIMATE is never physical fit.

Discrete-event reference uses per-request cache identities, serial compute per GPU and copy resources for endpoint and shared upstream paths, conservative link serialization and bounded event budget. Concurrent independent KV/recurrent allocations are checked against individual budgets. Compute/copy overlap across separate resources is a modelling assumption. A 4096-byte example activation is illustrative only, not Qwen4 graph traffic; add exact graph data from #4 before real projection. PLE CPU lookup, expert/cache traffic, embeddings/output computation, synchronization and backend-specific overlap require measurements; no single-vector assumption is admission. Load reference models sequential chunked GPU weight copies, excludes disk/page faults/host PLE load. Matrix separates load/prefill/decode and latency vs aggregate throughput. Independent workers replicate host memory rather than assume sharing; CPU-only control is a model, not execution.

## Runtime and trace handoff

`handoff TOPO MODEL PLAN RUNTIME` emits ordered aliases, exact intervals, memory budgets, first embedding/last output device and host tensor list. It returns null argv unless supplied observed topology plus exact plan, model, runtime, context, cache, assignments and runtime-verified placement/argv evidence. No guessed flags, command execution or PLE override. #1's pinned runtime/placement.py proposes (but blocks) launch flags and has an independent v1 budget/coverage validator; device alias mapping and exact binary help remain prerequisites.

`trace TOPO MODEL PLAN EVENTS COVERAGE` is the strict trace adapter. Each event identifies event_id, copy_id, request_id, cache_id, token_index, directed aliases, stage (load/prefill/decode/transfer), purpose (activation/weight/ple/kv/recurrent/other), kind (direct/host_staged/unknown), integer api_bytes, nullable wire_bytes, nullable elapsed_us/wait_us, link_ids and observation (exact/proxy). Stage leg groups share copy_id/request_id/stage; staged paths count two API copies and one logical payload, never infer PCIe wire bytes. Coverage binds topology_id, plan_id, runtime_id, model_digest (SHA256 canonical model object), scope, decode_tokens, instrumentation, dropped_events, complete. Only a positive decode witness with all_backend_copy_paths instrumentation and zero dropped events can support a zero-copy result. A nonzero exact decode weight copy falsifies strict no-weight-copy; proving repeated full model weight streaming also requires tensor identities and coverage. Actual instrumentation must come from #1 and be independently authenticated; the adapter cannot certify self-attested runtime receipts. `account EVENTS COVERAGE` is a low-level synthetic aggregation control, not an admission interface.

## Evidence
Current evidence matrices are synthetic/modelled; legacy synthetic-matrix.json records the initial source checkpoint and is historical, not current acceptance. synthetic-matrix-v2.json is the current modelled stage-separated matrix. matched-modelled-comparison.json compares CPU, split model and independent workers. Read benchmark README for explicit physical gates. CUDA compile, native device execution, true runtime copies, real model placement and physical topology all remain blocked/not run.

## Single-die HC projection placement / traffic accounting (CPU only)

`fabric/hc_residency.py` compares the existing one-slot helper with a
hypothetical retained multi-slot placement using exact selected projection
descriptors and explicitly grouped graph calls. See
[HC residency receipt](../evidence/fabric/HC-RESIDENCY-20270101.md) for
commands, constraints and separately replayed prior observed evidence.
