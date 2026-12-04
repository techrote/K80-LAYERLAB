# QWEN4-HETEROGENEOUS-RESIDENCY-001

**Execution:** Sol XHigh, native C/C++ and CUDA, sparse/hybrid inference architecture, numerical research and memory/transfer qualification. **Branch:** research/qwen4-heterogeneous-residency-001. **Own:** architectures/qwen4/, benchmarks/qwen4/, evidence/qwen4/. **Disposition:** Draft/HOLD. Read common authority, claim issue, coordinate Runtime/Fabric/Commissioning. No actual hardware access, automatic dependency installs, large downloads, paid compute or merge.

## Mandate

Make Qwen4-35B-A3B the flagship of K80-LAYERLAB. Investigate CPU-resident per-layer n-gram embedding table with complete decoder layers/experts and local state resident on six GK210 devices across x1. Determine real operator compatibility, per-device capacity, transfer requirements and model fidelity. Do not infer Kepler support from day-zero upstream llama.cpp support.

## A. Source admission and architecture inventory

Authenticate official model card, ggml-org and Unsloth GGUF repositories, PLE table variants and exact Qwen4-capable llama.cpp source (see SOURCES.md; investigate PR #33626 and #31185, verify actual revisions). Inspect graph/tokenizer/template, actual tensor metadata and shard identities. Reported model: 40 layers, hidden width 2048, four residual streams, Gated DeltaNet alternating with Qwen Sparse Attention, routed/shared experts and large PLE. Verify actual implementation including sparse indexer, 16-row lookup, gated residual, recurrent state, context/cache, expert routing and optional MTP/vision. Distinguish model parameter accounting conventions and optional components. Text-only first; MTP/vision off. Do not use advertised 1M context as default.

## B. CPU PLE architecture

Investigate per_layer_token_embd.weight placement; verify --ple and -ot per_layer_token_embd=CPU against exact binary. Unsloth's published separate table variants approximate decimal sizes IQ4_NL 11.52 GB, Q5_1 15.36 GB, Q8_0 21.76 GB, BF16 40.96 GB. Confirm actual source identity and table compatibility before use, no mutating original shards; do not claim all variants available or supported by Kepler runtime. Implement independent metadata/plan/lookup reference fixtures and compare table precision. Investigate row retrieval, host bandwidth and locality, NUMA, actual bytes transmitted, synchronization, recurrent/PLE graph dependencies. Determine whether only selected rows/intermediate activations traverse x1 or broader graph traffic occurs. No repeated full-table streaming disguised as CPU residency. Host BF16 storage does not imply GPU native BF16 arithmetic.

## C. Decoder and state placement

Coordinate Fabric's per-device placement optimiser and Commissioning model registry. Test synthetic and metadata-derived allocations for 1/2/4/6 devices, complete decoder layers and local expert weights, attention/KV and recurrent/indexer state, four-stream residuals, embedding/output, scratch and explicit reserves. Distinguish host PLE, host compute and CPU fallback from fully GPU-resident decoder. Capture actual graph copies and effective placement, not just requested override. Measure exact layer shapes, runtime buffer overhead and individual tensor limits; aggregate capacity insufficient.

## D. Native compatibility and numerical reference

Inspect actual unsupported operators and provide small deterministic source-bound reproducer for Runtime. Implement isolated architecture-specific reference/adapter tests in owned paths; coordinate common CUDA kernel patches with Runtime rather than editing its branch. Investigate Kepler-supported FP32 accumulation, packed weights, non-fused reference implementations and CPU fallback. Validate sparse attention/index selection, recurrent state update/reset, residual mixing, expert gather/shared experts, PLE indexing and numerical output. Preserve exact tokenizer semantics. No Flash Attention/Tensor Core/native BF16 requirement by assumption; actual operator build and dispatch gates separate. Execute CPU reference graph where available; do not download model without permission or fabricate real-model outputs.

## E. Precision, context and quality campaign

Compare Q4/Q5/Q6/Q8 decoder with independent IQ4_NL/Q5_1/Q8_0/BF16 PLE table choices, prioritizing feasible baseline and Q6 or Q8 with BF16 host PLE. Pin quantization, tensor metadata, revision and actual files; no arbitrary claims about fit. Start context 512/1024/2048 then 4096/8192/32768 only as admitted. Measure complete model load, prefill/decode, per-GPU/host memory, actual transfer counts/bytes, PLE lookup, cache/recurrent costs and fallback; separate single-request latency and concurrent throughput. Evaluate matched prompts/logits/greedy outputs, quality and stability; retain negative results. Physical tests NOT RUN until owner approves and previous hardware gates pass.

## F. Deliverables

Source and operator inventory; authenticated registry handoff; executable PLE and graph reference tests; placement and memory specimens; source-bound compatibility reproductions and coordinated patch handoff; verified launch profiles where possible; precision/context comparison matrix and finite physical campaign; actual CPU/build/test receipts, explicit unresolved blockers and Draft/HOLD PR. Distinguish upstream support, CPU execution, native sm_37 compile, actual K80 dispatch and full real model. No Qwen4 K80 throughput or fit claim until measured. Deliver useful implementation rather than architectural speculation.
