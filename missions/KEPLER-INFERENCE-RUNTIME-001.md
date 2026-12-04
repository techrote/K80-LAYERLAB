# KEPLER-INFERENCE-RUNTIME-001

**Execution:** Sol XHigh, sustained native C/C++, CUDA, inference engineering and numerical qualification. **Branch:** research/kepler-inference-runtime-001. **Own:** runtime/, compatibility/, evidence/runtime/. **Disposition:** Draft/HOLD. Start from shared main, read AGENTS.md and contracts, claim the issue, coordinate with all siblings. No hardware activation, unauthorized installs, paid compute, unapproved model downloads or merge.

## Mandate

Deliver ordinary, defensible quantized reference inference on a native GK210-compatible runtime, one to six GPUs. Keep experimental B1/B2/B3 k80nsai arithmetic separate. Qwen4 is the flagship, not a reason to delay dense and conventional MoE controls. The immediate goal before owner assembly is executable software or a precise build blocker.

## A. Source and build recovery

Inspect the exact k80nsai #25/#26/#27 references in SOURCES.md and live BINARY-INFERENCE-REALISATION-001 work. Reuse proven compatibility patches, not speculative branch state. Authenticate a Qwen4-capable llama.cpp revision and the older pinned donor; compare porting modern runtime back to Kepler versus narrowly backporting model support. Preserve original upstream source, patch ledger, exact source identities and licenses. Publish an isolated Linux-first build profile (Windows optional) compatible with actual Xeon instruction sets, R470 and CUDA 11.x; candidate 11.8 requires actual compiler/driver/minor-version check. No modern driver assumption. Pin compiler, CMake, Ninja, CUDA runtime/cuBLAS and host compiler. No owner installs or remote changes.

## B. Actual sm_37 build and binary verification

Attempt real compile in authorized environment. Inspect actual compiler failures and fix only narrow justified causes: unsupported warp primitives, half operations, DP4A, Tensor Core/BF16/FP8 assumptions, CUB, CUDA graphs, flash attention and modern memory APIs. Prefer supported arithmetic or explicit correct fallback. Do not delete required operators or claim PTX-only build sufficient. Inspect native sm_37 cubin/SASS using matching tools; record binary and library hashes, backend identity, exact flags and environment. If toolkit absent, record BLOCKED, execute CPU build and deliver reproduction instructions. No fabricated diagnostics.

## C. Quantization and operator coverage

Prioritize dense FP32 and FP16-storage reference arithmetic, Q4_0/Q4_1, Q5_0/Q5_1, Q8_0 and practical K-quants. Test actual tensor layouts, alignment, dequantization, dot products, accumulation, memory bounds and dispatch against independent CPU references. MoE packed expert kernels and MXFP4 only where supported. Distinguish packed resident inference from expanding weights into larger buffers. Produce per-op, per-dtype, per-architecture status. Verify attention, normalization, RoPE, grouped queries, expert gather/routing/matmul and shared experts; coordinate Qwen4's sparse attention, Gated DeltaNet, multi-stream residuals and PLE with its owner. No silent unsupported fallback or precision changes.

## D. Actual model execution

Run small authorized dense CPU model as early as possible, then native sm_37 when owner approves. Capture exact model revision, shard hash, template/tokenizer, prompts, context, seeds, greedy outputs/logits, effective backend and fallback. Run bounded actual operators and reference tests; separate native compile from actual K80 dispatch and full inference. Investigate Qwen3 dense and Qwen3-30B-A3B, GPT-OSS, Qwen3-Next and Qwen4 graph coverage. Loader recognition is not text generation. Preserve tokenizer/control token semantics. Text baseline only; vision and MTP off.

## E. Layer-split runtime contract

First use verified existing contiguous layer-splitting flags. Report selected GPU order, stable local identities, actual assignment of weights, experts, cache/recurrent state, host tensors and scratch, and per-device allocation. Device ordinal is not physical identity. Explicitly verify copy backend and CPU fallback. Support bounded host-staged copies if P2P unavailable; don't depend on NCCL/modern collectives. Provide verified launch interface to Fabric and Commissioning; report unsupported flags and failure cases. Coordinate common backend patches requested by Qwen4; no editing sibling paths. Weight loading/prefill/decode instrumentation must distinguish repeated weight traffic from activations, actual counters from estimates.

## F. Qualification and handoff

- Source/build pins and pristine upstream verification; actual CPU build and reference tests.
- Native CUDA build and native binary inspection separately; exact reproduction of failures if blocked.
- Quantization and operator tests, dense and MoE fixtures, model reference output/logit comparisons, lifecycle/fallback and memory refusal.
- Actual flags and runtime interface ledger, multi-device placement/copy witness where available.
- Source patch series, build scripts, toolchain manifest, operator/architecture matrix, verified launch recipes, evidence hashes, Draft/HOLD PR and owner commissioning guide.

Every gate separately PASS/FAIL/BLOCKED/INCONCLUSIVE/NOT RUN. No physical GK210 claims from CPU or newer-GPU tests. Deliver implementation and actual results, not another general compatibility report.
