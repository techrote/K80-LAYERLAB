# SM37 mixed selected expert group â€” compile-only candidate (2027-01-01 18:21 UTC)

Draft/HOLD. Exact #7 parent `2b73203bfb61040b7ac82e7cab6658843dbb6d29`. Existing #5 [actual selected expert metadata](https://github.com/techrote/K80-LAYERLAB/blob/29461bcb004bfd10a3079d51205533f3ce57dd88/evidence/qwen4/k80-hot-expert-native-20270101-1723.json) on separate draft `29461bcb004bfd10a3079d51205533f3ce57dd88` (blob `90c57b8f090a271964880be516a3780548193e30`) records 120 projection metadata rows, 40 layers, 256 experts and top8. Gate and up [2048, 512, 256], down [512, 2048, 256] in fastest-first order. No model tensor payload accessed this wake.

| GGUF gate/up/down | Layers | Exact per-expert gate / up / down bytes |
| --- | --- | --- |
| Q4_K / Q4_K / Q6_K (12/12/14) | 0-2 | 589824 / 589824 / 860160 |
| Q4_K / Q4_K / Q5_K (12/12/13) | 3, 8-31 | 589824 / 589824 / 720896 |
| IQ4_XS / IQ4_XS / Q5_K (23/23/13) | 4-7 | 557056 / 557056 / 720896 |
| Q5_K / Q5_K / Q6_K (13/13/14) | 32-36 | 720896 / 720896 / 860160 |
| Q6_K / Q6_K / Q8_0 (14/14/8) | 37-39 | 860160 / 860160 / 1114112 |

Source-derived block geometry: Q4_K 144/256; Q5_K 176/256; Q6_K 210/256; IQ4_XS 136/256; Q8_0 34/32. Exact upstream llama.cpp `74e7f44650e264c311e777cd894e24f9847dc050` [GGML quant scalar source](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/ggml/src/ggml-quants.c) blob `40ffe1e6bfda4797708607684c0de332aec3e06e` and [common block declarations/table](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/ggml/src/ggml-common.h) blob `1dbbe326d0fc6a5ce8a86d237cb94901340443af`. IQ4_XS uses its specific nonlinear nibble codebook and split signed sub-block scale; not an alias of Q4_K.

## Scope and integration seam

Two explicitly ordered kernels for one selected group of already resident complete triplet banks on one die: `mixed_expert_gate_up` fuses the two projection dot products and ordinary FP32 SwiGLU to route-major [routes][512] scratch; `mixed_expert_down` consumes that scratch on the same die to produce unweighted [routes][2048]. Both use four row warps per CTA (128 lanes), shared activation reuse, Kepler shuffle reductions, no expanded matrix. Gate grid (128, routes), down (512, routes), routes 1..8 in exact original selected local slot order. Each route's complete gate/up/down bank must share the exact local-slot mapping. No router selection, weights, shared expert, cross-device traffic, cache, driver or launch wrapper introduced.

Exact extents and observed tuple/slot validation in host plan; unrecognised tuple, duplicate/out-of-range slots, and any mismatched extent refuse. Initial status buffers must be nonzero before launch; invalid descriptor leaves outputs untouched. Row status 0 OK, 1 invalid slot, 2 nonfinite/projection failure; downstream refuses every output of a route if any intermediate failed. Host must independently verify device/custody, pointer extents, non-overlap, ordered same-stream completion, all statuses, output values and immutable resident weight bytes before adoption. Never use failed outputs. Every successful result remains unweighted until existing canonical join. CPU fallback stays unchanged.

For top8, activation is 8,192 B + 32 B local-slot indices, intermediate 16,384 B and status 16,384 B on device, ordered output 65,536 B and status 65,536 B. This does not eliminate the required status/reference checks or snapshot/custody validation, and no measured PCIe or speed claim follows. These kernels consume FP32 activations and implement a **dequantized FP32 reference**; actual optimized GGML Q8_K/Q8_0 activation-quantization, accumulation and rounding parity is not established. Do not wire a default path or claim equivalence without independently checking actual model outputs/route ordering and end-to-end matched latency with all validation.

## Qualification

MSVC /O2 /fp:strict native CPU fixture independently encodes known analytic synthetic packed blocks and compares the target arithmetic's warp-order results with separately constructed double dense references. All five actual triplet types at two selected reordered full-size slots, plus 8-way selected group for IQ4_XS/Q5_K: 36,864 final outputs, 122,349 checks PASS, max absolute synthetic reference difference 8.62802e-8, nonfinite half/input and invalid tuple/slot/extent controls. No actual model bytes, GPU launch or GGML backend parity. Source and CPU log hashes in the adjacent JSON receipt.

Pinned existing CUDA 11.4.4 four components SHA verified **before load** (NVRTC 11.4, ptxas/nvdisasm 11.4.152). Offline compute_37 PTX -> ptxas sm_37 cubin -> SASS inspection both entry names; compute_50 refused. Gate/up 32 registers, 8192 B static shared; down 30 registers, 2052 B static shared; both 0 stack/spills. No DP4A/HMMA/IMMA. Old Kepler shuffle deprecation warnings expected, not execution evidence. Zero measured GPU or model work. Private compiled artifacts verified by exact SHA in JSON, no public binary. Keep draft; next #5 independently qualifies the applicable actual grouped operator path, not an automatic promotion.

Reproduce on already available pinned tools: `cl /O2 /EHsc /std:c++17 /fp:strict test_mixed_expert_group.cpp` and `python compile_mixed_expert_group.py --toolkit TOOLKIT --source mixed_expert_group_warp4.cu --out FRESH_DIR`. No driver installation or hardware/power changes.
