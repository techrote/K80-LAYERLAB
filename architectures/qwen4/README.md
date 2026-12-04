# Qwen4 heterogeneous residency — Draft/HOLD

Independent dependency-free JavaScript host references (not a native runtime).
Run from repository root: `node architectures/qwen4/reference.test.mjs` and
`node benchmarks/qwen4/generate.mjs`. No hardware or weights required.
Tests exercised in V8 host isolate; Node replay remains separately qualified.

## Architecture admission

Upstream qwen4exp graph and converter inspected at 74e7f44650e264c311e777cd894e24f9847dc050. External PLE loader merged at 5f490d7bfe78844e6390c869454c149fd7e003a8. SOURCE.json identity inventory (file named SOURCES.json) preserves exact blobs. Official card reports 40 layers (30 delta, 10 sparse), 2048 hidden, four residual streams, 256 routed experts/8 selected plus shared expert. PLE is a single decoder layer, not per-layer repeated table. PLE hash uses uint64 wraparound and XOR, EOS/missing predecessor cuts, per-head ranges, host row IDs and ggml_get_rows; scale and flatten, projections, grouped RMS, signed-root sigmoid, dilated depthwise causal conv and residual add. Converter preserves int64 hash constants, qwen4 tokenizer semantics, compatibility tokenizer directory, and MTP export. Do not approximate real tokenizer IDs.

QSA uses pooled raw indexer keys (raw|pooled cache), RMS/rotation, rectified head scores, top blocks plus incomplete tail; paths include sparse row attention or mask. Delta layers use recurrent state and conv, HC modules before attention/FFN plus final mixer; experts remain complete with routed/shared weights. Runtime #1 must qualify GET_ROWS for each PLE dtype, LIGHTNING_INDEXER, TOP_K, TOP_K_MASK, selected-row attention, SET_ROWS, grouped RMS, GATED_DELTA_NET, IM2COL, MUL_MAT and MUL_MAT_ID plus copies, cache and tokenizer. No unsupported-op dispatch actually reproduced; CPU microcontrols are independent algebra, not complete model fidelity. The sparse test omits model RoPE and normalization weights; delta, expert and HC fixtures are explicitly reduced controls. Exact metadata must determine the real layer sizes, row count, width and head offsets.

Public cards/listings authenticate model identity at page level only; Unsloth commit pinned, official/ggml short rev only. GGUF payload SHA256, actual tensor metadata, chat-template hash and build identity missing. No model weights downloaded. PLE variant nominal file sizes 11.52, 15.36, 21.76, 40.96 decimal GB respectively. Do not subtract published approximate file sizes to infer exact decoder tensor bytes.

## Reference controls

Validate hash/shape and matching tokenizer/template/shard manifests before external attachment. Read only selected row bytes via callback; per-call dedup is a reference optimization, not claimed upstream behavior. Quantized block decode BF16, Q8_0, Q5_1 and IQ4_NL using small constructed rows; precision/quality comparison requires a common real table. QSA selection, recurrent delta, dilated conv chunk continuity, gated residual injection and routed/shared expert gather are deterministic small controls. No copied upstream executable or weights.

Synthetic planner enumerates contiguous complete layer intervals, checks each device budget and largest tensor, host table and reserves. First feasible partition in supplied order (not Fabric optimizer); schema v1 shape. Explicit illustrative weights and cache assumptions in makeFixture, no use for observed placement; cache indexer raw+pooled and delta/conv state approximate. Workspace and reserve explicit, but actual allocations/metadata are required. Transfer estimate distinguishes logical payload, two staging legs, PLE storage read/gather/index bytes and unknown wire/copies. For real execution use #2 exact planner and measured placement/copy receipts.

## Gates and campaign

No actual build/runtime flags verified; --ple is source-level alias of --shard and -ot is source-level tensor buffer override. Launch preview is fail-closed on supplied approval, observed placement, model/plan/build identities and flag tokens; it is not a trusted validator of receipts or complete runnable command. #1/#2 must verify GPU split, device selection, exact help, cache, disable MTP/vision, actual CPU table backend, no unexpected fallback. No runner executes this preview.

First CPU reference on exact source with approved local model/tokenizer. Then M3 one device/dense, M4 x1 native vs riser, M5 4/6 conventional controls, M6 text-only Qwen4 with 512/1024/2048 context and at most 32 generated tokens per initial trial; owner approves each stage. Compare identical model bytes, seed, prompt/token IDs, batch, context and output cap, cache type and build. Start Q4 + IQ4_NL host PLE, compare BF16 host PLE, then Q5/Q6/Q8 only if per-device admitted. 4096/8192/32768 separate owner-approved stages. Measure cold load, warm prefill/decode, per-device peak and host RSS, copies by graph edge and purpose, fallback, logits/greedy agreement, timing p50/p95/p99 only with adequate samples, quality on fixed public prompts, power/thermal/errors via #3. Stop at safety abort or missing evidence. No physical commands here.

PASS: synthetic host reference controls only. BLOCKED: actual source/model metadata authentication (partial), native build and graph dispatch, verified launch, real CPU model output, actual Fabric placement and copy accounting. NOT RUN: hardware, precision quality, throughput and physical campaign. Draft/HOLD, no merge.
