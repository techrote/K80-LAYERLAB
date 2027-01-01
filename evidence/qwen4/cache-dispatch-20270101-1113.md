# Qwen4 expert-cache custody / bounded dispatch oracle — 2027-01-01

Parent #5 exact head `e5563a77aaaa17798accb81e3998bc1a00dab0dd`.
Independent CPU fixture only; not upstream adaptive-policy parity or Kepler execution.

## Exact b13877 source inspection

[b13877](https://github.com/ggml-org/llama.cpp/tree/2dfe4b4aae1dbb0a23d72d780fe470e8ea7968ee)
resolves to commit `2dfe4b4aae1dbb0a23d72d780fe470e8ea7968ee`.
Separate source identity from prior FFN oracle's `74e7f446...`.
Exact inspected blobs:

- docs/moe-cache.md `9aafc278fe8e1a723ece5b36bb6ab62d77f8a444`
- src/llama-moe-cache.cpp `67099e2013c490aff14d2e6b5e41292e20835c47`
- src/llama-moe-cache.h `ad2ac38dbe71e2c996b5533abcdd1aa046cedda2`
- src/llama-context.cpp `e97f7509d7731fa14c14b05b871b239098d7985a`
- src/models/qwen4exp.cpp `84717464354d07f60cc9ad7c28c3412a7d079a5e`
- scripts/moe-cache-tune.py `f67c5eaf1577243b8ec5b328ae8663bb1f81667e`
- tests/test-moe-cache-ops.cpp `e7c7f40bcb57e7d73c29914abea4331e0c2fb83a`
- ggml/src/ggml-cuda/internal-ops.cu `71ca33744cb4775fbd4153e3062c31266a9c3527`

The documentation is backed by implementation, not merely promised flags.
In llama-moe-cache.cpp lines 410–462 and 1333–1454, constructor collects complete
CPU routed weights, groups by device/layout/scales, uses physical-layer keys,
and excludes shared expert and PLE. Tensor-parallel cache is refused.
CRF recency/frequency decay, selected-key protection, unique union, eviction,
zero-slot assignment and fractional CPU share carry after cache fills are
implemented (51–84,196–361,2860–2888). Host lookup and in-graph paths have
small-batch/slot restrictions; unsuitable nonhost-readable buffers refuse
configuration (2512–2528,3428–3442). In-graph custom assign/book/fill and
host call/add require appropriate backend support and pinned host storage
(1526–1530,1748–1751,2047–2064,2336–2359); CUDA internal-ops.cu 1329–1333
registers all five. No SM3.7 build or execution established.
CPU-share excludes nonhost memory, rotated expert weights, pre-FFN
weight scaling and active LoRAs (1444–1454,3453–3463). The graph combines
backend outputs (3576–3620); Qwen4 separately sigmoid-gates its shared
expert (qwen4exp.cpp 1599–1650). In-graph host assistance allocates selected IDs
and expert-rank results (2029–2032), not just one combined partial tensor.
Thus earlier aggregate partial estimates cannot represent actual bus traffic.

Prefer qualifying existing upstream cache machinery with the runtime lane;
don't duplicate it. The tuner is a multi-server measurement campaign, not
appropriate before physical admission. No unsupported Kepler claim.

## New independent fixture and actual execution

`cache_dispatch_oracle.py` models one bounded stage and two layers, 256 experts
each, top8 per token, 16 slots, 48-byte serialized little-endian FP32 fixture
expert weights, 2-wide hidden and intermediate vectors. It compares actual
serialized gate/up/SwiGLU/down with an independent explicit dense scalar
reference, using Python binary64 arithmetic (not native FP32 accumulation).
Original selected ID/weight order is preserved; no independent partial
normalization. Shared weight and gate digests bind per layer and shared output
is added once. PLE digest binds model identity but its data is not processed
or transferred here. No upstream source copied.

An explicit logical upload cap can send a cold miss to the CPU even when
slots are empty. Simple LRU with protected selected hits is intentionally
not upstream CRF or zero-slot policy. A distinct miss reads exact payload
once across the batch; corruption/identity/capacity failures validate before
committed mutation. CPU fixture snapshots roll back on a failed batch; real
asynchronous GPU copies require completion/generation/invalidation, not
assumed rollback when physical slots were overwritten. Each slot keyed by
layer and expert within a cache bound to checkpoint, layout, PLE and exact
payload digest catalog.

Actual cloud CPU, Python 3.12.16:
    cd architectures/qwen4
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_cache_dispatch_oracle.py
    PYTHONDONTWRITEBYTECODE=1 python3 -O -m unittest -v test_cache_dispatch_oracle.py

Both exit 0, eight checks each (0.073s/0.055s; NOT inference timing).
64 deterministic alternating-layer churn batches /128 tokens /12 distinct
routes per batch matched the independent scalar reference to 12 decimal
places. Unique hits/CPU misses/fills:31/428/309; 14,832 uploaded logical
fixture bytes. Controls cover zero/fractional upload cap, cross-token
deduplication, layer-aware identity, selected-hit eviction protection,
malformed route/corruption/nonfinite payload, and shared+gate/PLE/model/
layout refusal before reads. Python optimized execution confirms explicit
validation independent of language assertions.

Reported bytes are logical fixture payload only; excludes IDs, scales,
alignment, control tickets, cache management, recurrent/attention/PLE traffic,
actual buffer staging or wire measurements. `wire_bytes` always null.
No model, GPU, XeonRig, disk-backed fetch, KV, actual logits, upstream built
ops or PCIe access.

Next runtime seam: qualify actual pinned cache/selected expert operators
on compatible target first, native upstream tests and source-bound Qwen4
tiny vectors, verify valid host lookup if in-graph support is absent.
Compare slot IDs, original weights, per-rank output and actual host/device
copy bytes including control and synchronization. Physical admission remains
owner-gated. PASS independent CPU fixture; NOT RUN native/model/device/
PCIe/throughput. Draft/HOLD.
