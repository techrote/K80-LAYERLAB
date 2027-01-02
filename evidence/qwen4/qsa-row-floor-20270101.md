# Qwen4 QSA cache row allocation correction — 2027-01-01 07:13 lane

Draft/HOLD, PR #5 exact base `7746cf5c1f61b444dbec3f35e4551cdf2f737cad`.
No GPU, Xeon or model payload activity. This supersedes only the **illustrative
state floor and hot expert counts** in earlier evidence, not the historical
qualification transcript, tensor inventory, or actual tensor bytes.

At upstream llama.cpp revision `74e7f44650e264c311e777cd894e24f9847dc050`:
- `src/models/qwen4exp.cpp` blob `e88a12ee933bbf379c0812b8584ff7463475718b`, lines 64–83, configuration uses compress ratio four, indexer budget divisible by block, `indexer_kpool_row=2` (raw | pooled), sequence-order grouping and tail selection.
- `src/llama-memory-hybrid-idx.cpp` blob `3866d5980f37caf7cd07eeba6ff755e9a2b23580`, lines 51–71: indexer cache has one head; each cache cell allocates the doubled K width. Same supplied cache type and cell capacity as constructor, no indexer V. Existing `state_floor` mistakenly used only ceil(context/4) pooled slots; only one representative per four cells is used but all cells allocate the slot. The graph source lines 631–639, 871–905 confirm pooling/scatter to the last member; orphaned pooled slots are not cleared and must not be read except by current grouping.
- Lines 365–367, 937–995: selected pool list pads to 64 with at least one dummy; causal masking follows sequence rank, and the incomplete tail is addressed by explicit cells. These are additional scratch/metadata, not the ordinary cache allocation floor.

For Qwen4's ten sparse layers, single sequence, illustrative scalar F16 K/V plus F32 indexer (caller-specified, **not** actual runtime dtype), each stored cell uses 2,048 bytes ordinary K/V and 1,024 bytes indexer, rather than the previously averaged 640. Across 200,000 cells: 6,144,000,000 bytes vs 5,376,000,000 previously. At 262,144: 8,053,063,680 bytes vs 7,046,430,720 previously. With F16 indexer the 200k floor is 5,120,000,000 bytes. Aligned allocation sizes, physical dtype/buffer placement, recurrence, PLE caches and scratch remain additional qualification requirements.

Replay the exact header-derived model inventory from blob `1544aac18659e0ecb522430e228e8486069db11e` (no payload). Reproduced old 2,048-context hot counts in all 8 cases before applying the corrected floor. Same hypothetical 10 GiB/device, 2 GiB maximum grouped allocation, 512 MiB reserve, 128 MiB workspace, 110 GiB host budget, equal priorities, contiguous equal-count cuts, MTP excluded from illustrative budget, no actual K80.

| Devices | Q6 old → new, 2,048 | Q8 old → new, 2,048 |
|---:|---:|---:|
| 1 | 2652 → 2649 | 1810 → 1808 |
| 2 | 6553 → 6549 | 4821 → 4819 |
| 4 | 10240 → 10240 | 10195 → 10194 |
| 6 | 10240 → 10240 | 10240 → 10240 |

At 200k, 1/2 devices decline under the grouped allocation guard; 4-device Q6 still estimates 10,240 hot experts, Q8 falls 9,207 → 9,022. At 262,144, 4-device Q6 and Q8 change from FIT_ESTIMATE to NO_FIT because the grouped maximum allocation is exceeded on a three-sparse-layer stage; that is a **planner guard**, not a prediction that a physical backend with split/quantized cache cannot fit. Six devices remain FIT_ESTIMATE with all experts under these assumptions.

Reproduce with `python architectures/qwen4/replay_qsa_row_floor.py` and the existing committed header inventory. `python -m unittest -v test_hybrid_residency.py test_gguf_inventory.py` in architectures/qwen4: 24 tests passed, including 64 cross-family context/index dtype cases; Python source compilation passed. No actual backend, shared prefix regrouping or CUDA graph performed. Upstream runtime and #7 must demonstrate actual type K/V/indexer, allocated bytes, split buffers and causal/sequence-edit behavior before replacing conservative bounds, and compare output/copy evidence across host and GK210. No performance or fit admission.
