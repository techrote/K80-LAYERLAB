# Resident expert group screen — 17:41

Exact input: PR5 source `29461bcb`, saved route receipt Git blob `90c57b8f090a271964880be516a3780548193e30`. PR6 base `cc644541cad9af1f1d9e6d479f5b29b6c968c589`. No GPU/model/weight-file access and no prefill. Offline placement-only work.

Each real singleton decode step selected eight distinct layer-local IDs across 40 active layers. Gate/up/down selection matched in original receipt; complete triplets total 19.309 GiB (mixed Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0), and measured selected-die allocation leaves 9.920 GiB after 2 GiB reservation. There are 1,240 token-layer groups per prompt, 9,920 total expert choices. The mapping is built solely from coding training routes or metadata, never from the visual holdout.

| Policy | Resident GiB | Heldout groups with ≥4 resident | Heldout all 8 resident |
|---|---:|---:|---:|
| top 8/layer | .603 | 0 | 0 |
| top 32/layer | 2.414 | 150 | 0 |
| all coding-observed | 5.338 | 643 | 13 |
| full layer only, same budget as observed | 4.922 | 341 | 341 |
| full layer only, full die budget | 9.906 | 682 | 682 |
| observed + 14 fully completed layers | 9.635 | 770 | 438 |

Full-layer policy covers 22/40 layers for *any* route by allocating all 256 expert triplets at cheapest metadata byte cost, rather than predicting frequency. Hybrid covers all training routes plus guarantees 14 layers; leave remaining 305,823,744 bytes unallocated. These are raw tensor-byte estimates, not device allocation receipts. No claim of fit once alignment, actual workspace, CUDA context and unsupported quant kernels are considered. Full-layer policy is independent of both domains; hybrid may be overfit despite heldout improvement. Only two short prompts. Select threshold experimentally; >=4 is illustrative, not a measured profitable cutoff.

Actual selected Q8 down expert CPU enclosing median .103 ms; checked GPU warm range .420–.523 ms, snapshot .179–.205 ms alone greater than the CPU observed max .151 ms. Warm payload is 544 + 8192 bytes, no repeated weight upload. Grouping alone does not make current path profitable. First implement independent validation of complete gate/up/down projection choices, keep cold choices on CPU, and use a bounded immutable weight snapshot/ownership lifecycle (verify full input identity once on admission, invalidate on actual source/model changes, reject stale/unproven residency), without relaxing independent CPU-oracle checks or accepted output thresholds. Measure packed dispatch of multiple truly co-selected experts within a single token/layer; do not batch serial same-stream tokens or re-enable prefill. Compare actual direct CPU grouped path and checked GPU warm enclosing cost, PCIe bytes, full-token decode with separate holdout prompts. Do not promote a default until actual quality/performance qualify.

Reproduce: `node evidence/fabric/hot-expert-group-screen.cjs <saved-receipt.json> output.json` and the adjacent test script with the same saved receipt. V8 evaluated the exact analyzer and all 46 assertions in the adjacent test, with in-memory filesystem/assertion adapters against actual saved data, including holdout-invariance of all maps, malformed shape/route/budget and timing/coverage checks. Native Node CLI not executed; no hardware run.
