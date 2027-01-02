# CPU-backed expert dispatch for Qwen4 and Flash-Next (Draft/HOLD)

This architecture lane continues PR #5, base
`924f81404dfcfaa7a3ea28fcbf9e4cdd5e6c5613`.
It supplements—not replaces—the earlier JS PLE, synthetic layer planner and
reference controls. It is separate from runtime #7 and Fabric #6.

## Observed model shapes

The two shape JSON files are new, independently transcribed subsets of publisher
config metadata, not the original config or model weights. The file revision
is the official config-file commit and is not a model-shard revision.

| | Flash-Next | Qwen4-35B-A3B |
|---|---:|---:|
| HF model type | qwen4_exp | qwen4_moe |
| decoder layers (linear/sparse) | 48 (36/12) | 40 (30/10) |
| width / residual streams | 2560 / 4 | 2048 / 4 |
| experts per layer / activated | 512 / 10 | 256 / 8 |
| gate/up/down intermediate width | 640 | 512 |
| query heads / KV heads | 24 / 2 | 16 / 2 |
| linear key/value heads | 16 / 48 | 16 / 32 |
| PLE lookup | 16 rows, 160 wide | 16 rows, 128 wide |

Sources: [Flash-Next publisher config, 34567a4712bc9766c4449e2e98e4468bfa24d915](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/34567a4712bc9766c4449e2e98e4468bfa24d915/config.json);
[Qwen4 publisher config, a35667515bad69354d760993f9bb9630622bfc6d](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/a35667515bad69354d760993f9bb9630622bfc6d/config.json).
The PLE row width is derived from configured PLE width divided by sixteen;
actual tensor stride/hash constants/size must be supplied from the chosen
GGUF or pack. Flash-Next's Qwen Community license and Qwen4's Apache 2.0
license were observed on official model pages; no model payload is redistributed.

## Strata reference, not Kepler support

Inspected upstream MIT Strata commit
[0ad1f3d24c201765f14a0946cff9b4547b2c0daf](https://github.com/Niko1221/Strata/tree/0ad1f3d24c201765f14a0946cff9b4547b2c0daf).
Exact source-document Git blobs: HOW_IT_WORKS.md
`15cdb2b58da535f5ac8b727ddc93b654c49d771b`, MULTI_GPU.md
`c04d170ecb7e8f3162db33a5f1472ab668b94c55`, SECOND_GPU.md
`925555ce616895ccbd7047d78c78a1c823f9d046`, OLDER_GPUS.md
`1ca5bf717fd6faa7a8dc47c3a2093312f23f8c4e`, LICENSE
`6687a423dde6b7aff1b748c07f5ee93ff788089c`. No code copied.

The inspected design uses GPU dense/mixer/shared expert/state computation,
hot GPU experts and CPU computation on the host-backed cold expert arena;
a multi-device pipeline can trim stage-specific weights and stage a
handoff through host memory. Other documented paths include prefill weight
streaming and tensor parallelism; this increment explicitly does not
implement either. The oldest experimental NVIDIA path in the source's
support table is Maxwell sm_52; more mature older-GPU paths are Pascal/Volta
on CUDA 12.9. None claim sm_37; a K80 implementation needs separate
CUDA 11.x compatibility and kernels. No setup flag or compatibility bypass
is provided by this architecture module.

## Executable stage support

Run from repo root:

```sh
python3 architectures/qwen4/hybrid_residency.py flash-next --devices 2 --context 2048
python3 architectures/qwen4/hybrid_residency.py qwen4 --devices 6 --context 2048
cd architectures/qwen4
python3 -m unittest -v test_hybrid_residency.py
```

The CLI uses clearly synthetic Q4_0/dense/PLE byte assumptions. The library
accepts a supplied layered tensor inventory and explicit contiguous cuts in
device order from Fabric. It checks individual capacities and conservative
allocation-unit limits (never aggregate VRAM alone), accounts for a single
host copy of all experts plus host PLE, state and reserves, and admits each
GPU hot expert at most once to its own stage. State bytes are unpadded
estimates: ordinary K/V plus raw/pooled indexer keys in sparse layers, F32
matrix and convolution history in linear layers. Additional state, scratch,
whole embedding/output allocations and device reserve are explicit. The
caller supplies actual memory components; for real preflight include all
host backing/overheads in workspace/reserve and measured accelerator
allocator overhead in device terms. It does not infer reliable tensor sizes
from model card parameter counts or treat a K80 as a shared 24GB allocation.
Its own JSON result is not yet a shared placement.schema.json plan.

Hot cache uses fixed descending profile-count/byte priority, deterministic
tie-breaking. This is a conservative initial selection, not Strata adaptive
eviction. One full host copy is kept even for hot experts. Missing cache
entries are CPU work; dispatch preserves original selected IDs/order and
requires exactly top-k distinct entries. No decode-time weight transfer.
A CPU-miss token sends one hidden activation and returns one weighted
partial output per stage. The GPU and CPU partials use the same original
router weights—not independently normalized halves. Shared expert output
must be added once by the caller's layer owner. Numerical tiny-vector
test verifies partial versus one sum with a tolerance; full model logits
and GPU numerical reduction parity remain untested.

Layer handoff counts four residual streams and both host-staged legs.
Logical payload estimates have no observed copy or wire counts and cannot
predict throughput. A two-GPU Flash-Next token boundary is modelled as
40,960 bytes of logical FP32 residual and 81,920 bytes across the two
staged legs; Qwen4 is 32,768/65,536. Real compressed payload, copies, PLE,
KV, recurrent traffic and shared PCIe upstream contention are separate
observations. The host miss path estimates 10,240 bytes each way/token
(Flash-Next) or 8,192 each way (Qwen4) in FP32, not per selected expert.
No assertion of actual graph equivalence or copy count.

## Next integration step

Runtime owns CUDA11.x SM3.7 build and operator execution. Connect the
architecture's local/host expert buckets to validated weight-format specific
GEMV + gate/up/activation/down/weighted partial kernels, compare identical
tiny vectors against the full CPU reference, and pair real selected GGUF
metadata with Fabric #6 exact budget and measured topology. Current PLE
reference in #5 remains authoritative for selected-row hashing and
quantization. Initial text-only run excludes vision and MTP; do not launch
models without owner physical gates, model shard/checkpoint identity,
native compiler/SASS and actual runtime operator/placement receipts.
