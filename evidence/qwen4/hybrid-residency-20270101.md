# Host architecture increment — 1 January 2027

Tested parent branch: research/qwen4-heterogeneous-residency-001,
`924f81404dfcfaa7a3ea28fcbf9e4cdd5e6c5613` (PR #5). Main remains
`c4863a7d2522426a25b292f69e5d162425a278db`; prior #5, #6, #7, #8
drafts are preserved. No shared contract changes, no runtime/fabric edit,
no hardware accessed, no weights downloaded, no dependency installation.

## Actual execution

Python 3.12.16 on isolated Linux scratch, no optional dependencies:

- `python3 -m unittest -v test_hybrid_residency.py`: exit 0, 13 tests,
  2.307s. Eight independent shape/device combinations (1/2/4/6 for each
  architecture), host and per-device arithmetic, conservative allocation
  ceiling, unique global hot ownership and host backing, all-hot/all-cold
  and mixed route, weighted partial numerical tolerance, logical host
  staging, invalid route, duplicate expert, cross-model/tampered plan,
  host/device budget and excessive allocation controls.
- `python3 hybrid_residency.py flash-next --devices 2` consumed by a
  separate JSON parser asserting exact expert count: PASS.
- `python3 hybrid_residency.py qwen4 --devices 6` consumed by a
  separate JSON parser asserting expert and device count: PASS.

Illustrative equal ordered cuts with hypothetical uniform Q4_0 packed
experts, 140 MB dense per layer, 600 MB each endpoint allocation, 2048
context, 10 GiB usable GPU budget/device, 512 MiB reserve, max allocation
2 GiB, 110 GiB host budget, 8 GiB host reserve, 2 GiB host workspace and
fictional PLE 28.8/11.52 decimal GB. Not exact GGUF metadata or fit:

| Family | Full host backing incl PLE/reserves, bytes | Hot experts 1 GPU | 2 GPUs | 4 GPUs | 6 GPUs |
|---|---:|---:|---:|---:|---:|
| Flash-Next | 107485143040 | 709 | 4350 | 11630 | 18910 |
| Qwen4 | 40376811520 | 1777 | 7466 | 10240 | 10240 |

The invented descending counts are not a measured router profile, so
expert counts do not establish hit rate. Per-device stage memory and
allocation checks passed for those illustrative scenarios only. 64 GiB
host Flash-Next was refused, and 6 GiB/6 GiB asymmetric Qwen4 cuts refused
despite aggregate nominal capacity. Initial gate does not launch GPU, infer
capacity from marketing number, emulate modern kernel availability or claim
inference speed.

PASS: extracted public shape facts and source-document revisions;
standalone CPU planner/reference test/CLI. BLOCKED: matched exact model
shard/tensor/format metadata and live topology/runtime build, actual native
kernel dispatch and full numerical/model qualification. NOT RUN: any
physical GK210, model load/generation, actual transfer/power/performance.
