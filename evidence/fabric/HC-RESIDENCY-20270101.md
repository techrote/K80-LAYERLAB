# Selected HC projection single-die residency and traffic experiment

Base Fabric draft #6 `c097c76067b1d73c495f441645ec17b365c9dca2`.
Independent published Architecture #5 receipt head `91e7dce007106e230ae1aeeecaca854b77b3dedd`.
This is an additive CPU-only Fabric tool, not a shared placement-schema or runtime change.

The current native helper owns one serialized resident projection slot.
A whole-model layer/expert placement plan is already covered by the Fabric
and Architecture lanes; this experiment isolates the practical cold
weight-upload versus retained allocation tradeoff for the previously
qualified HC projection. Accept explicit selected tensor GGUF descriptors
only, checking aligned relative offsets, absolute shard extents and
non-overlap, Q8_0 row packing, exact supported 8192 x 260 shape, unique
tensor names, explicit caller-provided metadata identities and ordered graph
call groups. Caller metadata identities are not independently authenticated
by this tool; it never opens a GGUF. A nominal 12 GiB single GK210 is NOT
usable memory. Caller provides a bounded usable budget, per-allocation
limit, device reserve, other resident allocations and workspace. Separately
count existing CPU model, host PLE, other host allocations, a retained host
weight snapshot and staging. A negative headroom or excessive allocation
reports NO_FIT. No driver's nominal total or whole-model fit is inferred.

## Replay

From repository root, Python 3.12+:

```sh
python3 -m unittest discover -s fabric -p test_hc_residency.py -v
python3 fabric/hc_residency.py single-slot fabric/fixtures/hc-projection-plan.json
python3 fabric/hc_residency.py prospective-multi-slot fabric/fixtures/hc-projection-plan.json
python3 fabric/hc_residency.py replay-observed path/to/pinned-pr5-graph-receipt.json
python3 fabric/hc_residency.py replay-observed-model path/to/pinned-pr5-model-receipt.json
```

Both previous evidence JSON paths refer to already-published Architecture
#5 receipts, not a new task/physical run. The new sanitized aggregate receipt
is `evidence/fabric/hc-residency-20270101.json`. Raw previous host names,
paths, command lines, outputs and telemetry are deliberately not recopied.

## Synthetic, not actual model metadata

The fixture uses three *fictionally placed* HC tensors, each 2,263,040 B
(Q8_0 34 bytes per block of 32, 8192 inputs and 260 rows). Only
`blk.0.hc_attn_down_inject.weight` has the published physical witness;
other named layers remain unqualified. Synthetic offsets, budgets and call
order are not evidence of those tensors existing. The full Qwen4 and
PQEP50 per-tensor placements are not derived from aggregate size reports;
do not infer exact PQEP50 metadata from its reported 27.64 GB size or 128
experts. PLE precision and external Q8/BF16 sidecars are unchanged.

At 11 GiB caller-usable (12 GiB nominal), synthetic 9 GiB occupied by
other resident tensors, 512 MiB reserve and 128 MiB workspace:

| Policy | Weight residency | Required device bytes | Decode H2D per declared 3-call token group | D2H |
|---|---:|---:|---:|---:|
| Current single slot (modelled immutable) | 2,263,040 | 10,337,037,840 | 6,815,232 | 3,120 |
| Prospective 3 slots (not implemented) | 6,789,120 | 10,341,563,920 | 26,112 | 3,120 |

There are two declared decode groups of three calls; all three distinct
weights upload during prefill under either scenario. The prospective policy
then avoids 13,578,240 B of decode weight uploads in this fixture, but still
requires 13,578,240 B of warm host weight-source validation read floor
across six calls. This is not PCIe wire traffic, not all operations of a
real token, and not a throughput prediction. No overlap modelling or GPU
allocation semantics are inferred. The existing separate lane can supply
real exact projected operator metadata and observed calls as they become
available; the current helper remains a single-slot runtime.

## Observed versus illustrative

The exact published graph fixture receipt blob
`3e1ef866cfa0fbfb2a0c8d7bb64a840b3d8b5e1d`, SHA256
`92e9cd7bdf2b40222616c83cb3bca270764b7a31b202fe99c67a99c00596b0f4`,
was byte-matched and parsed independently in this CPU-only wake. Six
logged real graph calls, 1560 matching scalar rows; two cold helper times
45.805–227.612 ms; three warm no-upload 1.096–1.213 ms; one warm mutation
upload 7.108 ms. Summed logged payload bytes 6,789,120 weight H2D
(upload flags), 52,224 activation H2D, 6,240 result D2H. These are previous
host clocks and payload lengths, not hardware wire counters, not generation
speed.

The earlier exact actual Q4_K_M model receipt blob
`09268732a52db3a204374b47c2ec4532120b715d`, SHA256
`5faad64710883b322337fe68768396372f04b0309190cbd478401cd236975d06`,
was separately checked: exact layer0 Q8_0 descriptor, 3 real graph calls,
780 parity rows, maximum abs error 7.62939e-05, logged activation payload
26,112 B and result 3,120 B, prior CPU 4.91 versus earlier one-die GPU
2.46 tokens/s. Earlier selected logs have no upload flag, so no counted
weight transfer is claimed from them. Not PQEP50 or a warm full-model
comparison. The prior full-model result was slower, not speedup.

Actual host qualification: Python 3.12.16, isolated Cloud CPU, 12/12
unittest tests passed including exact row size, per-token phase order,
separate host backing, overcapacity/individual allocation, overlaps,
unknown dtype/shape/ABI, invalid shard extents and corrupted receipts.
Host test log SHA256 `84dc22b4eedefa3f487a25e1899054361ce405862924ef1ee6624e11704bec9f`.
No GPU API call, backend launch, model/header payload access, model download,
driver/BIOS change, physical allocation, new native parity or throughput
claim. No copied third-party kernel or model code; all new implementation
original Python within the current Fabric lane.

