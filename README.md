# K80-LAYERLAB

**Resident-layer inference over narrow PCIe links • Kepler compatibility • heterogeneous sparse MoE research**

Programme foundation, 4 December 2026. **Research / Draft-HOLD.** Owner plans to assemble a 128 GB Xeon devrig on 5 December. This repository contains the software preparation programme, not a demonstrated inference engine.

## Research target

Three Tesla K80 boards potentially expose six independent GK210 (sm_37) GPUs, each with 12 GB nominal memory. The 72 GB aggregate is not a shared allocation. ECC, runtime reservations and per-tensor allocation limits must be measured. The cards may be connected through PCIe x1 risers and shared upstream switches; the negotiated topology is unknown until discovery.

Keep whole contiguous decoder-layer groups, experts, KV caches and recurrent state resident on individual GPUs wherever possible. Compare exact runtime layer splitting against CPU-only and host-assisted baselines. Measure actual transfers; do not assume only one activation vector crosses each boundary or that six devices improve single-request latency sixfold.

**Flagship:** Qwen4-35B-A3B, with its large separately placeable n-gram embedding table. Investigate host RAM residency for that table and GPU residency for decoder/expert weights, including Q4/Q5/Q6/Q8 decoder weight and independent embedding-precision combinations. Dense and conventional MoE controls precede the flagship. See [source ledger](SOURCES.md).

## Start here

1. Read [AGENTS.md](AGENTS.md), [ROADMAP.md](ROADMAP.md) and [STATUS.md](STATUS.md).
2. Select your issue and mission, read the shared [contracts](contracts/README.md), and claim exclusive scope before changing files.
3. Start from the published programme baseline on main, or the corresponding pre-created branch if present. Never initialize an independent repository.
4. Deliver actual source, tests, receipts and a Draft/HOLD PR. No automatic merge or owner-hardware execution.

| Lane | Mission specification | Owned paths |
|---|---|---|
| Runtime | [KEPLER-INFERENCE-RUNTIME-001](missions/KEPLER-INFERENCE-RUNTIME-001.md) | runtime/, compatibility/ |
| Fabric | [PCIE-X1-LAYER-FABRIC-001](missions/PCIE-X1-LAYER-FABRIC-001.md) | fabric/, benchmarks/pcie/ |
| Commissioning | [SPARSE-MOE-DEVRIG-ADMISSION-001](missions/SPARSE-MOE-DEVRIG-ADMISSION-001.md) | commissioning/, models/, tools/ |
| Qwen4 | [QWEN4-HETEROGENEOUS-RESIDENCY-001](missions/QWEN4-HETEROGENEOUS-RESIDENCY-001.md) | architectures/qwen4/, benchmarks/qwen4/ |

[Owner commissioning start](START-HERE.md) • [Qualification evidence policy](evidence/README.md) • [Issue index](ISSUES.md) (published with issue registration).

No paid compute, unapproved large model acquisition, driver or firmware changes, uncontrolled stress, unauthenticated serving, or physical activation is authorized. The owner alone authorizes commissioning stages. Keep machine identifiers, local paths, credentials and private diagnostic logs out of public Git. No project license has been selected; preserve upstream licenses and do not assume redistribution rights.
