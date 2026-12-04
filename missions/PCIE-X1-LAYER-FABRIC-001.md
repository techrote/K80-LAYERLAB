# PCIE-X1-LAYER-FABRIC-001

**Execution:** Sol XHigh, C++/CUDA, topology-aware placement, scheduling, performance modelling and numerical qualification. **Branch:** research/pcie-x1-layer-fabric-001. **Own:** fabric/, benchmarks/pcie/, evidence/fabric/. **Disposition:** Draft/HOLD. Read common charter/contracts and claim issue. No physical operations, ACS/IOMMU bypass, hardware/driver changes, paid compute or merge.

## Mandate

Establish whether full resident layer partitions make low-bandwidth PCIe x1 a practical interconnect for three K80s (six independent devices). Develop an actual planner, bounded benchmark and transfer accounting laboratory before physical commissioning. Compare existing runtime layer splitting first; no assumption that six GPUs yield sixfold speed.

## A. Topology discovery contract

Consume Commissioning inventory using contracts/topology.schema.json. Implement synthetic one/two/three-card and 1/2/4/6-GPU fixtures, native/x1/shared-switch uplinks, mixed link generations, CPU/chipset roots and NUMA. Map devices by stable locally observed PCI/UUID and board aliases; do not infer card pairing from CUDA enumeration. Distinguish nominal links, negotiated links, P2P directional capability and verified direct copy. Represent upstream sharing; actual topology unknown. Provide parser and refusal cases for missing or inconsistent identity.

## B. Residency and placement

Implement a bounded optimiser (e.g. dynamic programming) for contiguous half-open layer groups. Use authenticated GGUF tensor byte sizes, per-layer weights/expert tensors, embedding/output head, KV/recurrent state, workspace, backend allocations and explicit reserves. Account for host PLE and staging separately. No aggregate-fit shortcut. Each tensor must fit one assigned device unless separately supported tensor splitting is explicitly researched. Prefer consecutive GPUs on the same physical board when capacity/compute permit; for six groups, five logical boundaries can mean three intra-board and two inter-board transitions, not guaranteed direct links. Compare equal-layer, byte-balanced, compute-aware and link-aware alternatives; explicit no-fit/refusal. Emit placement v1 plus runtime-consumable launch plan only for verified flags. Validate interval coverage, no duplicates, per-device budgets, host budgets, variable-size layers and adversarial fragmentation. Keep output and embeddings placement observable.

## C. Transfer laboratory

Prepare finite native CUDA benchmark executable: pageable and pinned H2D/D2H, intra-board and inter-board D2D, direct peer capability/verified copy when approved, explicit host-staged fallback, concurrent shared-uplink traffic. Cover 1–64 KiB token-like payloads, 128 KiB–8 MiB prefill payloads, bounded sequential load transfers. Explicit device selection, sizes, repetitions, time limits, allocation checks, error handling and cleanup; never default to stress/all devices. No automatic peer enablement or physical run. Measure latency percentiles and sustained bandwidth separately; use two legs for staging. Preserve data integrity and actual transfer accounting.

## D. Analytical and executable schedule reference

PCIe x1 link-level ideal ceilings ~250/500/985 MB/s for Gen1/2/3 (decimal), not measured payload throughput. Model negotiated links, shared uplinks, latency, transfer size/dtype, copy count, staging, synchronization and overlap. A single width-2048 f16 vector is 4096 B only as illustrative lower-level payload; actual Qwen4 multi-stream graph can differ. Implement discrete-event simulation of single-token sequential layer execution, bounded concurrent independent requests and prefill microbatching, with exact request/cache identities. Compare CPU-only, one split model and independent workers; separate latency and aggregate throughput. No unbounded queues.

## E. Runtime evidence

Coordinate with Runtime's exact build and flags. Instrument/count actual directed transfers by load/prefill/decode, purpose, device boundary, bytes, host staging, sync/wait, fallback. Separate PLE and expert/KV/recurrent copies. Prove or falsify no repeated full weight streaming in steady-state resident mode. Do not invent exact counts when instrumentation exposes proxies. Qwen4 mission supplies graph/PLE/cache specifics; do not implement its shared operators. Measured performance must replace modelled assumptions only when genuine matching topology exists.

## F. Deliverables

Executable topology parser/validator, synthetic fixtures, placement optimiser with tests and independent reference, transfer benchmark and native compile evidence if available, analytical/discrete-event model, launch plan generator, stage-separated benchmark receipts, finite owner-run native-slot vs x1 vs shared-uplink comparison matrix, documented fallback and exact remaining blockers. Independent host tests and sanitizer/negative cases where practical; all physical measurements NOT RUN before approval. Draft/HOLD PR with hashes and handoff to Commissioning/Runtime/Qwen4.
