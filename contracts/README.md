# Common contract v1

The files here are shared and integration-owned. Propose amendments with an explicit version and compatibility review; workers must not independently change them. JSON Schema draft 2020-12 documents the shape; semantic invariants below are additional. Use integer bytes and explicit units. Synthetic examples are illustrative, not measured or runnable hardware authorization.

- topology.schema.json: stable sanitized device aliases, physical board grouping, actual or synthetic link graph, host memory, peer observation. Unknown is null or unknown; a CUDA ordinal is not identity. Peer support is directional and must be measured separately from availability of direct copies. Link IDs refer to shared upstream links; do not sum endpoint bandwidth as if independent.
- placement.schema.json: topology and model identities, context, actual requested cache type and mode, contiguous half-open layer intervals, per-device explicit memory components and host tensors. Each device budget is the measured free/usable allocation limit or a clearly marked estimate. Required bytes = weights + KV + recurrent + workspace + reserve + other; no double counting. Sum allocations must fit individually; interval coverage exact and non-overlapping. Host memory demand also includes host-resident weights/PLE/cache, staging and runtime reserve. Model hash unavailable means no actual admission; synthetic fixture uses fictional identities. Plans with FIT_ESTIMATE are not hardware admissions. Runtime-observed assignments and allocation results belong in receipts.
- benchmark.schema.json: source/build/model/topology/plan identities, stage, gate disposition, evidence scope, bounded run settings, measurements and artifact hashes. Runtime/model identity nullable for inventory-only or BLOCKED; required for actual model execution. Explicitly distinguish observed vs modelled metrics. Physical PASS requires actual hardware evidence. No opaque aggregate throughput claim.

Use [synthetic examples](examples/) to begin isolated implementation. `python3 contracts/check_examples.py` performs basic cross-reference and arithmetic checks on the examples without dependencies; JSON Schema validation with a compatible validator is separate. No fixture authorizes hardware activity.

## Transfer accounting minimum

Per stage record directed source/destination aliases, shared link path if known, transfer kind (direct/host-staged/unknown), transfer purpose (activation/weight/PLE/KV/recurrent/other), bytes, copy count, elapsed/synchronization time where measured. Count the actual two legs of host staging and report logical payload separately. Never claim exact counts from proxy counters; mark unavailable. For a six-device contiguous assignment, minimize physical-board transitions when capacity permits. Qwen4's four residual streams and PLE lookup may alter the graph traffic.

## Gate semantics

PASS means evidence for the exact declared gate; FAIL means executed with a failing result; BLOCKED means prerequisite unavailable; INCONCLUSIVE means evidence does not decide; NOT RUN means no execution; N/A means deliberately inapplicable with reason. No aggregate production or hardware PASS implied.
