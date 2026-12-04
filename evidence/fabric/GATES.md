# Fabric admission gate ledger — 4 December 2026

**Disposition: Draft/HOLD.** Exact implementation checkpoint e9494eed537823f9c3fb7dbf0d6dbb37923464e5; shared baseline c4863a7d2522426a25b292f69e5d162425a278db. Source-bound receipts in this directory. Evidence/receipt-only and replay-helper commits do not extend hardware qualification.

| Gate | Disposition | Scope and remaining evidence |
|---|---|---|
| Topology v1 parsing and refusal | PASS | 16 generated configurations; synthetic only. Stable aliases supplied; real PCI/UUID/root discovery is #3. |
| Per-device contiguous placement | PASS | 64 schema/semantic outcomes (16 estimates/48 no-fit), 4 independent exhaustive objective checks. Authenticated real tensor manifests and per-device maximum allocation limits absent. |
| Modelled transfer, scheduling, load/prefill/decode and worker comparison | PASS | Synthetic/modelled matrix; conservative common host-copy serialization can make x1 vs shared equal. No measured transport or real Qwen4 graph projection. |
| Actual runtime interoperability | PASS | Exact #1 Python validator on exact synthetic plan; five assertions, launch intentionally BLOCKED. |
| Exact-host trace aggregation/refusal | PASS | Synthetic tests only. Strict trace interface requires all-copy-path instrumentation, drop counts and request/cache/token identities. |
| Actual backend copy accounting | BLOCKED | Need exact #1 build and instrumentation, observed #3 topology and actual #4 graph/tensor/cache metadata. No conclusion on actual repeated full-weight streaming. |
| Native benchmark source and pre-backend refusal | PASS | g++ C++14 with abort-on-call declarations; 13 refusals; no CUDA API called. |
| Genuine CUDA compilation and SASS/native compatibility | BLOCKED | nvcc and verified CUDA 11.x toolchain unavailable; real compile and native execution must be qualified separately. |
| Actual dense/conventional MoE/Qwen4 placement and model launch | BLOCKED | No verified model shard hashes, tensor manifest or runtime/observed topology/budgets. |
| Observed native vs x1 vs shared uplink transfer and peer capability | NOT RUN | Physical access and owner approval absent; owner-run bounded matrix prepared. |
| Direct peer wire-route proof | NOT RUN | API copy success not direct-wire proof; need matching transport observation. |
| Independent full Node ESM/CLI replay | NOT RUN | Direct local Git checkout failed DNS; V8 function-body replay executed exact persisted source. |
| Independent general-purpose JSON Schema validation | NOT RUN | Subset checker exercised exact shared schema keywords; use independent validator separately. |
| Owner operational review and integration promotion | BLOCKED | Draft/HOLD; no merge, no self-close, no physical operation or model acquisition. |

Reproduction: `node fabric/cli.mjs test`; `python3 fabric/check_runtime_handoff.py <pinned runtime/placement.py>`; `python3 benchmarks/pcie/tests/host_refusal.py` (mock only; never run as physical test). The replay scripts encode executed local test logic; only the original recorded commands have been executed in this session. Physical steps require separate owner approval.

## Coordination

#1 must return immutable build, verified flag/arity, alias mapping and observed assignments (including output, embedding and PLE), exact graph dispatch/copy telemetry and fallback. #3 must return sanitized topology v1 with negotiated link provenance, free/maximum individual allocation limits, authenticated GGUF tensor byte manifest, shard/template identities and host budget. #4 must return actual residual stream/PLE lookup/expert/cache/recurrent graph transfer sizes, actual table manifest and exact model/graph identity. Fabric returns placement v1, plan digest and ordered intervals, strict trace format, matrix and owner-bounded native benchmark. No sibling path edited.
