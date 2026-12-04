# Evidence policy

Lane paths: runtime/, fabric/, commissioning/, qwen4/ under evidence/. Publish only intentional sanitized source-bound reports, manifests, small fixtures and hashes. Raw host/device identifiers, private machine diagnostics and large artifacts stay local; never commit model weights, passwords, access tokens, unreviewed third-party binaries or arbitrary logs.

A receipt must identify scope, source SHA/tree and dirty state, build identity and toolchain, model shard hashes/template and exact config where applicable, topology identity, actual commands (sanitized), timestamps, limits, exits and raw evidence hashes. Report PASS, FAIL, BLOCKED, INCONCLUSIVE, NOT RUN, N/A by gate. Include reason and next required evidence. Do not erase adverse observations or recompute a historical result to replace a failure.

Evidence scopes: synthetic/modelled; host CPU; native CUDA compile; native binary inspection; non-Kepler GPU; physical GK210; physical multi-card; owner visual/operational review. A lower scope never implies a higher scope. Keep build success, actual dispatch, reference fidelity, per-device allocation, transport timing, throughput, quality, physical safety and admission separate.

Benchmark stage: inventory / load / prefill / decode / transfer / quality / lifecycle. Use exact units, actual sample counts, p50/p95/p99 if meaningful, bounded repetitions, and availability flags. Unsupported/unobserved values are null/absent, never fabricated zeros. Mark estimates as estimates. No physical result at bootstrap.
