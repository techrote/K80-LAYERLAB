# Dependency-ordered programme roadmap v1

Four concurrent lanes, one shared authority. Each can implement its isolated software before hardware availability; physical gates are sequential and owner-controlled.

| Checkpoint | Observable result | Owners / dependencies |
|---|---|---|
| M0 Foundation | Charter, four issues, common schema examples, immutable start | Integration (this bootstrap) |
| M1 Software-ready | CPU runtime, pinned source/compiler plan, synthetic topology + placement planner, read-only inventory tooling, Qwen4 source/operator inventory | All four independently |
| M2 Native build | Actual CUDA 11.x sm_37 compilation, SASS inspection, exact binary identity, operator matrix; validated launch plans | Runtime → Fabric / Qwen4 / Commissioning |
| M3 First hardware | Safe single-card native slot, both GPUs enumerated; one-device dense reference; peer matrix measured only when authorized | Owner + Commissioning; Runtime M2 |
| M4 Narrow-link control | Same model native vs x1, one-/two-device parity, actual transfer receipts, no hidden fallback | Owner + Fabric; M3 |
| M5 Four-/six-device control | Stable four and six devices, complete placement and bounded dense/conventional MoE runs | Owner + all lanes; M4 |
| M6 Flagship Qwen4 | Exact Qwen4 text graph on CPU reference, Kepler operator coverage, separately placed PLE, actual per-device capacity and end-to-end text output | Qwen4 + Runtime + Fabric; staged M3–M5 |
| M7 Comparative laboratory | Precision/context/placement sweeps, quality and throughput; optional higher-context/MTP/vision only after baseline | Owner approval and M6 evidence |

M6 CPU graph investigation may run earlier than M3; any actual GPU flagship launch still requires prior physical gates. Do not block small-model controls on the flagship. Do not block software development on hardware. A failed compatibility result is a valuable conclusion. Neither issue count nor CI green implies physical acceptance.

## Lane interfaces and handoff order

- Commissioning → Fabric: sanitized topology JSON, real or synthetic explicitly labelled; model manifests and GGUF byte metadata.
- Runtime → Fabric: runtime build identity, verified flags, backend/tensor placement visibility, copy accounting and fallback behavior.
- Fabric → Commissioning and Qwen4: per-device budgets, contiguous layer intervals, explicit host tensor allocations, transfer estimates and runtime-consumable launch plans.
- Qwen4 → Runtime: concrete unsupported-op reproducer, exact graph and model revision, narrow patch proposal; Runtime owns common backend repairs.
- Qwen4 → Commissioning/Fabric: PLE table variant manifest, actual lookup and multi-stream/cache footprint requirements.
- All → Integration: source-bound qualification receipts and remaining blockers; shared contracts change only through coordinated approval.

## Priority and admission

1. CPU-only/small dense text control; one GK210; two GPUs on one board.
2. Conventional dense and Qwen3-30B-A3B MoE across suitable devices.
3. Qwen4 flagship text, host PLE versus supported baseline. Advance Q4 → Q5/Q6 → Q8 only when per-device admission and measured operator availability justify it. Start with 512–2048 token context; grow only under measured budgets.
4. Qwen3-Next-80B-A3B and GPT-OSS-120B are secondary capacity experiments, conditional on model support and fit. No implied fit from advertised parameter counts.
5. Optional vision and MTP are distinct later research, off initially.

## Predeclared comparisons

Matched source, quantization, model shards, tokenization, seed, prompt, context, batch, output cap, cache type, build, device order and topology. Separate cold load, warm prefill and decode. Measure latency/throughput, memory per device, transfer bytes by stage/edge, fallbacks, thermal/power/clock observations and quality. Compare 1/2/4/6 devices and native/x1/shared uplinks only when those configurations are physically verified. Distinguish one-request latency from concurrent aggregate throughput. No open-ended or automatically scheduled hardware campaign.

## Definition of done

Each issue's deliverables and explicit gate matrix; independently reviewed reproducible software; owner-controlled commissioning kit; source-bound receipts; no fabricated or inherited hardware pass; no mainline admission without owner decision. See STATUS.md for initial state and ISSUES.md for actual issue links.
