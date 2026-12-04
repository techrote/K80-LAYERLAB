# SPARSE-MOE-DEVRIG-ADMISSION-001

**Execution:** Sol XHigh, systems engineering, local inference, GGUF capacity planning, measurement tooling and reproducible delivery. **Branch:** integration/sparse-moe-devrig-admission-001. **Own:** commissioning/, models/, tools/, evidence/commissioning/. **Disposition:** Draft/HOLD. Read START-HERE, AGENTS, ROADMAP and shared contracts; claim issue. Owner plans Xeon 128 GB build 5 December 2026. No machine access, installs, downloads, hardware activation, BIOS changes, paid compute or merge without separate authorization.

## Mandate

Deliver the executable commissioning and inference laboratory for tomorrow's build. Begin hardware-free with useful tooling, not physical assumptions. Qwen4-35B-A3B is flagship; first establish small dense and conventional MoE controls. Provide actual software so owner can run finite gated campaigns after physical approval.

## A. Read-only inventory and environment check

Build Linux-first standard-library-friendly inventory utility with bounded subprocess calls, explicit unsupported/missing states, JSON output using topology v1 and public redaction. Capture CPU instructions, host/NUMA/memory, storage, OS/kernel, driver/toolkit, local GPU UUID/PCI identities, board grouping if observed, link width/generation, ECC/free memory, thermal/power/clocks/throttle and error observations. Tools such as lscpu, lspci, nvidia-smi and topo -m only when authorized and available. No privileged default, no mutation, no automatic transition from inventory to workload. Use synthetic records and mocked command-output fixtures for pre-hardware tests. Preserve locally exact raw records, publish aliases only. Actual motherboard, Xeon SKU, OS and link topology unconfirmed.

## B. Physical gates and commissioning kit

Prepare explicit owner-operated stages: host stable; one K80 native slot, both GPUs enumerate; single-GPU dense smoke; dual-GPU same-board; matched x1 reference; four devices; six devices; conventional MoE; Qwen4 text. Each has PASS/HOLD/FAIL, explicit owner approval and aborts for thermal/power/cooling concerns, Xid/AER, missing devices, invalid numerical output. K80 passive airflow and 300 W board rating, three boards up to 900 W GPU alone; correct manufacturer-specified CPU-style power connection and adequately rated risers/cables/PSU; no improvised pinouts, SATA-powered risers or hardware safety claims. Read official board docs and actual motherboard requirements. No automatic BIOS/4G Decoding, driver/OS, IOMMU/ACS, power or clock modifications. Keep legacy stack isolated; no public listeners.

## C. Model registry and acquisition

Create manifest-driven registry of candidate families with explicit UNVERIFIED/BLOCKED until exact source and artifact identities: small dense 1–4B, Qwen3-4B, conventional 7–8B, Qwen3-30B-A3B, GPT-OSS-20B, Qwen3.5-35B-A3B, Qwen3-Next-80B-A3B, GPT-OSS-120B stretch, Qwen4 flagship with separate PLE table. Record revision, all shard hashes and byte sizes, tensor metadata, model/template/tokenizer/quantization, graph/operator requirements, cache type and license. No claims of fit or support from file size/active count. Build dry-run acquisition planner with disk checks and explicit user choice, optional authorized resumable verification. Never auto-download huge weights or commit them. No remote-code execution automatically.

## D. Capacity planning and launch console

Implement safe local GGUF metadata inspection, model manifest and context/cache accounting. Coordinate Fabric optimiser; use its interface rather than independently implementing competing layer placement. Bind plans to real per-device budgets, context, model, runtime and topology; refuse incomplete or mismatched plans. Account for host RAM and storage, PLE, CPU layers/experts, expert caching, CUDA buffers and ECC. Compare fully resident decoder, CPU PLE/GPU decoder, explicit CPU/GPU layers, CPU experts, separate caching experiment and CPU-only. No weight streaming disguised as residency. Start 512/1024/2048 context, then grow with evidence. Produce local-only CLI or compact workbench for inventory, model plan, verify, bounded owner-triggered launch/benchmark and results; verify all flags against actual pinned binary. No public serving or automatic physical execution.

## E. Measurement and model-quality lab

Prepare finite matched matrices for 1/2/4/6 GPUs, native slot/x1/shared uplinks, resident vs host-assisted, precision and contexts. Separate load, prefill, first token and decode; record token rates, p50/p95 inter-token delay, resource per GPU and host, fallback, transfer counters, temperature/power/clock observations, actual output and errors. Hold model, template, prompt, seed, context, cache and build fixed when comparing placement. Compare single request vs bounded concurrent aggregate throughput. Prepare permitted original compact evaluation corpus (reasoning, code, summarization, JSON, retrieval, multi-turn); preserve exact prompts and greedy/reference output, no cherry-picking. Record unavailable metrics explicitly.

## F. Deliverables and gates

- Read-only inventory tool + parser tests; safe environment check and redacted topology export.
- Model registry and dry-run acquisition tool, real metadata parser and capacity-plan validation, executable bounded launch recipes for verified configurations.
- START-HERE-style owner kit under commissioning/, safe first-hour procedure, staged physical checklist, finite benchmark runners, result collectors and report generator.
- Actual host tests, malformed metadata/identity/budget refusal, synthetic end-to-end replay and portable package manifest. Physical NOT RUN; dependencies explicitly BLOCKED where unavailable.
- Exact evidence, Draft/HOLD PR and handoff to all siblings. Do not duplicate Runtime compatibility or Fabric planner. No physical claims from synthetic tests.
