# KEPLER-INFERENCE-RUNTIME-001 — source and compatibility ledger

**Disposition: Draft/HOLD; isolated host candidate, full runtime admission BLOCKED.** 4 December 2026.

## Immutable sources and donor boundaries

| Source | Exact identity | Scope observed |
|---|---|---|
| LayerLab baseline | c4863a7d2522426a25b292f69e5d162425a278db / tree 91ab1e387aca4b5382dcfb36991ed4f910eb7c8a | issue #1 branch and shared contracts; read from connector |
| Selected modern llama.cpp | [74e7f44650e264c311e777cd894e24f9847dc050](https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050) / b9ab13d21d7a14929b0b7dd2ab6618f22b18ab72 | GitHub API confirmed merged Qwen4 #33626 and source; not downloaded/compiled |
| External PLE | [5f490d7bfe78844e6390c869454c149fd7e003a8](https://github.com/ggml-org/llama.cpp/commit/5f490d7bfe78844e6390c869454c149fd7e003a8) | merged #31185; modern parser contains --ple/--shard alias; no separate native proof |
| Older llama.cpp | [56381e407c0ccfb3a6f71e668a27a901001d22ce](https://github.com/ggml-org/llama.cpp/commit/56381e407c0ccfb3a6f71e668a27a901001d22ce) / 24d31963e64a61fc390ecbdd12f7245a9feb73f9 | accepted k80nsai #25 import; no Qwen4 inference claim |
| k80nsai [#25](https://github.com/techrote/k80nsai/pull/25) | main merge fcf54b8671035b3959e851d842bbf5c8e7ba2fe7 | donor Windows host build 2/2; not rerun here |
| k80nsai [#26](https://github.com/techrote/k80nsai/pull/26) | 2233fcf30c2f2c3389a0fa8ef697e913beb1805c | unmerged compile-pending; zero vendor patches; inspected K04 CMake and sm_37 parser |
| k80nsai [#27](https://github.com/techrote/k80nsai/pull/27) | 86d0353876a1738d7651b5c63423a1e05e5cb1e2 | independent native Q1/basis host oracle; not imported into ordinary reference |
| k80nsai [#28](https://github.com/techrote/k80nsai/pull/28) | d004ee6aaa423da4c696015915c23fbdebdfa120 | live binary realisation draft, host only; separate research |

Read AGENTS, ROADMAP, STATUS, README, SOURCES, mission, all shared schemas/examples and evidence policy at the actual baseline. At least one file request using issue #1's older 9636b534 reference returned HTTP 404, so the complete normative content was recovered at the designated branch baseline. The branch was unclaimed and exactly at baseline. No root/shared or sibling edits.

Authenticated source-file blob identities at modern pin: ggml/src/ggml-common.h 1dbbe326d0fc6a5ce8a86d237cb94901340443af; ggml/src/ggml-quants.c 40ffe1e6bfda4797708607684c0de332aec3e06e; ggml/src/ggml-cuda/CMakeLists.txt 00d1156196c51c28e593f5c321a2680f27fe5521; ggml/CMakeLists.txt 8d8be6517c06be81821fee56e8cc9125d9110b81; common/arg.cpp 7b9db4263b73dc455332ac2ba998d6eeec630aab; src/llama-model.cpp 4de6e71c11be00abc6d262ed5df9308ce87eb614; src/models/qwen4exp.cpp e88a12ee933bbf379c0812b8584ff7463475718b; tools/completion/CMakeLists.txt a310251eff6e18c5ab09787066d7c76afa673e8f. These establish source facts, not actual built flag support. Source inspection identified the output-layer offload rule and implicit CPU buffer fallback. First implementation initially proposed n GPU decoder layers directly; corrected in 25f06203 after verifying that output counts as an additional layer. All final interface tests rerun.

## Build choice and patch manifest

Select modern Qwen4 upstream for forward compatibility, compare older pristine donor as independent conventional baseline. No speculative Qwen4 backport and no vendor patch yet. Older donor has accepted host import but no actual native sm_37 success; neither path can be selected as production winner until real compilation. Modern source includes Qwen4-specific loader/graph code and parser flags, not proof of execution or full operator support on CPU/GK210.

Patch series: empty. No upstream code redistributed. The native inspection criteria and conservative flag profile are adapted from read-only k80nsai K04 inspection/build approach (source above); the standalone scalar test and placement/wrapper code are local. Preserve upstream LICENSE, third-party notices, original source Git history in any acquired checkout; review licensing before redistribution. Source pin verification is mandatory.

Candidate Linux-first profile: existing CUDA 11.8, native 37-real, matched GCC/G++ 11.x, explicit CMake/Ninja binaries, shared bundled ggml/llama, generic x86-64 CPU flags (native, SSE4.2, AVX, AVX2, AVX512, FMA, F16C, BMI2 off; repacking and llamafile off). Graphs, FA, NCCL, VMM and peer copy disabled, CUDA 11 bundled CUB/CCCL selection. No assumption that actual Xeon has advanced ISA. Candidate exact tool/library versions must be recorded from the supplied installation; no CUDA compiler/library or R470 driver was available to pin actual bytes. Actual local host-only tools: GCC 14.2.0, CMake 3.31.6, Ninja 1.12.1, Python 3.13.5, Git 2.47.3. These are not a validated CUDA host tuple.

NVIDIA [CUDA 11.8 release notes](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/) and [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) describe Linux CUDA 11.x minor compatibility from 450.80.02. R470 is consequently a candidate under limited-feature minor compatibility, not guaranteed for this runtime. PTX JIT and APIs requiring a newer driver may fail; cuBLAS/runtime/library interdependencies and actual GK210 support must be checked. Require real native SASS, not PTX alone. No upgrade/install or compatibility bypass authorized.

The first real build attempt stopped at preflight, not a CUDA translation-unit diagnostic: no nvcc/cuobjdump on PATH, no conventional toolkit root, missing pinned checkout. Direct GitHub git transport failed DNS (exit 128), but connector access verified source metadata and published exact locally tested lane blobs. Do not claim compiler errors in warp primitives, half, DP4A, CUB, Tensor Cores or graph APIs when none were compiled.

## Quantization and architecture matrix

Host PASS below means the standalone analytic C++ fixture only. It does not establish llama.cpp's actual implementation or runtime dispatch. Native and physical gates are separate.

| Operator/dtype | Host standalone | Upstream CPU | sm_37 compile/operator | Physical |
|---|---|---|---|---|
| FP32 / F16-storage dot | PASS | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 packed decode/dot | PASS | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| Q4_K, Q5_K, Q6_K packed decode/dot | PASS | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| Q2_K/Q3_K, IQ variants, MXFP4, other formats | NOT RUN | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| Simple RMSNorm / rotary pair / single-head attention | PASS | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| Packed dense matvec/logits and top-k MoE + shared expert fixture | PASS | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| GQA, full attention/KV cache, full MoE graph/gather | NOT RUN | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| Qwen4 sparse attention, Gated DeltaNet, multi-stream residual, PLE | #4 separate fixture; NOT RUN here | BLOCKED | BLOCKED / NOT RUN | NOT RUN |
| BF16/FP8/Tensor Core paths, optimized MMQ/cuBLAS, memory APIs | NOT RUN | BLOCKED | BLOCKED / NOT RUN | NOT RUN |

All production model families (small dense, Qwen3 dense, Qwen3-30B-A3B, GPT-OSS, Qwen3-Next, Qwen4) remain unqualified. Real model files/shards, revision/hash/template, logits and tokenizer evidence not present. Qwen4 source recognition PASS only for pinned metadata/source inspection. No runtime model ID, GPU build ID or observed topology identity invented.

## Exact gate dispositions

| Gate | Status | Evidence / next required |
|---|---|---|
| Issue ownership, designated source and donor API identities | PASS | claim, exact branch, source metadata |
| Actual pristine upstream worktree and license-file verification | BLOCKED | obtain reviewed local upstream source checkout |
| Standalone C++ reference configure/build | PASS | Release + UBSan; 3/3 CTest each |
| Host numerical tests | PASS | 939 quant + 44 graph + 11 refusal checks per build |
| Semantic placement and inspection parser controls | PASS | 16 test methods, including six device-count cases; synthetic only |
| Bounded CPU completion wrapper controls | PASS | 7 tests; fake parser/fictional bytes, never model PASS |
| Full schema validation/integration fixture execution | NOT RUN | actual shared schemas/examples read remotely; interface fixtures tested locally |
| Upstream CPU build and real dense model | BLOCKED | pinned checkout and approved model missing; no model run |
| Native CUDA configure/compile | BLOCKED | CUDA 11.8 and supported compiler unavailable; no source compiler diagnostics |
| Actual native SASS inspection | BLOCKED | no backend binary or cuobjdump |
| Backend fallback/observed placement/direct/staged CUDA copy | NOT RUN | actual backend, approved measured topology and instrumentation required |
| Qwen4 graph, PLE placement, reference logits | BLOCKED | actual model + runtime; consume #4 separately |
| Owner physical GK210, 1/2/4/6 GPUs, x1, thermal/performance | NOT RUN | owner staged M3–M5 only after native build |
| Production admission | BLOCKED | independent review + owner approval; Draft/HOLD |

Source commit tested: 6d87f8e7c922053318e53a8d16224f8bdacb4e2f; tree ec0bdd6355ea1c885810ac0014100bb0ca77bb29. Local lane-source files were recreated byte-for-byte, verified with Git blob IDs against the remote source, and built in fresh external directories; full repository clone was not possible. The evidence commit only appends documentation and receipts, preserving code identity. Actual tool outputs/exits and SHA-256 in evidence/runtime/host-qualification.txt. No GPU, model, paid compute, owner machine, credentials, root/shared contract changes or merge.

## Required continuation

1. Owner or an authorized non-physical build environment provides pristine pinned source and the complete matching toolchain. Run build-only CPU and CUDA profiles independently, retain actual first failure and narrow deterministic repair patches as needed. Check actual generated flags, linked library identities and native binary inspection. Do not treat unused CMake flags or successful configure as qualification.
2. CPU-only reviewed dense control with exact registry identity; compare real tokens/logits. Then actual ggml backend-operator tests on authorized hardware only; separate compilation from execution, force correct fallback or reject. Need real grouped queries, expert and Qwen4-specific operators, dispatch and memory refusal.
3. Consume #2 topology/placement and #3 model manifest; budget extra output projection and host input tensor, resolve device aliases, record per-tensor observed placements/bytes, explicitly classify all fallback and actual copy legs. No activation/copy proxy presented as measured PCIe.
4. Coordinate #4 exact unsupported-op reproduction and PLE graph; any common patch belongs to this lane. Owner authorizes staged physical admission. Do not merge or close issue.
