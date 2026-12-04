# Source and evidence ledger

Accessed/recorded 4 December 2026. External references are starting points, not installed artifacts or independent qualification. Workers must record immutable revisions and hashes of actual consumed source, licenses and local artifact bytes.

## Hardware and compiler

- NVIDIA [CUDA toolkit, driver and architecture matrix](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html): sm_35/37 Kepler's last toolkit family is CUDA 11.x and last driver family R470. Establish exact OS/driver/compiler/runtime library compatibility and minor-version limitations. CUDA 11.8 is a candidate, not a verified tuple.
- NVIDIA [Tesla K80 board specification BD-07317-001 v05](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/Tesla-K80-BoardSpec-07317-001-v05.pdf): two GK210 GPUs, 12 GB nominal each, passive cooling, 300 W board rating and CPU-style auxiliary connector. Per-device usable memory is measured; ECC and reserves matter. No system build or cooling acceptance inferred.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): inspect exact runtime release/source, flags, layer splitting, backend graph placement and copy behavior. Current upstream support may depend on unsupported architectures.

## Existing k80nsai engineering references (read-only)

- [K03 #25](https://github.com/techrote/k80nsai/pull/25), accepted reference main fcf54b8671035b3959e851d842bbf5c8e7ba2fe7.
- [K04 #26](https://github.com/techrote/k80nsai/pull/26), recorded candidate 2233fcf30c2f2c3389a0fa8ef697e913beb1805c; positive native sm_37 build pending at that checkpoint.
- [K05 #27](https://github.com/techrote/k80nsai/pull/27), recorded oracle 86d0353876a1738d7651b5c63423a1e05e5cb1e2.
- Pinned older runtime donor ggml-org/llama.cpp@56381e407c0ccfb3a6f71e668a27a901001d22ce. It must not be assumed Qwen4-capable. Refresh live candidate status and coordinate with BINARY-INFERENCE-REALISATION-001. Preserve exact upstream history and patches; no changes upstream.

## Flagship Qwen4 (public release 4 December 2026)

- [Official model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen4 repository](https://github.com/QwenLM/Qwen4) and [Hugging Face release article](https://huggingface.co/blog/qwen4). Reported architecture: ~35B main parameters plus ~20.5B PLE parameters (separate optional MTP/vision must be accounted), ~3–3.8B active reported depending on accounting convention; 40 decoder layers, hidden dimension 2048, four residual streams, Gated DeltaNet plus Qwen Sparse Attention, 256 routed experts. Verify model metadata rather than treating marketing counts as byte budgets.
- [ggml-org GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF): model-format support reported on launch day; no native Kepler claim.
- [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and [separable embedding table](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md). Published table variants (decimal GB, approximate file sizes): IQ4_NL 11.52, Q5_1 15.36, Q8_0 21.76, BF16 40.96. Candidate flags --ple and -ot per_layer_token_embd=CPU must be checked against pinned binary and actual placement. No claim of exact usable memory, quality, throughput or sm_37 support.
- [llama.cpp Qwen4 support PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626) and [PLE loading candidate #31185](https://github.com/ggml-org/llama.cpp/pull/31185): research references to authenticate and verify against chosen commit before use.

No weights downloaded; no model registry entry is admitted yet. Model card, converter, artifact revisions, file hashes, quantization metadata and template must be bound before execution. Do not use the 1M advertised context as initial test. Retain licenses, and do not redistribute model or dependency bytes without rights.
