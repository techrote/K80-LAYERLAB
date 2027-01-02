# Actual Qwen4 single-die residency matched decode (2027-01-01)
Pinned previous accepted experimental #5 91e7dce, identical staged backend, Q4_K_M model, 12 CPU threads, greedy temp0 seed42, identical prompt, 128 requested context (runtime 256). Exact model tensor payload SHA256 012a678791f53988d830c839e138e798129ea5620c776e4e2c481cf4630fa171. Owner CPU tile and GT730 generation had terminated; one model process at a time. Selected GK210 PCI 0B:00.0; no changes to drivers/power/BIOS or models.

| Trial | Decode tok/s | ms per token | GPU calls | Warm hits |
|---|---:|---:|---:|---:|
| cpu | 4.95 | 202.05 | 0 | 0 |
| gpu-cold | 4.10 | 243.81 | 11 | 0 |
| gpu-warm | 5.46 | 183.32 | 11 | 10 |
| cpu-repeat | 5.35 | 186.96 | 0 | 0 |
| long-cpu | 5.76 | 173.51 | 0 | 0 |
| long-gpu-warm | 6.33 | 157.90 | 31 | 30 |
| reverse-gpu-warm | 6.24 | 160.24 | 31 | 30 |
| reverse-cpu | 5.70 | 175.58 | 0 | 0 |

All equal-length outputs are byte-identical across modes. 12-token stdout SHA256 1c5b634b5e7157c62605593600e929a971bc0e69a4a1e80bde3e6325da00617c; 32-token stdout SHA256 cb4840bf12b5956b2e26045ee083229e734a2c115ec7a511a49a8f1708e22620. All 21,840 actual GPU results matched independent in-graph CPU dot oracle within enforced tolerance (zero mismatches); no fallback. One first cold context then all subsequent warm calls reuse uploaded weights and scratch.
 
The longer reverse-order pair independently repeated the observed gain: CPU mean 5.730 tok/s, warm checked mean 6.285 tok/s (+9.7% in this controlled sequence). This is **observed end-to-end decode, not proof of isolated causal acceleration**; only a tiny one-layer projection was offloaded. CPU/cache variability exists, short warm-CPU comparison +2.1%. The decisive operator result is recurring cold overhead ~41 ms replaced by ~1.1 ms warm plus independent oracle. Keep checks; next step is qualify a larger real eligible resident operator and profile actual CPU operator time. No claims for arbitrary workloads, full-model GPU, multi-die or multi-card.
