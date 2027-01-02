# Owner-operated bounded CUDA transfer laboratory

Status: source authored; native compilation BLOCKED (no nvcc in current execution environment); physical execution NOT RUN. No automatic run or peer enablement. Build only with a separately verified CUDA 11.x/host-compiler tuple and inspect native sm_37 SASS. Example build: `cmake -S benchmarks/pcie -B build-pcie -DCMAKE_CUDA_COMPILER=<verified nvcc>`, then `cmake --build build-pcie --config Release`. No driver or toolkit installation is authorized by this mission.

## Run interface (do not execute until owner separately approves the relevant commissioning stage)
`k80_copy --owner-approved MODE ORDINAL PCI_BDF ALIAS BYTES REPETITIONS SECONDS [ORDINAL PCI_BDF ALIAS] [--approved-peer]`

Explicit local PCI identity must match each ordinal; alias is the only identity emitted. Modes: pageable-h2d, pageable-d2h, pinned-h2d, pinned-d2h, staged, peer, concurrent-h2d, concurrent-d2h. The peer mode additionally requires explicit peer approval and capability; a peer API copy with successful integrity is not proof of the wire path. Staging is explicit, two separately timed API copies; do not label fallback as direct. Concurrent runs use two separate workers and report actual timed interval overlap; zero overlap is not a concurrency witness. Host copies' source reset, setup and verification traffic is excluded from measured payload timing but accounted separately.

Bounds: one or two explicitly selected devices, 1 KiB to 8 MiB, 1–128 repetitions, 1–30 seconds, 512 MiB timed API bytes per invocation. The cooperative time limit cannot interrupt a wedged driver call; use an owner-supervised external watchdog and halt on timeout/error. No automatic retries. One invocation is one size and mode; no automatic progression. Verify each transfer's bytes; output failure exit is not a qualified receipt. Native results contain API bytes, not measured PCIe wire bytes. Device errors or electrical, thermal, Xid/AER symptoms are stop conditions under AGENTS.md.

## Matched finite matrix (all physical rows NOT RUN)
For each approved topology (one native-slot GPU, two on one board, one x1 card, two x1 cards on distinct roots, shared uplink), keep the exact same driver/runtime/build/model/topology identities. Each row is separately approved, not a loop to run unattended.

| Phase | Modes | Sizes (bytes) | Repetitions |
|---|---|---|---|
| Latency | pageable/pinned H2D/D2H | 1024, 4096, 16384, 65536 | 16 |
| Prefill | pinned H2D/D2H | 131072, 524288, 2097152, 8388608 | 8 |
| Load | pinned H2D/D2H | 8388608 | 16 |
| Pair intra-board and inter-board, both directions | staged; separately authorized peer | 4096, 65536, 524288, 8388608 | 8 |
| Shared upstream | concurrent H2D and D2H, separate runs | 65536, 2097152 | 8 |

Begin with smallest separately approved transfer and one repetition before advancing to a matrix row. Do not publish PCI BDFs, UUIDs, machine names, raw logs or local paths. Preserve local failures. Report exact executable hash, source/tree, build toolchain, sanitized topology ID, limits, timing/percentiles/units, sample count, payload vs API bytes, observed synchronization/verification, capability and fallback. Actual direct-copy transport verification and complete runtime trace remain separate gates.
