# Measured selected-operator cost and acceptance ledger — 2027-01-01

Fabric draft #6 base c0cc121d6c24260a2ff94a490165daa6cd12efb6. Independent, additive CPU-only analysis of the three already-published sibling receipts, no model files, backend execution or new measurements from physical hardware:

- Architecture #5 b4ad2517d58d6eca7bc44a3d66ecc14e1ad2ea44, evidence/qwen4/k80-single-residency-matched-20270101-1438.json, exact Git blob 1cafed1a986942e3da6555f043ea1de2a623beaf.
- Architecture #5 a38a69b69e0b7cbdf725b809c424c4a9d4396222, evidence/qwen4/k80-qkv0-native-20270101-1513.json, exact Git blob 8a9c34e1efaaf0e415e51fe742d892e2d20ce3a4.
- Kernel #7 905ade9a35f5252553335ac390bebec4850be2c0, evidence/runtime/q8q8-nvrtc-sm37-20270101.json, exact Git blob 1d1fd64285d53b50d5e95b06f6b6ed2aa80fab12.

The sanitized input was extracted from those exact connector receipts: numeric fields in consecutive K80_SINGLE executed / K80_SINGLE operator log rows paired in recorded order, per-run decode counters, output hashes, actual row-check counts, direct enclosing operator profiles if present, exact tensor metadata and compiled launch layouts. No raw command lines, stdout text, host paths or telemetry copied. The source blob IDs are provenance pins, not an independent cryptographic attestation by the analyzer; an independent review can re-extract each field from the above immutable JSONs, in the order declared by phase_fields. The analyzer refuses invalid phase closure, output/length mismatches across comparison pairs, incomplete row checks, phase ordering, oracle mismatches, ABI mismatch or absent direct QKV profiles.

## Actual measured results and traffic accounting

| Named single-die selected operator | HC0, resident | QKV0, resident |
|---|---:|---:|
| Weight shape, Q8_0 | 8192 x 260 | 2048 x 12288 |
| Upload payload (once when slot is cold) | 2,263,040 B | 26,738,688 B |
| Activation H2D / output D2H each call | 8,704 / 1,040 B | 2,176 / 49,152 B |
| Warm snapshot validation read floor per call | 2,263,040 B | 26,738,688 B |
| Warm no-upload rows | 70 | 10 |
| Measured checked helper + oracle or encompassing op | 1.312 ms mean (helper + oracle, lower bound) | 12.704 ms mean (enclosing checked profile) |
| Direct matched CPU operator | NOT PROFILED | .739–.817 ms, .766 ms mean |

Each logged upload flag counts weight payload once. These are application payload and host read floors, not actual PCI Express wire traffic or total host memory traffic. On warm no-upload rows the weight phase measures host snapshot validation, not GPU transfer; on cold rows it includes upload and must **not** be reported as pure host validation. Sync is a host-clock wait and device execution interval, not an isolated hardware kernel timing. The enclosing profile minus helper and independent CPU oracle is separately retained as wrapper/residual; no hidden overlap or clock equivalence inferred.

HC warm no-upload helper+oracle 1.277–1.403 ms, mean 1.311886; snapshot .371143 ms, sync .676014 ms, oracle .181957 ms. The long matched forward/reverse full-model sequences observed CPU 5.730 vs warm checked 6.285 tokens/s mean (+9.686%), with equal output hashes and oracle rows. This is not a causal estimate of HC acceleration: direct CPU HC operator time is missing and other CPU/cache timing varies. The useful current priority is to **retain the working checked HC path** and instrument the matched direct CPU HC operator with the same barriers before claiming an isolated improvement. A future packed HC test needs the same selected tensor and checked parity; no extra hardware action was executed here.

QKV actual direct CPU profile .739–.817 ms; checked warm GPU profile 12.619–12.913 ms, first cold 276.749 ms. Actual equal-output full-model matched rate 5.02 CPU vs 4.50 GPU tokens/s (−10.359%). This is negative performance evidence.

## QKV break-even acceptance boundary

Let P be each real warm enclosing GPU operator duration, S its logged sync wait and V its warm host snapshot validation. Compare against the fastest (strict) and slowest (optimistic) measured direct CPU profile, not whole-model throughput.

- Measured snapshot + independent oracle alone is 4.873–5.180 ms, already above the **optimistic .817 ms CPU time**.
- Counterfactual kernel-only best case removes *all* sync duration (not just the GPU arithmetic). The residual P−S is 5.195–5.484 ms. Optimistic budget CPU_max−(P−S) is −4.667..−4.378 ms; even the ideal zero-time sync cannot break even.
- If both old snapshot and sync costs were replaced via some still-correct mechanism, the maximum combined budget CPU_max−(P−S−V) is −.118..+.002 ms (mean −.0419 ms). The small positive extreme is at clock rounding scale, not usable performance headroom. This is arithmetic only, not approval to remove checking. With other observed phases/residual/CPU oracle held fixed the target remains structurally unattractive. A correct design needs broader wrapper/transport/oracle and custody changes, with equivalent checks independently timed. Never skip the required oracle, exact snapshot mutation semantics or parity verification merely to meet a timing target.

Ranked evidence-based recommendation: (1) HC resident reuse is the currently stronger experimental option; measure direct matched CPU HC for honest attribution. (2) QKV kernel-only speed work cannot yield break-even against the present checked path; prioritize correct custody/phase co-design and independent operator timings. (3) packed #7 Q8xQ8 grouped kernel has actual SM37 static compile/CPU arithmetic evidence and exact plan fits both current projection ABIs (QKV0 grid 3072, block128, dynamic shared 2432; HC grid65, block128, 9728). It has **no actual GPU timing**, no occupancy or acceleration claim, and remains an isolated integration candidate under #5 ownership. Physical timing/parity must be independently validated with existing checks and same prompt/length/seed/order and current selected device, only when already approved.

## Reproduce

From repo root:
    python -B -m unittest discover -s fabric -p test_operator_costs.py -v
    python -B fabric/operator_costs.py fabric/fixtures/observed-operator-costs-20270101.json --out evidence/fabric/operator-costs-20270101.json

Actual CPU-only Python run: 12/12 tests exit 0 (valid ledger, source/ABI coverage, phase closure, measured bounds, mismatch/refusal tests). No model headers or weights, network downloads, CUDA driver/GPU calls, configuration changes, backend launches or new physical timings in this lane. No source change to sibling #5 or #7. No extrapolation to full GPU residency, other contexts, multiple dies or different quantizations.

