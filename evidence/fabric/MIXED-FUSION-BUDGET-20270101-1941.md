# Layer38 mixed-triplet fusion budget — 19:41

Exact placement #6 base 0ca1a2b6abfe04ac450eead5bced7e2435a7e714. Exact actual integration #5 donor b274a1f23e1d1318dd2c4507bcc2050cca4e8a4b, receipt blob 91561a7b18e82667e93abb6b9e67d8252ce6c298 (raw Git SHA verified before calculation). Actual 186 physical launches/1,523,712 CPU oracle values were measured by the other lane, not here. This work is offline, reads no model or device, does not promote dispatch. CPU remains default.

The 30 warm coding and 30 held-out visual row pairs are aligned by the eight distinct layer38 expert IDs and retained route/output evidence; three cold bank uploads and 90 warm zero-weight uploads per prompt. Gate/up Q6_K × Q8_K and down Q8_0 × Q8_0. The measurements retain all three independent oracle checks, output copy and entire enclosing residual (includes CPU nonlinear/pack/join and graph overhead; not individually timed). Calculate a replacement **time budget**, rather than predicting GPU speed:
    
    CPU target - measured checked GPU enclosing time
    + replaced launch/sync windows
    + observed duplicate up activation-copy time
    [+ measured selected host snapshot check only if real sealed backing is proved]

A new measured fused window includes launch/sync, device work, and any new intermediate operations; it must fit inside the budget. No existing kernel compute is assumed free: replaced launch/sync is removed so an unknown new window can be budgeted. Avoid claiming the duplicate copy can be removed until the exact packed activation and ordered IDs are proved identical in that same graph dispatch. Never subtract CPU oracle/output/residual. Conditional sealed backing is NOT current GGML ownership; removal of snapshot term is an optimistic arithmetic bound, not current or future runtime proof.

| Replacement window, warm median | Coding ms | Visual holdout ms |
|---|---:|---:|
| Gate/up only, existing checks | -3.49865 | -3.48525 |
| Full triplet, existing checks | -3.18915 | -3.18155 |
| Gate/up, conditional sealed backing | 0.24650 | 0.28365 |
| Full triplet, conditional sealed backing | 0.55550 | 0.59215 |
| Full triplet, conditional sealed, 10% CPU improvement | 0.29478 | 0.33333 |

Current checks have zero positive budgets across both schedules and both prompts. On the conditional full triplet, minimum positive budget across 60 rows is 0.34090 ms; for 10% improvement it is just 0.09147 ms. Gate/up-only minimum is 0.04580 ms. These are observed-sample thresholds, not a future latency guarantee. Actual warm CPU enclosing medians 2.60475/2.68830 ms vs checked GPU 6.86930/6.83790 ms still determine default.

## Concrete bounded allocation/dataflow

The current full banks are 220,200,960 + 220,200,960 + 285,212,672 = 725,614,592 bytes. Actual separate activation uploads 18,720, 18,720, 4,384 bytes; all independent output reads 16,384 + 16,384 + 65,536 = 98,304 bytes. Eight Q8_K rows duplicate one 2,336-byte activation (8 blocks × 292 bytes); eight Q8_0 packed down rows are 4,352 bytes (8 × 16 × 34) plus 32 IDs. No weight upload on warm rows is actual, not zero host validation traffic.

| Explicit separate buffer plan | 256-byte rounded bytes | H2D input bytes | Required D2H bytes |
|---|---:|---:|---:|
| Current three launch buffers | 725,755,392 | 41,824 | 98,304 |
| Shared gate/up current packed ABI | 725,736,448 | 23,104 | 98,304 |
| Future one-row broadcast + device down pack | 725,736,192 | 2,368 | 98,304 |

These are deliberately non-overlapping explicit buffer sums, rounding each allocation, not actual device allocation receipts or complete VRAM fit: context, module, unknown temporary kernel workspace, runtime alignment, other tenants and overhead excluded. Future plan includes a separate 16,384-byte FP32 SwiGLU scratch and 4,352-byte Q8_0 down pack; it does not assume existing ABI supports either. Pair shares the current repeated input and ordered IDs only; down stays CPU-packed. Future device pack requires matching exact activation quantization semantics and independent host recomputation of nonlinear/down pack for full oracle. Do not substitute approximation or remove independent host validation merely because device output matches itself.

An atomic complete triplet is a future graph admission boundary: bind all three bank leases to the same actual model owner, device/module epoch, precisely ordered eight IDs and original activation; reject stale/overlap/shape mismatch. Keep individual gate/up/down staged outputs unreadable by the graph until every independent CPU oracle and crop condition passes. On any failure discard the candidate triplet, revoke affected context, and run the original CPU graph; no split publication. Gate/up pair is a smaller possible intermediate only if existing graph dependencies and full independent validation permit. No native immutability asserted: require the existing adjacent resident_backing contract with actual exclusive loader ownership and lifecycle proof before removing selected byte checks. No prefill, multi-card, model/file/cache, driver or firmware change.

## Cold repayment illustration, not a token-speed forecast

Actual observed cold enclosing CPU-vs-GPU delta 2,381.7122/2,383.2075ms. Charge this payment rather than hiding it in setup. If the conditional full triplet replacement window were measured at 0.25ms, these warm samples imply average savings 0.4904/0.4958ms and 4,857/4,808 warm tokens to repay the observed cold delta; 0.35ms gives 6,101/6,022; 0.50ms gives 9,908/9,697 and loses on 12/8 of the 30 rows. These are scenario arithmetic, not predictions of actual fusion or long-context performance. If true mean gain is nonpositive, no amortization.

Next actual measurement should keep each bank's admission/upload and live validation distinct, record H2D copies, enclosing fused launch-to-sync, D2H all independent outputs, independent host oracle/pack/join and full outer layer wall time, measure aligned allocation high-water and cold/warm lifecycle, then compare the same two held-out prompt classes and further held-out domains. Do not promote any GPU default before actual native quality and end-to-end speed wins, including cold costs.

Reproduce on CPU: set K80_MIXED_RECEIPT to exact #5 receipt file; python -B fabric/mixed_fusion_budget.py RECEIPT NEW_OUTPUT; python -B -m unittest discover -s fabric -p test_mixed_fusion_budget.py. DevRig native Python ran 9/9 tests, including malformed expert IDs, cold/upload drift, wrong extents, nonfinite phase, oracle failure, exact raw receipt mutation, allocation and nonpositive repayment. No native model load, GPU run, or benchmark claim by this lane.
