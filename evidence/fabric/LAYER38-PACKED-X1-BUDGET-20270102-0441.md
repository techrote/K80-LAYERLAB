# Layer38 packed activation x1 decision budget — 04:41

Exact placement #6 `eba7a1d157628e868eb35824342e62d8af6fee1a`; #5 native graph receipt `3229def04af1a79eb8b4f4a3c34db8d9a191fdf0`; #7 compile-only packed activation `3bf923d11d376778b0b89a12b3a46e589aeea6e7`. Read only pinned published evidence; zero new model/backend/GPU runs. Ten exact blob pins and numerical summary in adjacent JSON. The 03:33 actual native F32 graph observes 20 routed nodes and 45 direct edges; the 03:41 scheduler trace has one CPU split, zero copy inputs, slot0; immutable GPU/model owner UNKNOWN. The new #7 native synthetic fixture demonstrates the old unquantized F32 error and correct packed integer/FMA arithmetic, not actual GPU performance or real model values.

## Minimum payload, not a wire measurement

Actual 19:13 prior three resident projections: 41,824 B H2D, 98,304 B D2H. Actual 20:13 and 21:13 compact activation: 2,368+0+4,384=6,752 B H2D (one native 2,336 B Q8_K activation plus 32 ordered local IDs; 4,352 B Q8_0 down rows plus 32 IDs), same 98,304 B D2H. 83.86% less H2D, not 83.86% less time. Warm weight uploads zero, but still 22,675,456 B selected host validation read floor per triplet and full 24,576 independent dot values.

New #7 compile-only ABI has one 2,336 B Q8_K input, 32 B slot list, 16,384 B F32 scratch and equal status array, 4,352 B CPU-packed ordered down rows, 65,536 B route outputs and equal status array. Assume local IDs remain resident for both launches; restaging them costs another 32 B H2D. Status initialization must be nonzero before dispatch (device memset assumed, extra API/compute time unmeasured). To return GPU scratch to native CPU pack: scratch and statuses 32,768 B D2H before down pack; down values and statuses 131,072 B D2H after down launch. That is only the current ABI data/status floor, and **not a complete oracle**: fused gate/up currently exposes scratch, not both separate gate/up dot results. To preserve the previous independent per-projection CPU oracle, a future diagnostic must expose at least 2×16,384 B additional values (and any required additional status/metadata); do not substitute self-consistent scratch for the two independent comparisons. Independently recompute F32 GLU, native pack, and ordered weighted join; compare current packed bytes against the independent expected pack, maintain selected-byte provenance and original fallback. Do not publish partial results.

| Dataflow | H2D B | D2H B | Total B | Gen1 x1 floor ms | Gen2 x1 floor ms | Gen3 x1 floor ms |
|---|---:|---:|---:|---:|---:|---:|
| Actual old replicated | 41,824 | 98,304 | 140,128 | .5605 | .2803 | .1423 |
| Actual compact | 6,752 | 98,304 | 105,056 | .4202 | .2101 | .1067 |
| New CPU pack, current ABI data/status only — **incomplete oracle** | 6,720 | 163,840 | 170,560 | .6822 | .3411 | .1732 |
| CPU pack plus independent projection output floor | 6,720 | 196,608 | 203,328 | .8133 | .4067 | .2065 |
| Device-local exact pack with same full oracle | 2,368 | 200,960 | 203,328 | .8133 | .4067 | .2065 |
| Device pack + final join, same oracle | 2,400 | 209,152 | 211,552 | .8462 | .4231 | .2149 |
| Prior physical synthetic BF16 fixture's actual API payload | 2,400 | 127,264 | 129,664 | .5187 | .2593 | .1317 |
| Output-only aspiration — **not admissible** | 2,400 | 8,192 | 10,592 | .0424 | .0212 | .0108 |

Theoretical decimal byte rates after line encoding only: 250/500/984.615 MB/s per direction for x1 Gen1/2/3 (2.5/5/8 GT/s, 8b/10b or 128b/130b). Ideal sequential dependency serialization = payload/rate; excludes all TLP/ACK/flow control, platform overhead, staging, allocation, synchronization, contention and queueing. Actual negotiated link generation/rate and wire traffic are not established by these receipts; the #6 dedicated transfer matrix remains NOT RUN. Historical API timings are elapsed measured host windows, not measured wire bandwidth. Do not compare an ideal byte/rate floor as a measured kernel or end-to-end latency.

**Local pack saves a round trip, not total verified bytes.** CPU-allocated down pack transfers 4,352 B H2D; device-local pack needs those same bytes D2H for independent exact pack comparison, while scratch/status and projection outputs still must be obtained for full oracle. It can avoid an intermediate host dependency/fence by queueing gate/up → pack → down, and allow all data/independent checks at an atomic end boundary; still requires one exact native pack reference and all statuses before graph publication. Actual #7 has two launches with intermediate CPU return, pack, upload dependency; local separate pack would require three launches, join four, but may share one stream/terminal fence; device status memset(s) and host readbacks remain. Final join adds 32 B router weights and 8,192 B joined output if full down outputs remain available to the independent oracle. A two-bit per-row exact status protocol (0/1/2 + not-executed sentinel) could theoretically reduce 81,920 B explicit status arrays to 5,120 B, saving 76,800 B (Gen3 ideal .078 ms); not implemented or approved, must preserve per-row identity/fail-closed semantics. No implicit status aggregation or oracle removal.

Full cold native bank 725,614,592 B has theoretical one-way x1 Gen1/2/3 serialization 2.902/1.451/.737s; selected eight-bank compact 22,675,456 B .0907/.0454/.0230s, ratio32:1. Achieved resident placement of all selected routes is not established by compact synthetic trial; dynamic hot misses must stay CPU or upload under validated ownership, not pretend warm.

## Actual prior layer timings, paired row re-extraction

All 155 prior actual triplets (31 each in 19:13 coding/visual, 20:13 coding/visual and 21:13 coding) independently checked for eight ordered distinct IDs and native 14/14/8, shape/transfer bytes, 3 cold uploads per prompt and 30 warm no-upload rows, three native oracle values sets (4096/4096/16384, zero mismatches), finite recorded phases. 2,661 read-only structural checks in V8. Pair by matching aligned recorded singleton row/ID order, exclude first cold per prompt, sum actual three bank phase times **within each same row** before deriving medians (not sum of medians). The 21:13 host was noisy; keep its evidence separate rather than pooling with quiet 19:13/20:13.

| Warm sample series (30 each) | measured CPU / checked GPU median ms | measured activation+output timer median ms | measured launch + sync median ms | selected snapshot median ms | independent oracle median ms | gap even if all transfer and launch/sync removed, median ms |
|---|---:|---:|---:|---:|---:|---:|
| 19:13 coding | 2.6048 / 6.8693 | .3585 | 1.0205 | 3.8165 | .4990 | 2.8432 |
| 19:13 visual | 2.6883 / 6.8379 | .3630 | 1.0200 | 3.7825 | .5040 | 2.8267 |
| 20:13 coding | 2.6646 / 7.9303 | .3460 | 1.9360 | 3.9040 | .5010 | 2.9709 |
| 20:13 visual | 2.8595 / 8.0704 | .3570 | 1.9440 | 3.9655 | .5350 | 3.0176 |
| 21:13 coding (noisy) | 3.6966 / 19.7439 | .3955 | .9505 | 4.4795 | .5960 | 4.0458 |

Every one of the 120 quiet warm rows remains slower if *all* recorded activation/output copy times and launch/sync time vanished (minimum residual loss 1.2708ms among 120); snapshot + native oracle alone already exceeds its matched CPU enclosing time in all 120. The noisy series remains slower in 27/30 even after that subtraction, snapshot+oracle exceeds CPU in 26/30. Sync is host wait/device execution, not isolated kernel; setting it to zero removes the whole measured window, a deliberately optimistic counterfactual. Thus minimizing x1 payload is secondary to genuine immutable backing lifecycle and cost reduction with full independent validation. No permission to remove today’s checks. Actual newly observed CPU slot and same live backing pointers prove neither immutable native model bytes nor populated device copy/selection custody.

Conditional optimistic design budget (not current gate): let C and G be actual matched CPU/GPU enclosing times, V selected snapshot validation, T actual activation+output copy timer, L actual launch+sync. If future valid sealed ownership could replace V with zero, and T and L were completely replaced by new ideal transport and device-window cost, max new device window is C-G+V+T+L-ideal_serial_payload_ms. Independent oracle and other enclosing residual remain. Any extra legal ownership check, status initialization, per-projection debug/copy, CPU pack/GLU/join or error handling costs reduce available time. This is more optimistic than prior 19:41 budget which retained output copy; not a new admission requirement or a prediction. For quiet 19:13 coding/visual:

| Hypothetical full-oracle x1 transport | conditional median budget coding / visual ms | minimum coding / visual ms | historical 1.0ms BF16 fixture device window fits only |
|---|---:|---:|---:|
| Gen1 | .0927 / .1203 | -.1035 / -.1244 | 3/60 |
| Gen2 | .4993 / .5270 | .3031 / .2822 | 10/60 |
| Gen3 | .6995 / .7271 | .5033 / .4824 | 20/60 |

Prior physical **synthetic** BF16-related four-launch fixture device pipeline (2,400B H2D + launches + synchronization; no custody/result copy) was 1.0003–1.2100ms, actual full 127,264 B oracle download 1.338–2.100ms. Its Python custody 18.8–24.8ms and fixture-native oracle 109–155ms are not inference time. It is not true observed F32 graph, not the #7 packed kernel, and cannot estimate #7's speed. #7 actual native host test uses 24,576 synthetic rows, actual native pack and dot; exact down pack equality in that fixture, no real model stage values or measured GPU. Compiled gate72 registers vs prior32, so even device-side traffic/occupancy gain must be measured, not asserted.

**Recommendation.** Keep checked compact resident path/CPU fallback; no new GPU-local join optimization solely for bytes. First retain actual graph/selected-byte oracle and prove model owner lifecycle/copy-slot generation; then implement true F32 device pack with independently captured native packed bytes (not BF16), atomic graph-stage acceptance and quantify actual launch/validation/transport traces. GPU-local pack may be useful primarily to remove an intermediate synchronization dependency; total full-oracle payload does not shrink. Only then consider compact final join publication or a lossless per-row status transfer. No default GPU dispatch, no promotion, no measurement/speed claim; no renewed model/driver/cache or device execution for this evidence-only lane.

