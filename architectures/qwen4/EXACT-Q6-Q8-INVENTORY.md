# Qwen4 Q6/Q8: real tensor headers, not a synthetic quant guess

Draft/HOLD. **Historical illustrative stage counts below use the pre-correction sparse indexer floor; see [QSA cache row correction](../../evidence/qwen4/qsa-row-floor-20270101.md) for corrected estimates. Actual tensor inventory is unchanged.**

Base #5 a6d5cba9d1b748006ca11e4f4a8146de447b84b6.
Read #6 c097c76067b1d73c495f441645ec17b365c9dca2 and #7
779fac4d5b1f081fa76b92e76c4903f0ca5a12c4; no changes to their paths.

## Actual metadata

Pinned publisher: [Xylolabs/Qwen4-35B-A3B-GGUF at 32a098ccfab6b92702735d15dc71ecc591d2ff68](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GGUF/tree/32a098ccfab6b92702735d15dc71ecc591d2ff68).
The four split headers were read via HTTP 206, exact Content-Range and file size
checked, with a maximum permitted read of 16 MiB per header. Parser stopped
at tensor-directory end, before payload or padding. No tensor bytes read,
full shard downloaded, payload SHA256 computed, GPU accessed, or model loaded.
The second shard in either quant legitimately omits general.architecture.
Both have 912 unique tensors; Q6 first/second 670/242, Q8 516/396.
The upstream [pinned config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/config.json)
confirms 40 decoder layers, 2048 hidden, 256 routed experts, top 8 plus shared,
30 recurrent/10 full attention, four residual streams, 3-gram / 8 heads,
PLE layer IDs [2], 1 MTP layer. The GGUF counts **41** blocks because block
40 is an optional next-token predictor, not another required decoder block.
Do not confuse disabling MTP generation with proven exclusion of its weights
from actual runtime allocation.

| Actual packed tensor bytes | Q6_K | Q8_0 |
|---|---:|---:|
| Entire shard file sizes combined | 52,678,427,392 | 60,816,556,576 |
| Entire declared tensor payload, excl metadata/padding | 52,667,420,160 | 60,805,549,568 |
| Embedded PLE Q8_0, 128 x 160,003,584 | 21,760,487,424 | 21,760,487,424 |
| 40 routed expert banks (incl 3 packed matrices/expert) | 26,879,197,184 | 33,965,473,792 |
| 40 decoder dense tensors incl shared experts/router | 2,015,531,520 | 2,113,835,520 |
| Embedding + output (excl final HC) | 1,080,688,640 | 2,034,237,440 |
| MTP block 40 | 927,026,176 | 927,026,176 |

Both "Q6" and "Q8" are mixed-format files, not universal quant types:
Q6 contains 113 Q6_K, 433 Q8_0, 335 F32, 31 BF16 tensors; Q8 contains
4 Q6_K, 422 Q8_0, 335 F32, 151 BF16 tensors. Quantized bank sizes are
computed directly from each tensor shape/block format, not from file size
or a nominal bit count. Actual layer 0 Q6 experts are Q8_0, for example.
Both carry an identical *shape, type and byte count* for embedded PLE;
this does NOT establish equality of its contents. An external replacement
still requires exact compatible table, hash arrays, source runtime and
tokenizer. The total 20,480,458,752 PLE values occupy ~21.76 decimal GB
at 34 bytes per 32-value Q8_0 block. A lookup touches 16 packed rows of
128 values: 2,176 logical storage bytes prior to caching (not wire traffic);
after FP32 decode, 8,192 bytes for all 16 rows, if a backend actually
chooses to transfer that representation. Neither full-table transfer nor
native BF16 arithmetic should be presumed.

## Host-resident expert architecture implications

The existing hybrid planner was run with actual per-layer dense and packed
expert sizes, using synthetic equal contiguous layer cuts, context 2,048,
one sequence, 10 GiB GPU budget/device (not observed), 2 GiB max allocation,
512 MiB GPU reserve, 128 MiB per-stage scratch, 110 GiB host budget with
8 GiB reserve and 2 GiB workspace, all routed expert weights backed on host,
PLE host-backed, optional MTP left out of the estimate, no measured router
priorities. Input/output plus final HC are budgeted on endpoints. The
equal-count priority is an illustrative deterministic loading order, not
a workload or hit-rate measurement. The planner assumes separately
allocatable per-expert packed slices, requiring a custom runtime/dispatch.

| Example GPU count | Q6 cached experts of 10,240 | Q8 cached experts |
|---|---:|---:|
| 1 | 2,652 | 1,810 |
| 2 (one K80) | 6,553 | 4,821 |
| 4 | 10,240 | 10,195 |
| 6 | 10,240 | 10,240 |

For one K80, all experts cannot be resident under these assumptions. Keep
cold expert computation host-side rather than fetching packed weights per
token via x1. Evaluate observed router distributions before selecting cache
policy: counting hot experts cannot establish token hit rates. Preserve
router-weight normalization and shared expert separately. Stage crossings
may carry a four-stream 2048-wide residual (32 KiB/token FP32), but this
is a logical representation, not a measured graph copy. The onboard switch's
nominal downstream x16 does not prove P2P works; host x1 and possible
host-staged peer movement remain separate physical bottlenecks.
No fit, native kernel, topology, transfer bandwidth or speed claim.

## Reproduction and checks

`python architectures/qwen4/gguf_inventory.py SHARD1 SHARD2` reads only
local GGUF header metadata; does not load weights. Rejects unknown types,
bad block alignment, duplicate names, truncated header, overlapping or
out-of-file tensors, incomplete shards, inconsistent tensor counts and
wrong architecture. Only types listed in the source are supported.
All byte accounting is unpadded tensor arithmetic, not allocator state.
The companion JSON retains exact file sizes, header read limits, metadata
snapshot SHA256 (JSON serialization, not file payload hash), type counts,
per-layer bytes, scenario floors and optional MTP exclusion.

CPU qualification: 23 Python unittest controls passed (10 new, 13 existing).
Initial unit run detected single-shard partial-set acceptance; fixed before
passing re-run. All four actual bounded header reads passed; both complete
inventories independently balanced to the packed tensor total. GPU execution,
loader effective allocation, numerical model parity, physical K80 fit,
actual x1 traffic and timings remain BLOCKED / NOT RUN.
