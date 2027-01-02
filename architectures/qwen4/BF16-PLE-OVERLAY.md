# Qwen4 Q6 + independent BF16 PLE overlay

Draft/HOLD. Source-only inspection and CPU qualification. No model payload
download, allocation, conversion or inference, and no owner machine access.

## Recommended route: replace the tensor at load, not the file

The exact pinned Xylolabs revision 32a098ccfab6b92702735d15dc71ecc591d2ff68
already supplies a standalone BF16 PLE GGUF. Its declared tensor is
`per_layer_token_embd.weight`, [128,160003584] GGML dimensions, BF16
(type 30), relative offset 0; payload begins at byte 2880 and is
40,960,917,504 bytes. Exact publisher file size **40,960,920,384** bytes,
SHA256 pointer c1bbc30da49c81f30d1c266d63031d73c900b11f23b8d982e24d82d1835cecfe.
This pointer identifies the expected bytes, not a locally verified full hash.

The Q6 backbone embeds the same shape but Q8_0 (21,760,487,424 bytes).
All ten selected PLE metadata items match exactly between the base Q6 shard
and BF16 extra: layer [1] zero-based, ngram size, heads, convolution kernel,
EOS/image IDs, width, 3 uint64 hash multipliers, 16 offsets, 16 vocab sizes.
A companion published Q8_0 overlay has the same tensor name, dimensions,
type and size as the embedded Q8_0 (but its contents are not proven equal);
data begins at byte 256. It carries only general metadata, so the backbone
hash arrays remain authoritative. This optional Q8 overlay is a distinct
control, not necessary for the first comparison.

At pinned llama.cpp source
[74e7f44650e264c311e777cd894e24f9847dc050](https://github.com/ggml-org/llama.cpp/tree/74e7f44650e264c311e777cd894e24f9847dc050),
`common/arg.cpp` defines `--ple` as an alias for `--shard`.
`src/llama-model-loader.cpp` explicitly permits a standalone GGUF containing
exactly that one tensor to override the model's existing tensor, logs the
override, subtracts the old bytes, inserts the new tensor, and rejects
overrides of other extras. It derives the numbered backbone files from
the first split and appends the extra; no rewriting required. Both Q6
numbered files hold many tensors, so do **not** remove either. Source
inspection does not establish the owner's actual executable supports this
option, compatible BF16 GET_ROWS or correct placement.

Example command *shape only* (not execution authorization):
baseline `<qualified binary> -m <Q6-first-shard> <matched common args>`;
comparison `<qualified binary> -m <Q6-first-shard> --ple <BF16-overlay> <matched common args>`.
For CPU-only qualification use the same CPU device policy on each. For future
mixed GPU placement, require source/binary support for anchored
`--override-tensor ^per_layer_token_embd\\.weight$=CPU`, effective dispatch
evidence, correct alias and no fallback. Do not infer native BF16 Kepler
arithmetic; the lookup and conversion should remain on host.

## Official checkpoint source layout

The official Qwen/Qwen4-35B-A3B pinned revision
e45bb9529f2e6c3f4c2c91984926a3e1619f296d model.safetensors.index.json and
exact safetensors headers show **128** tensor parts numbered 0–127,
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_<i>.weight`.
Every part is BF16 [1250028,128] (PyTorch order), totaling 160003584 rows and
40,960,917,504 bytes. The 128 parts are spread across checkpoint files
model-00001 through model-00011-of-00033.safetensors. Three separate int64
constant tensors (3,16,16 elements) reside in shard 33. No tensor data
was read, so official raw hash-array values or exact payload equivalence
to published GGUF cannot be proven.

Pinned `conversion/qwen4exp.py` sorts shards by numeric suffix, not lexical
order, concatenates rows, requires consistent row dimensions and emits
GGUF PER_LAYER_TOKEN_EMBD. Its FP8 pathway may preserve FP8 and an extra
scale or fold a scalar scale into float32; the observed official PLE chunks
are BF16, and the index contains no PLE weight_scale tensor. In the BF16
case no quant-to-BF16 recovery is needed (expanding embedded Q8 does not
restore lost precision). If an independent conversion is ever genuinely
required, use the official numeric-order BF16 rows and source-bound hash
metadata, stream bounded row-aligned chunks to a new partial output on a
separate volume, validate layout and full SHA256 before atomic publish.
Do not casually fetch all 11 checkpoint files or materialize a 40GB
array just to get the PLE already offered by the publisher.

## Resource plan before future owner-approved test

| Quantity | Bytes |
|---|---:|
| Original Q6 both files retained | 52,678,427,392 |
| Additional BF16 overlay file | 40,960,920,384 |
| Together retained files | 93,639,347,776 |
| Effective packed tensor payload with BF16 instead of Q8_0 | 71,867,850,240 |
| Difference in effective PLE payload | 19,200,430,080 |

Effective payload is ~66.93 GiB, not allocator/RSS estimate; includes optional
MTP tensor bytes. The original Q6 file remains unchanged. No rebuilt 72GB
model output, temporary combined archive, or duplicate bake is necessary.
Choose an adequately free persistent volume for the 40.96GB extra, leave
headroom for partial download and build caches, validate publisher hash
after completion; avoid loading BF16 PLE on top of Q8/Q6 runs, avoid copying
this 38.15GiB table into a 32GiB RAM disk. Verify sufficient *available*
RAM and paging before a single short CPU inference. Mmap may map both
files without loading both full tensors, but actual memory and fallbacks
must be measured. K80 x1 host transfer should involve only selected PLE
row/intermediate data; 16 BF16 packed rows = 4096 logical storage bytes
before cache; 8192 if FP32 gathered, no full table transfer implied.

## Matched A/B admission

1. Verify complete local Q6 and BF16 external file hashes against pointers,
   exact runtime build and help; run header-only preflight explicitly.
2. Stop concurrent large model jobs before baseline; use same fixed public
   prompts/token IDs, seed/greedy decoding, 512/1024/2048 context, batch,
   thread/core allocation, cache dtype, sampler, generation cap <=64 tokens,
   no MTP/vision. Record warm/cold explicitly.
3. Baseline embedded Q8_0; comparison external BF16 using same Q6 unchanged.
   Require actual log `tensor 'per_layer_token_embd.weight' overridden by`
   and effective tensor dtype/shape/backend evidence, not just successful
   argument parsing. A/B unknown if backend silently ignores override.
4. Compare prompt tokens, greedy output and logits if exposed, completion
   quality for same CyberSand material/map prompts, RSS/working set and
   page faults, prefill/decode throughput. Repeat same windows serially.
   Optional external Q8 control may characterize loader/placement if
   embedded and external packed table payload equality independently proven.
5. Report actual quality or speed changes with evidence, never assume a
   BF16 PLE improves results or that Q6+BF16 is globally a 16-bit model.

## Source controls

`python architectures/qwen4/ple_overlay.py Q6-FIRST Q6-SECOND BF16-PLE`
is strictly metadata-only. It checks pinned filenames, sizes, complete split
coverage, 912 unique tensors, exact standalone PLE geometry/type, data extent,
 and matching hash-array metadata, and reports intended publisher hashes
without reading/verifying payload. It does not launch a runtime. Refusals
include wrong type/name/dimensions, extra tensor, numbered extra, trailing
bytes, missing PLE, or metadata mismatch.

34 Python CPU controls passed (11 new). Actual public GGUF header extents
verified via HTTP206 and exact file sizes; official safetensors headers were
read in two exact ranges (first eight bytes, then declared JSON extent).
Source-bound metadata evidence stored separately. Hardware, runtime binary,
full payload identity, real model numerical/quality A/B and effective memory
remain BLOCKED/NOT RUN until qualified separately.
