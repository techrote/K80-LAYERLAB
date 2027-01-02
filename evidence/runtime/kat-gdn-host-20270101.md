# KAT qwen35moe recurrent attention: host reference checkpoint

Runtime draft #7, base dccdb611e8cfa941337523d14b349a5837041c8a.
**PASS: synthetic CPU post-projection recurrent attention; Draft/HOLD overall.**

## Source and fit identity

Read exact pinned upstream llama.cpp revision
74e7f44650e264c311e777cd894e24f9847dc050, specifically:

| Path | Git blob |
|---|---|
| src/models/qwen35moe.cpp | cf6dd9e747219ec86e11f791092eb65dc94ec8c2 |
| src/models/delta-net-base.cpp | 4ea6fb757d90f1e78882fd4a2d170dab35d84a8a |
| src/models/models.h | ebb1f2113fca9a55446379313558f570990b31b7 |
| ggml/src/ggml-cpu/ops.cpp | d960e94c47f35158e9ce823a16446600c35ad986 |

Their graph and scalar semantics, not upstream implementation bytes, define
this separately written bounded reference. Fabric #6's actual verified KAT
header receipt at c097c76067b1d73c495f441645ec17b365c9dca2 (file
evidence/fabric/KAT-DUAL-20270101.md, blob
2491c246675beb81ab76164450288bf2560f042c) established qwen35moe dimensions for
a recurrent block: 128 head width, 16 query/key and 32 value heads, 4-tap
depthwise causal convolution. Q and K each 2048, V 4096, total 8192 mixed
channels. One sequence's persistent convolution history and recurrent
matrix consume (3*8192 + 32*128*128)*4 = 2,195,456 bytes in F32. This
does not include allocator padding, temporary copies, activation/projected
vectors, graph workspace or replay. No model file opened during this
checkpoint. Actual epsilon must be supplied by authenticated model metadata;
1e-5 used in the synthetic full-dimension test is not a claim about KAT's
model-specific epsilon.

## Host seam

Input is one token's already-computed QKV mixed projection, z gate
projection, alpha/beta projections; input weights are the channel-major
convolution taps, dt bias, transformed nonpositive A, and per-head RMS
norm. No loader, packed GEMV invocation, graph scheduler or output
projection is hidden in this API. Input and weights must have exact extents.
One GdnSequence instance owns one recurrent layer for one sequence;
do not share state across layers or logical requests.

The original arithmetic implements causal history window, depthwise
convolution and SiLU; Q/K L2 normalization sqrt(sum(x^2)+eps);
g=A*softplus(alpha+dt), decay=exp(g), beta=sigmoid(beta_projection).
The correct recurrent key/query index is value_head modulo key_heads
(as opposed to softmax grouped-query attention's contiguous head quotient).
With mathematical state S[key][value], the step decays S, computes
delta=beta*(v-S^T*k), updates S+=k*delta^T, and computes
S^T*q/sqrt(head_dim). Store transposed [value head][value coordinate][key
coordinate] matching the pinned ggml contiguous cache. Apply per-head RMS
scale and elementwise SiLU(z) to produce the vector for resident output
projection. FP32 reference with no contraction; not bitwise ggml equivalence.
Exp/softplus/sigmoid are stable over the supported finite range, and
nonfinite intermediate values refuse rather than commit a numerically
invalid cache.

Append and batch prefill commit only after validation of the entire requested
step/batch; refusal keeps state, token count and output unchanged. Reset and
independent sequences are explicit. Prefill is sequential reference, not
optimized chunk execution; the batch candidate copies state and accumulates
outputs solely as a host correctness witness. This strict bounded API accepts
head width 1..128, up to 32 heads, 1..4 convolution taps, positive finite eps,
and context 1..262144. This is intentionally narrow; other architectures,
MTP, replay/rollback snapshots, KDA vector gates and extraordinary dimensions
are not supported. Context is a capacity/refusal counter, not an implemented
long-context benchmark. No implicit cache reallocation or shared sequence.

## Actual qualification

Cloud, GCC 14.2.0 (Debian 14.2.0-19), CPU-only. From repository root:

    g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off \
        runtime/kepler/test_kat_gdn.cpp -o /tmp/kat-gdn-test
    /tmp/kat-gdn-test
    g++ -std=c++17 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all \
        -Wall -Wextra -Werror -ffp-contract=off \
        runtime/kepler/test_kat_gdn.cpp -o /tmp/kat-gdn-ubsan
    /tmp/kat-gdn-ubsan

Both compile and execution exit 0; each prints
PASS 1107172 KAT GDN CPU reference assertions.
Counts include individual output/state/history scalars, not 1.1 million
distinct independent scenarios. Independent double-precision mathematical
oracle uses chronological source history and nontransposed state, evaluated
against tiny multi-head and actual-shape two-token synthetic inputs. Also
explicit sparse basis/modulo group witness, chunk/prefill vs decode equality,
reset/replay, independent state, exact bound, malformed and nonfinite inputs,
overflow refusal, bad second token atomic rollback, wrong shape/weights and
late gated-RMS overflow without changing previously committed state/output.

Exact new source blobs used:
- runtime/kepler/kat_gdn.hpp: cbc9cf7530e9789916a1a47f0bc9eb2a5f98cb1b
- runtime/kepler/test_kat_gdn.cpp: c483c287b02635c38eedf24bdae3411867eb86e0

CMake registration added (kat_gdn_host CPU test, CUDA target unchanged);
attempted bounded CMake configure after materializing unchanged exact
dependency blobs, but cloud image had no cmake executable (127).
CMake/CTest registration therefore **NOT RUN**; direct new tests actually
executed twice. No redundant compilation or automatic physical execution.

## Dependency for next tranche

This binds the missing recurrent graph mathematical seam after the previous
packed native kernel compile proof. Next use verified projection descriptors
and exact layer ownership from Fabric to wire GEMV+F32 parameter operations,
then attention graph dispatch and separate full softmax attention/KV path.
Design device per-head work decomposition preserving explicit cache ownership
and zero repeated weight transfers. A scalar state witness is not a native
SM3.7 kernel, CUDA dispatch, actual logits/generation, real model numerical
parity, throughput, physical allocation, >200K context qualification,
multi-card/peer or PCIe x1 measurement. All remain NOT RUN/BLOCKED.
No owner machine operation, GPU, model download, driver change, paid compute,
source redistribution, shared contract revision or mainline promotion.
