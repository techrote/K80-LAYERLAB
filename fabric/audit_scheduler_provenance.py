#!/usr/bin/env python3
"""Pinned source-only audit: no tensor/model/driver/runtime access.

Reads exactly these source files and the previously approved tiny runner text.
No git subprocess, model loading, network or output execution.
"""
from pathlib import Path
import argparse, hashlib, json

FILES = {
 "src/llama-context.cpp": "e97f7509d7731fa14c14b05b871b239098d7985a",
 "src/llama-context.h": "28e2f7817b0e7ec9006eaa1b67375b66635ad0c6",
 "src/llama-graph.cpp": "164a40803869ac58d0afe19456b2ab0ff30d6a20",
 "src/llama-graph.h": "754e74e76cb9698104418828897bfad9c8ec3862",
 "src/llama-model.cpp": "2ad84fe1ab41bde73bcc38e79f366f026dc274b9",
 "common/common.h": "274c3a8f53c7ff159137a0f763f7b8e1589f8f58",
 "common/common.cpp": "80a6e0fc471787a08470be1045e9538be12966dd",
 "ggml/src/ggml-backend.cpp": "2e7e0ed7fa1693d53bedcc05b08843181b8454ee",
 "ggml/src/ggml-impl.h": "9a04f64b16ce656c4dee288e4f278636e59328da",
 "ggml/src/ggml.c": "9ff564a2c5e14c463d139f6b855a6cb6aebe2f6d",
}
RUNNER_SHA = "47c9c40e41f055fed1f4fc6c633222a7d88f0d2c731b6c3376901cd2d5167429"

# Bounded ranges on the exact pinned revision. Fail closed if a source changes
# even if a superficially similar anchor survives.
ANCHORS = [
 ("default-f32","common/common.h",625,635,"act_type     = GGML_TYPE_F32"),
 ("cli-to-context","common/common.cpp",2440,2455,"cparams.type_act = params.act_type"),
 ("context-type-request","src/llama-context.cpp",416,425,"cparams.act_type_req = params.type_act"),
 ("f32-first","src/llama-context.cpp",875,883,"cparams.act_type = GGML_TYPE_F32"),
 ("requested-f32-returns","src/llama-context.cpp",875,883,"if (cparams.act_type_req == GGML_TYPE_F32)"),
 ("bf16-eval-callback-refusal","src/llama-context.cpp",888,901,"else if (cparams.cb_eval)"),
 ("bf16-cpu-layer-refusal","src/llama-context.cpp",902,910,"ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU"),
 ("cpu-placement","src/llama-model.cpp",1976,1986,"return {cpu_dev, &pimpl->cpu_buft_list}"),
 ("gpu-layer-count","src/llama-model.cpp",1976,1980,"std::min(n_gpu_layers, n_layer_all + 1)"),
 ("reuse-guard","src/llama-context.cpp",2385,2397,"ggml_backend_sched_can_reuse(sched.get())"),
 ("build-before-split","src/llama-context.cpp",2400,2410,"gf = model.build_graph(gparams)"),
 ("allocate-after-graph-build","src/llama-context.cpp",2413,2426,"ggml_backend_sched_alloc_graph(sched.get(), gf)"),
 ("allocation-failure-invalidates-borrow","src/llama-context.cpp",2418,2426,"moe_cache->borrow_invalidate()"),
 ("model-input-setting","src/llama-context.cpp",2430,2444,"res->set_inputs(&ubatch)"),
 ("metadata-owner-reset","src/llama-graph.cpp",1665,1683,"ctx_compute.reset(ggml_init(params))"),
 ("metadata-buffer-reuse","src/llama-graph.cpp",1660,1672,"if (meta_size != buf_compute_meta_size)"),
 ("scheduler-copy-ordinal","ggml/src/ggml-backend.cpp",2700,2710,"sched->cur_copy = sched->next_copy"),
 ("graph-uid-assignment","ggml/src/ggml-backend.cpp",1535,1557,"graph->uid = ggml_graph_next_uid()"),
 ("split-original-copy-mapping","ggml/src/ggml-backend.cpp",1889,1910,"split->inputs[n_inputs] = { src, tensor_id_copy"),
 ("rewrite-original-source","ggml/src/ggml-backend.cpp",1897,1911,"node->src[j] = tensor_id_copy"),
 ("split-graph-view","ggml/src/ggml-backend.cpp",2004,2012,"split->graph = ggml_graph_view"),
 ("split-optimizer","ggml/src/ggml-backend.cpp",2004,2012,"ggml_backend_graph_optimize("),
 ("slice-no-leafs","ggml/src/ggml.c",7825,7841,"/*.n_leafs"),
 ("slice-no-uid","ggml/src/ggml.c",7825,7841,".uid              =*/ 0"),
 ("copy-slot-resolution","ggml/src/ggml-backend.cpp",1301,1316,"return tensor_copy(split->inputs[i].tensor, split->backend_id, sched->cur_copy)"),
 ("weight-copy-call","ggml/src/ggml-backend.cpp",2292,2300,"sched->callback_copy(split_backend, input, input_cpy, &split->graph"),
 ("copy-wait","ggml/src/ggml-backend.cpp",2286,2295,"ggml_backend_event_wait(split_backend"),
 ("allocator-reuse","ggml/src/ggml-backend.cpp",2693,2699,"ggml_gallocr_can_reuse(sched->galloc)"),
 ("scheduler-reset-copy-table","ggml/src/ggml-backend.cpp",2627,2640,"memset(sched->hv_tensor_copies"),
 ("reset-expert-cache-per-graph","src/llama-context.cpp",4028,4040,"copy_experts.reset()"),
 ("context-local-cache-reset","src/llama-context.h",464,475,"            ids = nullptr;"),
 ("copy-first-node-guard","src/llama-context.cpp",4062,4074,"node->src[0] != dst"),
 ("multi-copy-refusal","src/llama-context.cpp",4070,4080,"ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1"),
 ("id-read-native","src/llama-context.cpp",4084,4094,"ggml_backend_tensor_get_async(backend, ids"),
 ("id-stride","src/llama-context.cpp",4090,4100,"i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)"),
 ("id-used-set","src/llama-context.cpp",4090,4100,"st.used[id] = true"),
 ("selected-expert-byte-copy","src/llama-context.cpp",4126,4143,"(const uint8_t *) src->data + offset"),
 ("callback-changes-graph-slices","ggml/src/ggml-backend.cpp",2436,2446,"ggml_graph_view(&split->graph, j0, j1 + 1)"),
 ("callback-forces-synchronization","ggml/src/ggml-backend.cpp",2445,2455,"ggml_backend_synchronize(split_backend)"),
]

def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()

def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

def require(ok, msg):
    if not ok:
        raise SystemExit("REFUSED: " + msg)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("source_root", type=Path)
    ap.add_argument("retained_runner", type=Path)
    args=ap.parse_args()
    files={}
    texts={}
    for name,expected in FILES.items():
        data=(args.source_root / name).read_bytes()
        lf=data.replace(b"\r\n", b"\n")
        require(git_blob(lf)==expected, f"source changed: {name}")
        texts[name]=lf.decode("utf-8").splitlines()
        files[name]={"git_blob":expected,"raw_sha256":hash_bytes(data)}
    rows=[]
    for label,name,lo,hi,part in ANCHORS:
        hits=[i+1 for i in range(lo-1,hi) if part in texts[name][i]]
        require(len(hits)==1, f"anchor {label}: {hits}")
        rows.append({"label":label,"source":name,"line":hits[0]})
    runner=args.retained_runner.read_bytes()
    require(hash_bytes(runner)==RUNNER_SHA,"retained runner changed")
    line=next((line for line in runner.decode("utf-8").splitlines() if line.startswith("cmd=[")), "")
    require('"-ngl","0"' in line and '"--no-warmup"' in line and "--act-type" not in line,
            "actual source-bound runner arguments changed")
    print(json.dumps({"source_commit":"2dfe4b4aae1dbb0a23d72d780fe470e8ea7968ee",
        "scope":"actual pinned source audit only; no graph/tensor/model execution",
        "files":files,"anchors":rows,
        "runner":{"sha256":RUNNER_SHA,"n_gpu_layers":0,"explicit_act_type":False,"warmup":False},
        "source_inferred_act_type":"F32 for exactly retained runner, runtime operands still unobserved",
        "status":"HOLD: full pre-split ownership plus post-split copy/consumer correlation and actual CPU numerical transaction still required"},
        indent=2))
if __name__=="__main__":
    main()
