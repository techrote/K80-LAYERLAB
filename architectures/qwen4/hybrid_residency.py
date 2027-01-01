"""Host-only stage/cold-expert contract for both Qwen families.

This does not launch CUDA, parse model payloads or assert physical fit.
Caller supplies actual tensor inventory or explicitly synthetic bytes.
All experts have exactly one host backing copy; a GPU holds only experts
of its own contiguous stage. Misses compute on host, never stream weights
in the decode inner loop. PLE is host-backed, not part of expert cache.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

U64_MAX = (1 << 64) - 1
GiB = 1 << 30


def integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= U64_MAX:
        raise ValueError(f"{label}: expected integer in [{minimum}, 2^64-1]")
    return value


def total(values, label="byte sum"):
    return integer(sum(integer(value, label) for value in values), label)


def product(*values):
    result = 1
    for value in values:
        result = integer(result * integer(value, "byte factor"), "byte product")
    return result


@dataclass(frozen=True)
class Shape:
    publisher: str
    config_revision: str
    config_url: str
    hf_model_type: str
    layers: int
    hidden: int
    streams: int
    expert_count: int
    top_k: int
    expert_width: int
    shared_expert_width: int
    attention_period: int
    query_heads: int
    kv_heads: int
    head_dim: int
    indexer_kv_heads: int
    indexer_dim: int
    indexer_block: int
    indexer_budget: int
    linear_key_heads: int
    linear_value_heads: int
    linear_key_dim: int
    linear_value_dim: int
    linear_conv_kernel: int
    ple_layer: int
    ple_width: int
    ple_rows_per_token: int
    max_context: int

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if name not in ("publisher", "config_revision", "config_url", "hf_model_type"):
                integer(value, name, 0 if name == "ple_layer" else 1)
        if len(self.config_revision) != 40 or any(c not in "0123456789abcdef" for c in self.config_revision):
            raise ValueError("config identity must be a full commit")
        if self.layers % self.attention_period or self.top_k > self.expert_count:
            raise ValueError("layer period or expert routing incompatible")
        if self.ple_layer >= self.layers or self.ple_width % self.ple_rows_per_token:
            raise ValueError("PLE shape incompatible")
        if self.linear_conv_kernel < 2:
            raise ValueError("convolution kernel must be at least 2")

    def sparse(self, layer):
        integer(layer, "layer")
        if layer >= self.layers:
            raise ValueError("layer out of range")
        return (layer + 1) % self.attention_period == 0


def shape_identity(shape):
    return {"publisher":shape.publisher,"config_revision":shape.config_revision,"layers":shape.layers,
            "hidden":shape.hidden,"streams":shape.streams,"top_k":shape.top_k,"expert_count":shape.expert_count}


def load_shape(family):
    directory = Path(__file__).resolve().parent
    if family == "qwen4":
        file = directory / "model-shape.json"
    elif family == "flash-next":
        file = directory.parent / "qwen3.8-next" / "model-shape.json"
    else:
        raise ValueError("unknown model family")
    return Shape(**json.loads(file.read_text(encoding="utf-8")))


def state_floor(shape, layer, context, sequences, kv_bytes=2, index_bytes=4, recurrence_bytes=4):
    """Unpadded modelled bytes, NOT an allocator estimate.

    Sparse layers allocate a raw and a pooled indexer slot in every cache row,
    not only one pooled slot per complete group, plus ordinary K/V;
    linear layers retain matrix recurrence and convolution history. Actual
    backend buffers, PLE history, allocator padding and scratch are extra.
    """
    integer(context, "context", 1)
    integer(sequences, "sequences", 1)
    for value in (kv_bytes, index_bytes, recurrence_bytes):
        integer(value, "state dtype bytes", 1)
    if context > shape.max_context:
        raise ValueError("context exceeds publisher configuration")
    if shape.sparse(layer):
        ordinary = product(sequences, context, 2, shape.kv_heads, shape.head_dim, kv_bytes)
        # qwen4exp sets indexer_kpool_row=2 (raw | pooled); the cache
        # constructor doubles key width for *every* allocated cell. Only
        # representative pooled slots are read, but all slots take storage.
        # index_bytes remains caller-specified illustrative bytes/element.
        indexer = product(sequences, context, 2, shape.indexer_kv_heads, shape.indexer_dim, index_bytes)
        return total((ordinary, indexer)), 0
    matrix = product(sequences, shape.linear_value_heads, shape.linear_key_dim, shape.linear_value_dim, recurrence_bytes)
    channels = 2 * shape.linear_key_heads * shape.linear_key_dim + shape.linear_value_heads * shape.linear_value_dim
    conv = product(sequences, shape.linear_conv_kernel - 1, channels, recurrence_bytes)
    return 0, total((matrix, conv))


@dataclass(frozen=True)
class LayerInventory:
    dense_bytes: int
    max_dense_tensor: int
    expert_bytes: tuple[int, ...]  # one allocation unit per GPU expert
    extra_state_bytes: int
    workspace_bytes: int

    def validate(self, shape):
        integer(self.dense_bytes, "dense bytes", 1)
        integer(self.max_dense_tensor, "max dense tensor", 1)
        integer(self.extra_state_bytes, "extra state")
        integer(self.workspace_bytes, "workspace")
        if self.max_dense_tensor > self.dense_bytes or len(self.expert_bytes) != shape.expert_count:
            raise ValueError("layer tensor inventory incompatible")
        for n in self.expert_bytes:
            integer(n, "expert bytes", 1)


@dataclass(frozen=True)
class Device:
    alias: str
    budget: int
    max_allocation: int
    reserve: int

    def validate(self):
        if not isinstance(self.alias, str) or not self.alias or self.alias == "host":
            raise ValueError("invalid device alias")
        integer(self.budget, "device budget", 1)
        integer(self.max_allocation, "device allocation limit", 1)
        integer(self.reserve, "device reserve")
        if self.max_allocation > self.budget or self.reserve >= self.budget:
            raise ValueError("invalid allocation limit/reserve")


def plan_stages(shape: Shape, layers: Sequence[LayerInventory], devices: Sequence[Device],
                cuts: Sequence[int], host_budget: int, host_ple_bytes: int, host_reserve: int,
                host_workspace: int, embedding_bytes: int, output_bytes: int, context: int,
                sequences: int, priority: Mapping[tuple[int, int], int] | None = None):
    """Conservative explicit stage planner; no hidden GPU↔GPU copies or weight misses.

    Expert admission is deterministic descending priority per byte, then score,
    then layer/ID; priority is historical count, not model router weights.
    Zero-priority experts are left CPU-resident. One stage per device, exact
    stage order supplied by Fabric. Largest unit and byte budget both enforced.
    State is a floor plus caller-supplied extra state. Result is never admission.
    """
    if len(layers) != shape.layers or not devices or len(cuts) != len(devices) + 1:
        raise ValueError("missing layers, cuts or devices")
    if cuts[0] != 0 or cuts[-1] != shape.layers or any(type(c) is not int for c in cuts) or any(a >= b for a,b in zip(cuts,cuts[1:])):
        raise ValueError("cuts must be contiguous nonempty coverage")
    if len({d.alias for d in devices}) != len(devices):
        raise ValueError("duplicate device alias")
    for layer in layers:
        layer.validate(shape)
    for d in devices:
        d.validate()
    for value, label in ((host_budget, "host budget"), (host_ple_bytes, "host PLE"),
                         (host_reserve,"host reserve"),(host_workspace,"host workspace"),
                         (embedding_bytes,"embedding"),(output_bytes,"output")):
        integer(value,label,1 if label in ("host budget","host PLE","embedding","output") else 0)
    priority = {} if priority is None else priority
    for (i,e), score in priority.items():
        if not 0 <= integer(i, "priority layer") < shape.layers or not 0 <= integer(e, "priority expert") < shape.expert_count:
            raise ValueError("priority out of range")
        integer(score, "priority count")
    expert_arena = total(total(l.expert_bytes) for l in layers)
    host_required = total((expert_arena, host_ple_bytes, host_reserve, host_workspace))
    host = {"expert_backing_bytes": expert_arena, "ple_bytes": host_ple_bytes,
            "workspace_bytes": host_workspace, "reserve_bytes": host_reserve,
            "required_bytes": host_required, "budget_bytes": host_budget}
    if host_required > host_budget:
        return {"status": "NO_FIT", "reason": "host capacity", "host": host, "devices": []}
    results = []
    for d, start, end in zip(devices,cuts,cuts[1:]):
        owned = layers[start:end]
        cache = [state_floor(shape,i,context,sequences) for i in range(start,end)]
        dense = total(l.dense_bytes for l in owned)
        kv = total(c[0] for c in cache)
        recurrent = total(c[1] for c in cache)
        extra = total(l.extra_state_bytes for l in owned)
        scratch = max(l.workspace_bytes for l in owned)
        embedding = embedding_bytes if start == 0 else 0
        output = output_bytes if end == shape.layers else 0
        # Conservative whole buffer limits for grouped KV/recurrent/etc:
        # driver/backend may split these, but this planner does not assume that.
        mandatory = total((dense, kv, recurrent, extra, scratch, embedding, output, d.reserve))
        max_unit = max([kv,recurrent,extra,scratch,embedding,output]+[l.max_dense_tensor for l in owned])
        if mandatory > d.budget or max_unit > d.max_allocation:
            return {"status": "NO_FIT", "reason": f"mandatory stage {d.alias}", "host": host, "devices": []}
        # Fractions preserve exact priority/byte ordering without FP rounding.
        from fractions import Fraction
        candidates = [(i,e,layers[i].expert_bytes[e],score)
                      for (i,e),score in priority.items() if start <= i < end and score]
        candidates.sort(key=lambda c: (-Fraction(c[3],c[2]),-c[3],c[0],c[1]))
        hot, hot_bytes = [], 0
        for i,e,size,score in candidates:
            if size <= d.max_allocation and size <= d.budget - mandatory - hot_bytes:
                hot.append([i,e])
                hot_bytes += size
        results.append({"id":d.alias,"start":start,"end":end,"dense_bytes":dense,
                        "kv_floor_bytes":kv,"recurrent_floor_bytes":recurrent,"extra_state_bytes":extra,
                        "workspace_bytes":scratch,"embedding_bytes":embedding,"output_bytes":output,
                        "reserve_bytes":d.reserve,"hot_expert_bytes":hot_bytes,"hot":hot,
                        "required_bytes":mandatory+hot_bytes,"budget_bytes":d.budget})
    return {"status":"FIT_ESTIMATE","reason":"caller inventory and unpadded state estimate only",
            "host":host,"devices":results,"shape":shape_identity(shape),"weights_streamed_per_decode_token":0,
            "physical":"NOT RUN","observed_wire_bytes":None}


def validate_dispatch_plan(shape, plan):
    """Validate stage-map structure before using a serialized plan.
    
    This is still not model, tensor, runtime or physical admission.
    """
    if plan.get("status") != "FIT_ESTIMATE" or plan.get("shape") != shape_identity(shape):
        raise ValueError("plan shape/placement mismatch")
    end=0
    aliases=set()
    for stage in plan["devices"]:
        start, stop=stage["start"], stage["end"]
        if type(start) is not int or type(stop) is not int or start!=end or not start<stop<=shape.layers:
            raise ValueError("stage coverage invalid")
        end=stop
        alias=stage["id"]
        if not isinstance(alias,str) or not alias or alias=="host" or alias in aliases:
            raise ValueError("invalid stage alias")
        aliases.add(alias)
        seen=set()
        for pair in stage["hot"]:
            if not isinstance(pair,list) or len(pair)!=2:
                raise ValueError("hot expert entry invalid")
            i,e=pair
            if not start<=integer(i,"hot layer")<stop or not 0<=integer(e,"hot expert")<shape.expert_count or (i,e) in seen:
                raise ValueError("hot expert ownership invalid")
            seen.add((i,e))
        if integer(stage["required_bytes"],"stage required")>integer(stage["budget_bytes"],"stage budget",1):
            raise ValueError("stage exceeds budget")
    if end!=shape.layers:
        raise ValueError("incomplete stage coverage")


def dispatch_window(shape: Shape, plan, layer, selected, *, activation_bytes=4):
    """Return per-token local and host expert IDs; preserve original router order.

    One activation vector to CPU and one partial output back per cold token.
    No weight traffic; no peer helper or MTP. Amounts are logical payloads,
    not observed wire/copy counters. Router weights stay attached to IDs.
    """
    validate_dispatch_plan(shape,plan)
    integer(layer,"layer")
    integer(activation_bytes,"activation dtype",1)
    if layer >= shape.layers or not selected:
        raise ValueError("layer/window invalid")
    stages=[d for d in plan["devices"] if d["start"] <= layer < d["end"]]
    if len(stages) != 1:
        raise ValueError("stage coverage invalid")
    stage=stages[0]
    hot={e for i,e in stage["hot"] if i==layer}
    rows=[]
    transfer=0
    for row in selected:
        if len(row)!=shape.top_k or len(set(row))!=len(row):
            raise ValueError("router count/duplicates")
        for e in row:
            if integer(e,"expert ID")>=shape.expert_count:
                raise ValueError("expert ID out of range")
        local=[e for e in row if e in hot]
        cold=[e for e in row if e not in hot]
        transfer+=bool(cold)
        rows.append({"original_order":list(row),"gpu_experts":local,"cpu_experts":cold})
    per_vector=product(shape.hidden,activation_bytes)
    each_direction=product(transfer,per_vector)
    return {"stage":stage["id"],"tokens":rows,"cpu_activation_logical_bytes":each_direction,
            "cpu_partial_logical_bytes":each_direction,
            "weight_logical_bytes":0,"observed_wire_bytes":None,"observed_copy_count":None}


def stage_transfer(shape: Shape, plan, tokens, activation_bytes=4):
    """Model full four-stream crossing and default explicit host staging legs."""
    validate_dispatch_plan(shape,plan)
    integer(tokens,"tokens",1)
    integer(activation_bytes,"activation bytes",1)
    per=product(tokens,shape.hidden,shape.streams,activation_bytes)
    edges=[]
    for a,b in zip(plan["devices"],plan["devices"][1:]):
        edges.append({"source":a["id"],"destination":b["id"],"logical_bytes":per,
                      "legs":[{"source":a["id"],"destination":"host","bytes":per},
                              {"source":"host","destination":b["id"],"bytes":per}]})
    return {"scope":"modelled host-staged","edges":edges,
            "logical_bytes":product(len(edges),per),"leg_payload_bytes":product(2,len(edges),per),
            "observed_wire_bytes":None,"observed_copy_count":None}


def reference_partials(route, weights, outputs):
    """Reduced numerical witness for independent backend partial aggregation.

    'outputs' maps each selected expert ID to its toy output vector. Router
    weights supplied by caller are used unchanged, not normalized per backend.
    This is not actual expert GEMV, model router or GPU implementation.
    """
    import math
    ids=route["original_order"]
    if set(route["gpu_experts"]) & set(route["cpu_experts"]) or sorted(route["gpu_experts"]+route["cpu_experts"]) != sorted(ids):
        raise ValueError("route partition invalid")
    if set(outputs)!=set(ids) or len(weights)!=len(ids) or len(ids)!=len(set(ids)) or not ids:
        raise ValueError("expert output/weight inventory mismatch")
    width=len(outputs[ids[0]])
    if not width or any(len(v)!=width for v in outputs.values()):
        raise ValueError("expert output width")
    if any(not math.isfinite(v) or v<0 for v in weights) or any(not math.isfinite(v) for row in outputs.values() for v in row):
        raise ValueError("nonfinite expert values")
    by_id=dict(zip(ids,weights))
    def partial(group):
        return [math.fsum(by_id[e]*outputs[e][i] for e in group) for i in range(width)]
    gpu=partial(route["gpu_experts"])
    cpu=partial(route["cpu_experts"])
    return gpu,cpu,[a+b for a,b in zip(gpu,cpu)]


def synthetic_inventory(shape: Shape, dense_bytes=140_000_000, quant="Q4_0"):
    """Illustrative tensor byte counts using actual dimensions, fictional format.

    Q4_0 assumes 18 bytes per 32 elements independently packed for each of
    three matrices (gate, up, down). Actual selected model GGUF mix differs.
    """
    if quant != "Q4_0" or shape.hidden % 32 or shape.expert_width % 32:
        raise ValueError("fixture supports row-aligned Q4_0 only")
    expert = product(3,shape.hidden,shape.expert_width) // 32 * 18
    return [LayerInventory(dense_bytes,dense_bytes//2,(expert,)*shape.expert_count,
                           256*1024 if i==shape.ple_layer else 0,128*1024**2)
            for i in range(shape.layers)]


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description="Synthetic Qwen resident-expert stage fixture (never launches hardware)")
    p.add_argument("family",choices=("qwen4","flash-next"))
    p.add_argument("--devices",type=int,choices=(1,2,4,6),default=2)
    p.add_argument("--context",type=int,default=2048)
    args=p.parse_args()
    shape=load_shape(args.family)
    layers=synthetic_inventory(shape)
    ds=[Device("gpu"+str(i),10*GiB,2*GiB,512*1024**2) for i in range(args.devices)]
    cuts=[i*shape.layers//args.devices for i in range(args.devices+1)]
    hot={(i,e):shape.expert_count-e for i in range(shape.layers) for e in range(shape.expert_count)}
    plan=plan_stages(shape,layers,ds,cuts,110*GiB,
                     28_800_000_000 if args.family=="flash-next" else 11_520_000_000,
                     8*GiB,2*GiB,600_000_000,600_000_000,args.context,1,hot)
    print(json.dumps({"scope":"synthetic ordered stages, fictional Q4_0/dense/table bytes",
                      "family":args.family,"shape":shape.__dict__,
                      "plan":plan,
                      "handoff":stage_transfer(shape,plan,1) if plan["status"]=="FIT_ESTIMATE" else None},indent=2))
