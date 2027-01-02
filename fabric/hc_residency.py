"""Offline K80 single-die projection budget and observed helper receipt replay.

No model payloads, device APIs, execution/launch flags or physical fit claims.
The selected HC Q8_0 projection is the only previously qualified family.
Multiple slots are a prospective allocation/traffic experiment, not runtime code.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

GIB = 1 << 30
NOMINAL = 12 * GIB
U64 = (1 << 64) - 1
BLOCK, STRIDE = 32, 34
WEIGHT_DIMS = (8192, 260)
WEIGHT_BYTES = 2263040
PACKED_ACTIVATION_BYTES = 8704
OUTPUT_BYTES = 1040
PROVEN = "blk.0.hc_attn_down_inject.weight"
PROJECT = re.compile(r"blk\.(?:[0-9]|[1-3][0-9])\.hc_attn_down_inject\.weight$")
SHA = re.compile(r"[0-9a-f]{64}$")
MAX_RECORDS = 512

def require(cond, message):
    if not cond:
        raise ValueError(message)

def integer(n, label, minimum=0, maximum=U64):
    require(type(n) is int and minimum <= n <= maximum, f"{label}: invalid integer")
    return n

def summed(values, label):
    return integer(sum(values), label)

def digest(value, label):
    require(isinstance(value, str) and SHA.fullmatch(value), f"{label}: SHA256")
    return value

def packed_bytes(dims, dtype):
    require(dtype == "Q8_0", "only qualified Q8_0 projection storage accepted")
    require(isinstance(dims, list) and len(dims) == 2, "two-dimensional tensor required")
    cols, rows = (integer(n, "dimension", 1, 1 << 32) for n in dims)
    require(cols % BLOCK == 0, "partial Q8_0 row")
    return integer((cols // BLOCK) * STRIDE * rows, "packed bytes")

def validate(data):
    require(data.get("schema") == "hc-projection-placement-v1", "schema")
    require(data.get("scope") in ("synthetic", "caller-supplied-header-descriptors"), "scope")
    require(data.get("coverage") == "selected-projections-only", "must not imply full inventory")
    digest(data.get("metadata_sha256"), "metadata identity")
    budget = data["device"]
    usable = integer(budget["usable_bytes"], "usable budget", 1, NOMINAL)
    maximum = integer(budget["max_allocation_bytes"], "max individual allocation", 1, usable)
    reserve = integer(budget["reserve_bytes"], "reserve")
    other = integer(budget["other_resident_bytes"], "other resident")
    workspace = integer(budget["workspace_bytes"], "workspace")
    require(reserve > 0 and summed((reserve, other, workspace), "fixed bytes") < usable,
            "explicit positive reserve and fit of other allocations required")
    host = data["host"]
    host_budget = integer(host["budget_bytes"], "host budget", 1)
    cpu_model = integer(host["cpu_model_bytes"], "host model bytes")
    ple = integer(host["ple_bytes"], "host PLE bytes")
    host_other = integer(host["other_bytes"], "host other bytes")
    require(summed((cpu_model, ple, host_other), "host backing") <= host_budget, "host backing exceeds budget")
    require(isinstance(data["shards"], list) and 0 < len(data["shards"]) <= MAX_RECORDS, "bounded shards")
    shards = {}
    for s in data["shards"]:
        sid = s["id"]
        require(isinstance(sid, str) and sid and sid not in shards and "/" not in sid and "\\" not in sid, "unique opaque shard id")
        size = integer(s["file_bytes"], "shard extent", 1)
        start = integer(s["data_start"], "data start", 1, size)
        align = integer(s["alignment"], "alignment", 1, 4096)
        require(align & (align - 1) == 0 and start % align == 0, "aligned data start")
        digest(s["header_sha256"], "header identity")
        shards[sid] = (size, start, align)
    require(isinstance(data["tensors"], list) and 0 < len(data["tensors"]) <= MAX_RECORDS, "bounded tensor set")
    tensors = {}
    extents = {sid: [] for sid in shards}
    for t in data["tensors"]:
        name = t["name"]
        require(isinstance(name, str) and PROJECT.fullmatch(name) and name not in tensors, "unique projection tensor identity")
        count = packed_bytes(t["dimensions"], t["dtype"])
        require(tuple(t["dimensions"]) == WEIGHT_DIMS, "shape outside qualified HC projection")
        require(integer(t["bytes"], "declared tensor bytes", 1) == count, "packed byte mismatch")
        sid = t["shard"]
        require(sid in shards, "unknown shard")
        size, start, align = shards[sid]
        offset = integer(t["offset"], "relative tensor offset")
        require(offset % align == 0, "unaligned tensor offset")
        begin = summed((start, offset), "absolute offset")
        end = summed((begin, count), "absolute end")
        require(end <= size, "tensor beyond shard")
        extents[sid].append((begin, end, name))
        tensors[name] = count
    for intervals in extents.values():
        intervals.sort()
        require(all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:])), "overlapping tensor ranges")
    require(sum(tensors.values()) <= cpu_model, "CPU model backing smaller than selected tensors")
    require(isinstance(data["calls"], list) and 0 < len(data["calls"]) <= MAX_RECORDS, "bounded graph call list")
    calls = []
    last_token = -1
    for c in data["calls"]:
        require(c["tensor"] in tensors and c["phase"] in ("prefill", "decode"), "unknown tensor or phase")
        require(c["activation"] == "Q8_0" and c["result"] == "F32", "only observed packed ABI")
        require(integer(c["repetitions"], "repetitions", 1, MAX_RECORDS) + len(calls) <= MAX_RECORDS, "expanded graph call cap")
        token = c.get("token")
        if c["phase"] == "decode":
            token = integer(token, "decode token index", 0, MAX_RECORDS-1)
            require(token in (last_token,last_token+1), "ordered contiguous decode tokens")
            last_token = token
        else:
            require(token is None and last_token == -1, "prefill must precede decode without token id")
        calls.extend([(c["phase"], c["tensor"], token)] * c["repetitions"])
    return tensors, calls, usable, maximum, reserve, other, workspace, host_budget, cpu_model, ple, host_other

def evaluate(data, policy):
    (tensors, calls, usable, maximum, reserve, other, workspace,
     host_budget, cpu_model, ple, host_other) = validate(data)
    require(policy in ("single-slot", "prospective-multi-slot"), "policy")
    selected = set(name for _, name, _ in calls)
    weights = max(tensors[n] for n in selected) if policy == "single-slot" else summed((tensors[n] for n in selected), "resident weights")
    # The current helper allocates packed activation and F32 output; workspace
    # and all other device allocations must be independently budgeted.
    io = PACKED_ACTIVATION_BYTES + OUTPUT_BYTES
    device_required = summed((reserve, other, workspace, weights, io), "device required")
    # Weight validation retains a full host snapshot per resident slot; this is
    # additive to the existing CPU model and separate host-resident PLE table.
    host_required = summed((cpu_model, ple, host_other, weights, io), "host required")
    allocation_ok = max(max(tensors[n] for n in selected), PACKED_ACTIVATION_BYTES, OUTPUT_BYTES) <= maximum
    fits = device_required <= usable and host_required <= host_budget and allocation_ok
    phases = {p: {"calls":0,"weight_uploads":0,"weight_upload_bytes":0,"packed_activation_h2d":0,
                  "result_d2h":0,"warm_host_weight_validation_floor_bytes":0}
              for p in ("prefill","decode")}
    resident = set()
    token_traffic = {}
    for phase,name,token in calls:
        r = phases[phase]
        r["calls"] += 1
        upload = name not in resident
        if phase == "decode":
            t = token_traffic.setdefault(token,{"token":token,"calls":0,"planned_h2d":0,"planned_d2h":0})
            t["calls"] += 1
            t["planned_h2d"] += PACKED_ACTIVATION_BYTES + (tensors[name] if upload else 0)
            t["planned_d2h"] += OUTPUT_BYTES
        if upload:
            r["weight_uploads"] += 1
            r["weight_upload_bytes"] += tensors[name]
            if policy == "single-slot":
                resident.clear()
            resident.add(name)
        else:
            # Actual helper checks the complete host weight snapshot on warm
            # reuse. This is CPU memory traffic, not a PCIe upload.
            r["warm_host_weight_validation_floor_bytes"] += tensors[name]
        r["packed_activation_h2d"] += PACKED_ACTIVATION_BYTES
        r["result_d2h"] += OUTPUT_BYTES
    for r in phases.values():
        r["planned_h2d"] = r["weight_upload_bytes"] + r["packed_activation_h2d"]
        r["planned_d2h"] = r["result_d2h"]
    return {"status":"FIT_ESTIMATE" if fits else "NO_FIT",
            "scope":data["scope"], "policy":policy, "runtime_argv":None,
            "coverage":"selected-projections-only; not full graph or token throughput",
            "selected_operator_count":len(selected),
            "prior_native_operator":PROVEN,
            "other_operators_unqualified":sorted(selected-{PROVEN}),
            "device":{"nominal_bytes":NOMINAL,"usable_bytes":usable,"resident_weight_bytes":weights,
                      "packed_io_bytes":io,"reserve_bytes":reserve,"other_resident_bytes":other,
                      "workspace_bytes":workspace,"required_bytes":device_required,"headroom_bytes":usable-device_required,
                      "max_individual_allocation_ok":allocation_ok},
            "host":{"cpu_model_bytes":cpu_model,"ple_bytes":ple,"other_bytes":host_other,
                    "projection_snapshot_bytes":weights,"packed_io_bytes":io,
                    "required_bytes":host_required,"budget_bytes":host_budget},
            "traffic_model":phases, "declared_decode_tokens":list(token_traffic.values()),
            "assumptions":["immutable weights per tensor identity; no mutation uploads modelled",
                           "one serialized graph call at a time; no compute/copy overlap assumed",
                           "caller declares usable memory and other allocations; backend allocator unmeasured",
                           "one packed activation and F32 result per listed graph call; token groups are caller-declared fragments, not the whole model",
                           "host validation floor counts warm reads of source bytes only; snapshot comparison may read additional bytes",
                           "PCIe wire count, prefill batching, PLE/cache transfers and end-to-end timings unknown",
                           "prospective multi-slot policy not implemented by native runtime"]}

def replay_observed(receipt):
    """Read the already published graph-helper receipt, not standalone timings."""
    log = receipt["actual_graph"]["log"]
    require(isinstance(log,str) and len(log)<100_000, "bounded receipt")
    calls = []
    pending = None
    for ln in log.splitlines():
        if ln.startswith("K80_SINGLE executed "):
            require(pending is None, "missing operator receipt")
            fields = dict(re.findall(r"([a-z0-9_]+)=([0-9.]+)",ln))
            vals = {k:int(fields[k]) for k in ("weights","activation","output","cold","upload")}
            require((vals["weights"],vals["activation"],vals["output"]) ==
                    (WEIGHT_BYTES,PACKED_ACTIVATION_BYTES,OUTPUT_BYTES), "receipt packed size mismatch")
            require(vals["cold"] in (0,1) and vals["upload"] in (0,1) and
                    (not vals["cold"] or vals["upload"]), "invalid cold/upload receipt")
            vals["total_ms"]=float(fields["total_ms"])
            require(0 < vals["total_ms"] <= 100000, "invalid helper clock")
            pending=vals
        elif ln.startswith("K80_SINGLE operator="):
            require(pending is not None and f"operator={PROVEN} " in ln, "operator identity mismatch")
            fields=dict(re.findall(r"([a-z0-9_]+)=([0-9.]+)",ln))
            require(fields.get("elements")=="260" and fields.get("mismatch")=="0" and
                    float(fields["max_abs"])==0 and fields.get("bf16_crop_diff")=="0", "non-parity graph call")
            calls.append(pending)
            pending=None
    require(pending is None and 0 < len(calls)<=MAX_RECORDS, "incomplete graph receipt")
    def timing(xs):
        return {"count":len(xs),"min_ms":min(xs),"max_ms":max(xs)} if xs else {"count":0}
    return {"scope":"already-published GGML graph fixture; observed host helper clocks, not tokens",
            "operator":PROVEN,"calls":len(calls),"matched_scalar_rows":len(calls)*WEIGHT_DIMS[1],
            "cold":timing([c["total_ms"] for c in calls if c["cold"]]),
            "warm_no_upload":timing([c["total_ms"] for c in calls if not c["cold"] and not c["upload"]]),
            "warm_mutation_upload":timing([c["total_ms"] for c in calls if not c["cold"] and c["upload"]]),
            "logged_payload":{"weight_h2d":sum(c["weights"]*c["upload"] for c in calls),
                              "activation_h2d":sum(c["activation"] for c in calls),
                              "result_d2h":sum(c["output"] for c in calls)},
            "not_measured":["PCIe wire bytes","end-to-end model tokens/s","full-model residency","power"]}

def replay_observed_model(receipt):
    """Summarize earlier actual Q4_K_M model run; do not infer new residency or timing."""
    t=receipt["model"]["tensor"]
    require(t["name"]==PROVEN and t["shape"]==list(WEIGHT_DIMS) and
            t["quant"]==8 and t["storage_span_bytes"]==WEIGHT_BYTES,
            "model tensor descriptor differs from qualified projection")
    require(receipt["cpu"]["exit"]==receipt["gpu"]["exit"]==0,"model comparison exit")
    r=receipt["result"]
    require(isinstance(r["matched_stdout_sha256"],str) and SHA.fullmatch(r["matched_stdout_sha256"]),
            "matched output identity")
    logs=receipt["gpu"]["selected_log"]
    require(isinstance(logs,list) and len(logs)<MAX_RECORDS,"bounded model receipt")
    paired=[]
    pending=False
    for ln in logs:
        if ln.startswith("K80_SINGLE executed "):
            require(not pending, "missing model projection parity")
            fields=dict(re.findall(r"([a-z0-9_]+)=([0-9.eE+-]+)",ln))
            require(tuple(int(fields[k]) for k in ("weights","activation","output"))==
                    (WEIGHT_BYTES,PACKED_ACTIVATION_BYTES,OUTPUT_BYTES),"model packed payload")
            pending=True
        elif ln.startswith("K80_SINGLE operator="):
            require(pending and f"operator={PROVEN} " in ln,"model operator identity")
            fields=dict(re.findall(r"([a-z0-9_]+)=([0-9.eE+-]+)",ln))
            require(fields["elements"]=="260" and fields["mismatch"]=="0" and fields["bf16_crop_diff"]=="0",
                    "model logged parity")
            err=float(fields["max_abs"])
            require(0 <= err <= 1e-3,"unexpected model oracle difference")
            paired.append(err);pending=False
    require(not pending and len(paired)==r["gpu_successful_calls"] and len(paired)*260==r["scalar_cpu_comparisons"]
            and r["failed_comparisons"]==0 and abs(max(paired)-r["max_abs_error"])<1e-9,"model parity summary mismatch")
    def speed(log):
        vals=[float(m.group(1)) for line in log if (m:=re.search(r"common_perf_print:\s+eval time\s*=.*?([0-9.]+) tokens per second",line))]
        require(len(vals)==1 and vals[0]>0,"missing unique decode perf")
        return vals[0]
    return {"scope":"prior actual Q4_K_M one-die cold model comparison; not new execution or PQEP50",
            "operator":PROVEN,"graph_calls":len(paired),"matched_scalar_rows":len(paired)*260,
            "max_abs_error":max(paired),"packed_weight_buffer_bytes_per_call":WEIGHT_BYTES,
            "activation_payload_bytes":PACKED_ACTIVATION_BYTES*len(paired),
            "result_payload_bytes":OUTPUT_BYTES*len(paired),
            "weight_upload_flag":"not logged in earlier per-call receipt; no counted transfer",
            "prior_cpu_decode_tps":speed(receipt["cpu"]["selected_log"]),
            "prior_gpu_decode_tps":speed(logs),
            "not_measured":["warm full-model speed","PQEP50","PCIe wire bytes","full-device residency"]}



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("single-slot","prospective-multi-slot","replay-observed","replay-observed-model"))
    p.add_argument("json")
    args=p.parse_args()
    try:
        path=Path(args.json)
        require(path.stat().st_size<=2*1024**2, "metadata JSON too large")
        raw=path.read_bytes()
        data=json.loads(raw)
        result=replay_observed(data) if args.mode=="replay-observed" else (replay_observed_model(data) if args.mode=="replay-observed-model" else evaluate(data,args.mode))
        result["input_sha256"]=hashlib.sha256(raw).hexdigest()
        print(json.dumps(result,indent=2,sort_keys=True))
    except (ValueError,KeyError,TypeError,OSError,OverflowError) as exc:
        p.exit(2,f"REFUSED: {exc}\n")
if __name__=="__main__":
    main()

