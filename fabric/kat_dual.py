"""KAT dual-device resident-layer planning. Header-only; no CUDA or model payload reads."""
import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path

PIN = {
    "revision": "d7cfa8e778b3604455bb71be3bad6875ffdb7e29",
    "file_sha256": "0f174f7f27f2af145bd54229c29b344961f72a3f1a0f812dee60f2db8a0e64fa",
    "file_bytes": 15260151680,
    "header_sha256": "72f4b98c78e11a2ef3ab7f7d782539fca9ed91a5ab9b1a35ecf96cb0578cc9cc",
}
MAX_HEADER = 64 * 1024**2
GIB = 1024**3
PREFIX = "qwen35moe."
FIELDS = {"general.architecture", "general.alignment"} | {
    PREFIX + k for k in (
        "block_count", "context_length", "embedding_length", "attention.head_count_kv",
        "attention.key_length", "attention.value_length", "expert_count", "expert_used_count",
        "expert_feed_forward_length", "ssm.conv_kernel", "ssm.state_size", "ssm.group_count",
        "ssm.time_step_rank", "ssm.inner_size", "full_attention_interval",
    )
}
TYPES = {0: ("F32", 1, 4), 14: ("Q6_K", 256, 210)}
META_FORMAT = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}

def require(cond, reason):
    if not cond:
        raise ValueError(reason)

def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

class Header:
    def __init__(self, f, size):
        self.f, self.limit = f, min(MAX_HEADER, size)

    def read(self, n):
        require(0 <= n <= self.limit - self.f.tell(), "bounded header read")
        value = self.f.read(n)
        require(len(value) == n, "truncated header")
        return value

    def num(self, fmt):
        return struct.unpack("<"+fmt, self.read(struct.calcsize("<"+fmt)))[0]

    def skip(self, n):
        require(0 <= n <= self.limit - self.f.tell(), "bounded header skip")
        self.f.seek(n,1)

    def string(self, keep=True):
        n = self.num("Q")
        require(n <= 2*1024**2, "oversized metadata string")
        if keep:
            return self.read(n).decode("utf-8")
        self.skip(n)

    def value(self, kind, keep):
        if kind == 8:
            return self.string(keep)
        if kind == 9:
            require(not keep, "scalar metadata expected")
            item, n = self.num("I"), self.num("Q")
            require(n <= 2_000_000 and item != 9, "unsupported metadata array")
            if item in META_FORMAT:
                self.skip(n*struct.calcsize("<"+META_FORMAT[item]))
            else:
                require(item == 8, "metadata array item type")
                for _ in range(n):
                    self.string(False)
            return None
        require(kind in META_FORMAT, "unsupported metadata type")
        return self.num(META_FORMAT[kind])

def read_header(path):
    size = Path(path).stat().st_size
    require(size == PIN["file_bytes"], "unexpected KAT file size")
    with open(path,"rb") as f:
        h = Header(f,size)
        require(h.read(4) == b"GGUF" and h.num("I") == 3, "GGUF v3 required")
        nt,nm = h.num("Q"),h.num("Q")
        require(nt == 733 and 0 < nm < 10000, "unexpected tensor or metadata count")
        metadata, names = {}, set()
        for _ in range(nm):
            k = h.string()
            require(k not in names,"duplicate metadata key")
            names.add(k)
            t = h.num("I")
            v = h.value(t,k in FIELDS)
            if k in FIELDS:
                metadata[k] = v
        alignment = metadata.get("general.alignment",32)
        require(type(alignment) is int and 0 < alignment <= 4096 and alignment & (alignment-1)==0,"alignment")
        seen, tensors = set(), []
        for _ in range(nt):
            name = h.string()
            require(name not in seen,"duplicate tensor")
            seen.add(name)
            nd = h.num("I")
            require(1 <= nd <= 4,"tensor rank")
            dims = [h.num("Q") for _ in range(nd)]
            t, offset = h.num("I"), h.num("Q")
            require(t in TYPES and all(0 < d <= 2**32 for d in dims),"unsupported tensor dimensions/type")
            label, block, stride = TYPES[t]
            require(dims[0] % block == 0 and offset % alignment == 0,"row alignment")
            row = dims[0]//block*stride
            tensors.append({"name":name,"dimensions":dims,"dtype":label,"offset":offset,
                            "row_bytes": row,"bytes":row*math.prod(dims[1:])})
        end = f.tell()
        start = (end+alignment-1)//alignment*alignment
        require(start <= size and start <= MAX_HEADER,"header alignment exceeds file")
        stop = 0
        for t in sorted(tensors,key=lambda x:x["offset"]):
            require(t["offset"] >= stop, "tensor spans overlap")
            stop = t["offset"]+t["bytes"]
            require(start+stop <= size, "tensor outside file")
        require(start+stop == size,"unexpected trailing model bytes")
        f.seek(0)
        digest = hashlib.sha256(f.read(start)).hexdigest()
        require(digest == PIN["header_sha256"], "unexpected KAT header digest")
    return {"metadata":metadata,"data_start":start,"header_sha256":digest,"tensors":tensors,
            "identity":PIN.copy(),"identity_scope":"full-file hash supplied from prior verification; not recomputed in header-only read"}

def describe(h, context, requests=1):
    m = h["metadata"]
    require(m.get("general.architecture") == "qwen35moe","wrong architecture")
    def get(k):
        v=m.get(PREFIX+k)
        require(type(v) is int and v>0,"missing scalar "+k)
        return v
    n, hidden, experts, active = (get(k) for k in ("block_count","embedding_length","expert_count","expert_used_count"))
    ff, interval = get("expert_feed_forward_length"),get("full_attention_interval")
    require((n,hidden,experts,active,ff,interval)==(40,2048,128,8,512,4),"not pinned KAT architecture")
    require(type(context) is int and 0<context<=get("context_length") and type(requests) is int and 1<=requests<=32,"context/request bounds")
    groups=[[] for _ in range(n)]
    first,last=[],[]
    for t in h["tensors"]:
        match=re.fullmatch(r"blk\.(\d+)\..+",t["name"])
        if match:
            idx=int(match.group(1))
            require(idx<n,"layer out of range")
            groups[idx].append(t)
        elif t["name"]=="token_embd.weight":
            first.append(t)
        elif t["name"] in ("output.weight","output_norm.weight"):
            last.append(t)
        else:
            raise ValueError("unassigned non-layer tensor")
    require(len(first)==1 and len(last)==2,"embedding/output missing")
    # F16 per-token K+V actual distinct heads. F32 GDN state from qwen35 hybrid layout:
    # per recurrent block conv channels = d_inner + 2*n_group*d_state;
    # state shape head_v_dim^2 * num_v_heads, where num_v_heads=dt_rank.
    kv = get("attention.head_count_kv")*(get("attention.key_length")+get("attention.value_length"))*2*context*requests
    inner,state,heads,ng,conv=(get(k) for k in ("ssm.inner_size","ssm.state_size","ssm.time_step_rank","ssm.group_count","ssm.conv_kernel"))
    require(inner%heads==0,"recurrent head dimensions")
    recurrent=((conv-1)*(inner+2*ng*state)+(inner//heads)**2*heads)*4*requests
    layers=[]
    for i,ts in enumerate(groups):
        by={t["name"].split(".",2)[2]:t for t in ts}
        full = (i+1)%interval==0
        require(("attn_q.weight" in by)==full and ("ssm_conv1d.weight" in by)!=full,"unexpected hybrid attention schedule")
        for name,dims in [("ffn_gate_exps.weight",[hidden,ff,experts]),("ffn_up_exps.weight",[hidden,ff,experts]),("ffn_down_exps.weight",[ff,hidden,experts])]:
            t=by.get(name)
            require(t is not None and t["dimensions"]==dims and t["dtype"]=="Q6_K","routed expert layout mismatch")
        layers.append({"layer":i,"kind":"attention" if full else "recurrent","tensors":ts,
                       "weights_bytes":sum(t["bytes"] for t in ts),"kv_bytes":kv if full else 0,
                       "recurrent_bytes":0 if full else recurrent})
    return {"identity":h["identity"],"identity_scope":h["identity_scope"],"header_sha256":h["header_sha256"],
            "data_start":h["data_start"],"metadata":m,"context_tokens":context,"requests":requests,
            "cache_dtype":"f16","recurrent_dtype":"f32","first":first,"last":last,"layers":layers,
            "activation_bytes":hidden*4}

def dispatch_plan(model, budgets, reserve, workspace, host_stage_limit, max_alloc=None):
    # Budgets supplied by caller; nominal values are estimates only.
    require(len(budgets)==2 and all(type(x) is int and x>0 for x in budgets),"two independent budgets")
    require(type(reserve) is int and reserve>=0 and type(workspace) is int and workspace>=0,"nonnegative reserves")
    require(type(host_stage_limit) is int and model["activation_bytes"]<=host_stage_limit<=64*1024**2,"one bounded host stage buffer")
    require(max_alloc is None or (len(max_alloc)==2 and all(type(x) is int and x>0 for x in max_alloc)), "maximum tensor allocation bounds")
    n=len(model["layers"])
    def segment(a,b,idx):
        ls=model["layers"][a:b]
        static = sum(l["weights_bytes"] for l in ls)
        edge = (model["first"] if a==0 else [])+(model["last"] if b==n else [])
        static += sum(t["bytes"] for t in edge)
        parts={"weights_bytes":static,"kv_bytes":sum(l["kv_bytes"] for l in ls),
               "recurrent_bytes":sum(l["recurrent_bytes"] for l in ls),
               "workspace_bytes":workspace,"reserve_bytes":reserve,"activation_buffer_bytes":model["activation_bytes"]}
        return {"device":f"gpu{idx}","interval":[a,b],"budget_bytes":budgets[idx],"memory":parts,
                "required_bytes":sum(parts.values()),
                "max_tensor_bytes":max([t["bytes"] for l in ls for t in l["tensors"]]+[t["bytes"] for t in edge])}
    candidates=[]
    for cut in range(1,n):
        a,b=segment(0,cut,0),segment(cut,n,1)
        if all(p["required_bytes"]<=p["budget_bytes"] and (max_alloc is None or p["max_tensor_bytes"]<=max_alloc[i]) for i,p in enumerate((a,b))):
            candidates.append((max(a["required_bytes"]/budgets[0],b["required_bytes"]/budgets[1]),
                               abs(a["required_bytes"]-b["required_bytes"]),cut,a,b))
    out={"scope":"header-derived arithmetic estimate; physical fit and allocations unverified","admission":"NO_FIT","devices":[],
         "model":model["identity"],"header_sha256":model["header_sha256"],"context_tokens":model["context_tokens"],
         "requests":model["requests"],"state_dtype":{"kv":"f16","recurrent":"f32"},
         "host_stage_limit":host_stage_limit,"budget_bytes":budgets,"reserve_bytes":reserve,"workspace_bytes":workspace,
         "boundary":None,"runtime_argv":None,"max_alloc_estimate":max_alloc,
         "allocation_evidence":"unobserved", "dispatch_policy":"one request at a time; caches per requested slot; physical execution blocked"}
    if candidates:
        _,_,cut,a,b=min(candidates,key=lambda c:c[:3])
        # One logical boundary in this proposed sequential graph, not measured runtime transfer.
        payload=model["activation_bytes"]
        out.update(admission="FIT_ESTIMATE",devices=[a,b],boundary={
            "after_layer":cut-1,"from":"gpu0","to":"gpu1","mode":"explicit_host_staged",
            "logical_bytes_per_token":payload,"planned_api_bytes_per_token":2*payload,
            "planned_copy_count":2,"legs":[["gpu0","host"],["host","gpu1"]],
            "observed_wire_bytes":None,"observed_api_bytes":None,"peer_assumed":False,"preferred_same_board_path":"onboard PLX P2P only after directional capability, owner approval, actual integrity and route qualification",
            "fallback":"two explicit host staged copies; never silently report peer"})
    out["plan_id"]=hashlib.sha256(canonical(out)).hexdigest()
    return out

def assignments(model, plan):
    """Exact GGUF tensor spans consumed later by device-local kernel loaders."""
    require(plan["admission"]=="FIT_ESTIMATE" and plan["header_sha256"]==model["header_sha256"]
            and plan["model"]==model["identity"] and plan["context_tokens"]==model["context_tokens"]
            and plan["requests"]==model["requests"],"plan/model mismatch")
    require(plan["plan_id"]==hashlib.sha256(canonical({k:v for k,v in plan.items() if k!="plan_id"})).hexdigest(),"plan identity mismatch")
    ranges=[d["interval"] for d in plan["devices"]]
    require(len(ranges)==2 and ranges[0][0]==0 and 0<ranges[0][1]==ranges[1][0]<ranges[1][1]==len(model["layers"]),"noncontiguous assignment")
    out=[]
    for dev in plan["devices"]:
        a,b=dev["interval"]
        ls=model["layers"][a:b]
        ts=(model["first"] if a==0 else [])+[t for l in ls for t in l["tensors"]]+(model["last"] if b==len(model["layers"]) else [])
        require(sum(t["bytes"] for t in ts)==dev["memory"]["weights_bytes"],"assignment budget mismatch")
        rows=[]
        for t in ts:
            row={**t,"file_offset":model["data_start"]+t["offset"]}
            if t["name"].endswith("_exps.weight"):
                row["expert_stride_bytes"]=t["row_bytes"]*t["dimensions"][1]
                row["expert_count"]=t["dimensions"][2]
            rows.append(row)
        out.append({"device":dev["device"],"interval":dev["interval"],"tensor_spans":rows,
                    "kv_bytes":dev["memory"]["kv_bytes"],"recurrent_bytes":dev["memory"]["recurrent_bytes"]})
    return out

def cpu_toy_dispatch(values, steps, cut, cap):
    """Only a deterministic stage/transfer oracle, NOT actual KAT arithmetic."""
    require(0<cut<len(steps) and 4*len(values)<=cap,"invalid toy split/cap")
    states=[0.0]*len(steps)
    v=list(values)
    events=[]
    for i, step in enumerate(steps):
        if i==cut:
            payload=struct.pack("<"+"f"*len(v),*v)
            # explicit independent allocations; modelled copies, no CUDA
            bounced=bytes(bytearray(payload))
            v=list(struct.unpack("<"+"f"*len(v),bounced))
            events.extend([["gpu0","host",len(payload)],["host","gpu1",len(payload)]])
        v=[float(x*step+y) for y,x in enumerate(v)]
        states[i]=sum(v)
    return v, states, events

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf",type=Path)
    p.add_argument("--context",type=int,default=32768)
    p.add_argument("--requests",type=int,default=1)
    p.add_argument("--budget-gib",type=int,nargs=2,default=[11,11],help="assumed usable capacity, NOT discovered hardware")
    p.add_argument("--reserve-mib",type=int,default=512)
    p.add_argument("--workspace-mib",type=int,default=1024)
    p.add_argument("--staging-mib",type=int,default=1)
    p.add_argument("--max-alloc-mib",type=int,nargs=2,help="optional assumed max tensor allocation limits")
    p.add_argument("--include-tensors",action="store_true",help="include exact device-local weight spans; no payloads")
    a=p.parse_args()
    h=read_header(a.gguf)
    m=describe(h,a.context,a.requests)
    out=dispatch_plan(m,[x*GIB for x in a.budget_gib],a.reserve_mib*1024**2,a.workspace_mib*1024**2,a.staging_mib*1024**2, [v*1024**2 for v in a.max_alloc_mib] if a.max_alloc_mib else None)
    if a.include_tensors and out["admission"]=="FIT_ESTIMATE":
        spans=assignments(m,out)
    else:
        spans=None
    out={"plan":out,"tensor_count":len(h["tensors"]),"total_weight_bytes":sum(t["bytes"] for t in h["tensors"]),
         "data_start":h["data_start"],"assignments":spans}
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    main()

