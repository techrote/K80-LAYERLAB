"""Replay exact measured layer38 triplet timing as conditional fusion budgets.
No device/model access. Never authorize dispatch: immutable backing is NOT proven.
"""
import argparse, hashlib, json, math, statistics as st
from pathlib import Path
RECEIPT_BLOB="91561a7b18e82667e93abb6b9e67d8252ce6c298"
DONOR="b274a1f23e1d1318dd2c4507bcc2050cca4e8a4b"
BANK=(220200960,220200960,285212672)
ACT=(18720,18720,4384)
OUT=(16384,16384,65536)
ELEMENTS=(4096,4096,16384)
FIELDS=("context_ms","alloc_ms","weight_validate_copy_ms","activation_copy_ms","launch_ms","sync_ms","output_copy_ms")
def require(ok,label):
    if not ok: raise ValueError(label)
def num(x):
    n=float(x)
    require(math.isfinite(n) and n>=0,"nonfinite/negative time")
    return n
def stats(xs):
    return dict(min=min(xs),median=st.median(xs),max=max(xs),mean=st.mean(xs),positive=sum(x>0 for x in xs),count=len(xs))
def parse(line,kind,bank):
    prefix=f"K80_MIXED {kind} "
    require(line.startswith(prefix),"unexpected log kind")
    pairs=[x.split("=",1) for x in line[len(prefix):].split()]
    require(all(len(p)==2 for p in pairs),"malformed fields")
    fields=dict(pairs)
    require(len(fields)==len(pairs) and int(fields["bank"])==bank,"duplicate fields or wrong bank order")
    return fields
def rows_for(prompt):
    cc=prompt["selected_layer38_cpu"]; gg=prompt["selected_layer38_gpu"]; logs=prompt["actual_group_logs"]
    require(len(cc)==len(gg)==31 and len(logs)==189,"wrong singleton/decode count")
    require(logs[:3]==[f"K80_MIXED shape refusal bank={i} xrows={n}" for i,n in enumerate((1,1,8))],"prefill refusal changed")
    require(prompt["matched"]["route_rows"]==1240 and all(len(prompt["matched"][k])==64 for k in ("ordered_route_sha256","stdout_sha256")),"route/output identity missing")
    require(prompt["oracle_values"]==761856 and prompt["cold_bank_uploads"]==3 and prompt["warm_zero_weight_uploads"]==90,"receipt accounting mismatch")
    require(prompt["sibling_idle_all_samples"] is True,"sibling not idle")
    rows=[]
    for i,(cpu,gpu) in enumerate(zip(cc,gg)):
        require(cpu["layer"]==gpu["layer"]=="38" and cpu["nodes"]==gpu["nodes"]=="12" and cpu["quant"]==gpu["quant"]=="14,14,8","wrong graph shape")
        ids=cpu["ids"].split(",")
        require(cpu["ids"]==gpu["ids"] and len(ids)==len(set(ids))==8 and all(0<=int(v)<256 for v in ids),"unmatched expert selection")
        c=num(cpu["total_ms"]); g=num(gpu["total_ms"])
        require(c>0 and g>0,"empty enclosing time")
        stages=[]; oracles=[]
        for bank in range(3):
            j=3+6*i+2*bank
            e=parse(logs[j],"executed",bank); o=parse(logs[j+1],"oracle",bank)
            require(e["pci"]=="0000:0B:00.0" and int(e["xrows"])==(1,1,8)[bank],"wrong device or activation shape")
            require(tuple(int(e[k]) for k in ("weights","activation","output"))==(BANK[bank],ACT[bank],OUT[bank]),"wrong byte extent")
            require(int(e["cold"])==int(e["upload"])==int(i==0),"unexpected upload/cold transition")
            require(int(o["elements"])==ELEMENTS[bank] and int(o["mismatch"])==int(o["bf16_crop_diff"])==0 and int(o["threads"])==12,"oracle not fully qualified")
            require(num(o["max_abs"])<1e-3,"oracle error unexpectedly large")
            v={k:num(e[k]) for k in (*FIELDS,"total_ms")}
            require(v["total_ms"]+0.012>=sum(v[k] for k in FIELDS),"overlapping/inconsistent phase reporting")
            stages.append(v);oracles.append(num(o["oracle_ms"]))
        snapshot=sum(x["weight_validate_copy_ms"] for x in stages)
        residual=g-sum(x["total_ms"] for x in stages)-sum(oracles)
        require(residual>=0,"negative enclosing residual")
        pair_sync=sum(x["launch_ms"]+x["sync_ms"] for x in stages[:2])
        all_sync=sum(x["launch_ms"]+x["sync_ms"] for x in stages)
        duplicate=stages[1]["activation_copy_ms"]
        row=dict(cpu=c,gpu=g,banks=stages,oracle_ms=sum(oracles),residual=residual,
                 snapshot=snapshot,pair_sync=pair_sync,all_sync=all_sync,duplicate_copy=duplicate)
        rows.append(row)
    return rows
def replacement_budget(row,scope,sealed=False,target=1.0):
    """Maximum new enclosing launch/sync+interstage milliseconds.
    Hypothetical removal of the duplicate identical input copy and replaced
    launch+sync. Full oracle, all output copies and measured residual retained.
    Sealed=True is conditional bookkeeping ONLY, not an admission decision.
    """
    require(scope in ("pair","triplet") and target in (1.0,.9),"unsupported budget scenario")
    return target*row["cpu"]-row["gpu"]+row["duplicate_copy"]+row["pair_sync" if scope=="pair" else "all_sync"]+(row["snapshot"] if sealed else 0)
def amortize(budgets, assumed_ms, cold_delta):
    require(math.isfinite(assumed_ms) and assumed_ms>=0 and cold_delta>=0,"invalid scenario")
    gain=st.mean(x-assumed_ms for x in budgets)
    # Cold setup remains charged; same 30 warm rows treated as illustrative.
    return dict(assumed_new_window_ms=assumed_ms,mean_warm_gain_ms=gain,
        positive_warm_rows=sum(x>assumed_ms for x in budgets),
        warm_tokens_to_repay_observed_cold_delta=math.ceil(cold_delta/gain) if gain>0 else None)
def allocation_plan():
    # Fixed separate buffers, conservative 256 B per-allocation rounding;
    # no overlap/aliasing. No context, module, driver, scratch extras or fit claim.
    packed_single=8*292
    require(ACT[0]==packed_single*8+32 and ACT[2]==8*16*34+32,"ABI arithmetic")
    cases={
        "current":dict(gate_bank=BANK[0],up_bank=BANK[1],down_bank=BANK[2],gate_input=ACT[0],up_input=ACT[1],down_input=ACT[2],gate_output=OUT[0],up_output=OUT[1],down_output=OUT[2]),
        "pair_shared_input":dict(gate_bank=BANK[0],up_bank=BANK[1],down_bank=BANK[2],shared_input=ACT[0],down_input=ACT[2],gate_output=OUT[0],up_output=OUT[1],down_output=OUT[2]),
        "future_device_pack":dict(gate_bank=BANK[0],up_bank=BANK[1],down_bank=BANK[2],broadcast_input=packed_single+32,down_pack=ACT[2]-32,gate_output=OUT[0],up_output=OUT[1],down_output=OUT[2],swiglu_scratch=8*512*4)}
    return {k:dict(buffers=v,raw_bytes=sum(v.values()),aligned_256_bytes=sum((x+255)//256*256 for x in v.values()),minimum_host_output_bytes=sum(OUT),host_input_bytes={"current":sum(ACT),"pair_shared_input":ACT[0]+ACT[2],"future_device_pack":packed_single+32}[k]) for k,v in cases.items()}
def analyze(data):
    require(data["bank_bytes"]==list(BANK) and data["raw_total_bank_bytes"]==sum(BANK),"bank identity")
    require(data["per_token_selected_weight_validation_bytes"]==sum(BANK)//32 and data["per_token_activation_h2d_bytes"]==sum(ACT) and data["per_token_output_d2h_bytes"]==sum(OUT) and data["total_oracle_values"]==1523712,"top-level accounting")
    prompts={}
    for name in ("coding","visual_holdout"):
        rows=rows_for(data[name]);warm=rows[1:]
        budgets={f"{scope}_{backing}_{int(target*100)}":[replacement_budget(r,scope,backing=="sealed_conditional",target) for r in warm]
            for scope in ("pair","triplet") for backing in ("current","sealed_conditional") for target in (1.0,.9)}
        cold=rows[0]["gpu"]-rows[0]["cpu"]
        prompts[name]=dict(observed_cpu_ms=stats([r["cpu"] for r in warm]),observed_gpu_ms=stats([r["gpu"] for r in warm]),
            measured_residual_ms=stats([r["residual"] for r in warm]),measured_oracle_ms=stats([r["oracle_ms"] for r in warm]),
            measured_snapshot_ms=stats([r["snapshot"] for r in warm]),measured_serial_launch_sync_ms=stats([r["all_sync"] for r in warm]),
            per_bank_phase_ms=[{k:stats([r["banks"][i][k] for r in warm]) for k in (*FIELDS,"total_ms")} for i in range(3)],
            replacement_budgets_ms={k:stats(v) for k,v in budgets.items()},observed_cold_delta_ms=cold,
            conditional_triplet_amortization=[amortize(budgets["triplet_sealed_conditional_100"],x,cold) for x in (.25,.35,.5)],
            paired=[dict(row=i+1,cpu=r["cpu"],gpu=r["gpu"],snapshot=r["snapshot"],oracle=r["oracle_ms"],residual=r["residual"],pair_launch_sync=r["pair_sync"],triplet_launch_sync=r["all_sync"],dup_copy=r["duplicate_copy"],**{k:v[i] for k,v in budgets.items()}) for i,r in enumerate(warm)])
    return dict(scope="counterfactual bounded replacement window, not measured fused kernel or allocation",donor=DONOR,receipt_blob=RECEIPT_BLOB,dispatch_allowed=False,default="CPU",current_validation_required=True,allocation=allocation_plan(),prompts=prompts)
def from_bytes(raw):
    require(hashlib.sha1(("blob %d\0"%len(raw)).encode()+raw).hexdigest()==RECEIPT_BLOB,"unrecognized exact donor receipt")
    return analyze(json.loads(raw))
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receipt",type=Path);ap.add_argument("output",type=Path)
    a=ap.parse_args()
    report=from_bytes(a.receipt.read_bytes())
    with a.output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)

