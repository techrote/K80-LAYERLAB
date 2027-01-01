"""Checked placement screen: arithmetic on published receipts, not GPU runtime."""
from __future__ import annotations
import argparse,json,math,statistics
from pathlib import Path

PINS={
 "hc":("6bf23f1534fb2f1868a99f6d4e1184177dbac645","535b33255fdf2404ac7cac46b5937124d9e42d67"),
 "qkv":("ca5aaf2861dc992b15277c709f2a3504b288ab87","61bda9bcdd88d6f2c5d7d79b2893de9869c637bb"),
 "batch":("2b73203bfb61040b7ac82e7cab6658843dbb6d29","033582ce992f0e5cf0e21f4bdee706064e5c7fed"),
}
SHAPES={"hc":(8192,260),"qkv":(2048,12288)}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def num(v):return type(v) in (int,float) and math.isfinite(v) and v>=0
def stat(seq):return dict(min=min(seq),median=statistics.median(seq),max=max(seq))
def screen(cpu_max,snapshot,oracle,batch):
    """Favorable measured-single envelope, zero all remaining costs.
    A new batch implementation may have different snapshot/oracle costs.
    Not a lower bound on that unknown implementation."""
    need(type(batch) is int and batch>0 and all(num(v) for v in (cpu_max,snapshot,oracle)) and cpu_max>0,"invalid bound")
    cap=batch*cpu_max
    residual=cap-snapshot-batch*oracle
    snapshot_cap=cap-batch*oracle
    min_b=(math.floor(snapshot/(cpu_max-oracle))+1) if cpu_max>oracle else None
    return dict(batch=batch,optimistic_separate_cpu_cap_ms=round(cap,6),
        observed_snapshot_only_headroom_ms=round(cap-snapshot,6),
        remaining_if_existing_oracle_ms=round(residual,6),
        maximum_snapshot_ms_before_other_costs=round(snapshot_cap,6),
        snapshot_reduction_required_pct=round(max(0,(1-snapshot_cap/snapshot))*100,3) if snapshot>0 and snapshot_cap>=0 else None,
        theoretical_min_independent_columns_at_zero_other_costs=min_b,
        screen=("cannot_break_even_with_measured_snapshot_and_oracle" if residual<=0 else "not_ruled_out_by_this_arithmetic_only"))
def validate_lane(name,lane):
    width,rows=SHAPES[name]
    need(tuple(lane["shape"])==(width,rows) and lane["weight_bytes"]==width//32*34*rows,"shape/ABI")
    cpu=lane["cpu_ms"];gpu=lane["gpu"];dc=lane["cpu_decode"];dg=lane["gpu_decode"]
    need(len(cpu)==len(gpu)==dc["runs"]==dg["runs"]==11 and all(num(v) and v>0 for v in cpu),"profile coverage")
    for d in (dc,dg):
        need(num(d["ms_per_token"]) and d["ms_per_token"]>0 and num(d["tok_s"]) and d["tok_s"]>0 and abs(d["ms_per_token"]*d["tok_s"]-1000)<3,"decode counters")
    need(lane["output_sha256_cpu"]==lane["output_sha256_gpu"] and len(lane["output_sha256_cpu"])==64,"matched output")
    for i,c in enumerate(gpu):
        need((c["cold"],c["upload"])==((1,1) if i==0 else (0,0)),"residency flags")
        need(c["elements"]==rows and c["mismatch"]==c["bf16_crop_diff"]==0,"oracle coverage/parity")
        need(all(num(c[k]) for k in ("snapshot_ms","oracle_ms","helper_ms","sync_ms","profile_ms")),"phase timings")
        need(c["profile_ms"]+0.011>=c["helper_ms"]+c["oracle_ms"] and c["helper_ms"]+0.011>=c["snapshot_ms"]+c["sync_ms"],"phase closure")
    warm=gpu[1:];cmax=max(cpu);v=min(c["snapshot_ms"] for c in warm);o=min(c["oracle_ms"] for c in warm)
    return dict(cpu_direct_ms=stat(cpu),warm_checked_ms=stat([c["profile_ms"] for c in warm]),warm_snapshot_ms=stat([c["snapshot_ms"] for c in warm]),
        warm_oracle_ms=stat([c["oracle_ms"] for c in warm]),warm_sync_wait_ms=stat([c["sync_ms"] for c in warm]),
        cold_checked_ms=gpu[0]["profile_ms"],row_checks=sum(c["elements"] for c in gpu),
        whole_decode={"cpu":dc,"gpu":dg,"observed_delta_pct":round((dg["tok_s"]/dc["tok_s"]-1)*100,3)},
        single_selected_operator_zero_time_bound_pct_of_cpu_token_time=round(cmax/dc["ms_per_token"]*100,6),
        zero_sync_enclosing_floor_ms=stat([c["profile_ms"]-c["sync_ms"] for c in warm]),
        single=screen(cmax,v,o,1),
        batches=[screen(cmax,v,o,b) for b in (2,4)])
def analyze(f):
    need(f["schema"]==1 and set(f["pins"])==set(PINS),"schema")
    for k,(c,b) in PINS.items():need((f["pins"][k]["commit"],f["pins"][k]["blob"])==(c,b),"source pin")
    h=validate_lane("hc",f["hc"]);q=validate_lane("qkv",f["qkv"])
    b=f["batch"];need(b["actual_gpu_timing"] is False and b["host_checks"]==75459 and "no physical launch" in b["scope"] and b["operator"]=="blk.0.attn_qkv_gate.weight","batch qualification boundary")
    need([x["batch"] for x in b["budgets"]]==[2,4],"batch ABI")
    for v in b["budgets"]:
        n=v["batch"]
        expected=dict(launches=1,separate_launches=n,activation_h2d_bytes=2176*n,fp32_output_d2h_bytes=49152*n,shared_bytes=2432*n,
            mandatory_cpu_oracle_values=12288*n,dense_integer_mac=2048*12288*n,weight_snapshot_bytes=26738688,separate_snapshot_bytes=26738688*n,cold_weight_upload_bytes=26738688)
        need(all(v.get(k)==x for k,x in expected.items()),"batch exact budget")
    return dict(schema=1,source_pins=f["pins"],hc=h,qkv=q,
        placement={"serial_decode":"retain CPU for both observed operators; no batching sequential tokens",
            "qkv_B2_B4":"experimental correctness only; current snapshot alone exceeds optimistic separate CPU cap at both supported widths",
            "hc_B2_B4":"hypothetical mathematical screen only; current #7 batch evidence is QKV shape, not HC launch",
            "next_measurement":"separate matched CPU batched versus GPU batched independent columns, complete oracle and full snapshot, measured enclosing wall; report cold/warm separately, matched outputs and order-balanced repetitions",
            "admission":"no batch speed promotion without actual matching batched measurements; do not remove validation or use single-column timings as batched CPU measurement"},
        limits="Optimistic arithmetic combines favorable extrema from measured sequential path, not a hard bound on a new batch implementation. Oracle assumed existing per-column work; batched CPU and oracle may differ. No claimed isolated kernel timing, no forecast, no serial independence, no other layer/quant extrapolation.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("fixture",type=Path);p.add_argument("--out",type=Path);a=p.parse_args()
    result=json.dumps(analyze(json.loads(a.fixture.read_text(encoding="utf-8"))),indent=2)+"\n"
    if a.out:a.out.write_text(result,encoding="utf-8")
    else:print(result,end="")

