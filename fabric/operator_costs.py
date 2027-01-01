"""Checked cost ledger from sanitized *published* measurements, no GPU/model API."""
import argparse
import json
import math
import statistics
from pathlib import Path

FIELDS=("cold","upload","context_ms","alloc_ms","weight_validate_copy_ms","activation_copy_ms","launch_ms","sync_ms","output_copy_ms","total_ms","oracle_ms","elements","mismatch","max_abs","bf16_crop_diff")
PHASES=FIELDS[2:9]
SOURCES={
 "hc":("b4ad2517d58d6eca7bc44a3d66ecc14e1ad2ea44","1cafed1a986942e3da6555f043ea1de2a623beaf"),
 "qkv":("a38a69b69e0b7cbdf725b809c424c4a9d4396222","8a9c34e1efaaf0e415e51fe742d892e2d20ce3a4"),
 "packed_candidate":("905ade9a35f5252553335ac390bebec4850be2c0","1d1fd64285d53b50d5e95b06f6b6ed2aa80fab12"),
}
def insist(ok, message):
    if not ok: raise ValueError(message)
def number(x):
    return type(x) in (int,float) and math.isfinite(x) and x>=0
def stat(x):
    return {"n":len(x),"min":round(min(x),6),"mean":round(statistics.mean(x),6),"max":round(max(x),6)} if x else None
def check_sources(f):
    insist(f["schema"]==1 and tuple(f["phase_fields"])==FIELDS,"phase schema/order")
    for name,ids in SOURCES.items():
        insist((f[name]["source"]["ref"],f[name]["source"]["blob"])==ids,"receipt pin")
def inspect_run(run,rows):
    insist(run["returncode"]==0,"failed observation")
    d=run["decode"];insist(d["runs"]>0 and number(d["ms_per_token"]) and d["ms_per_token"]>0 and number(d["tokens_per_second"]) and d["tokens_per_second"]>0,"decode")
    calls=[]
    for raw in run["calls"]:
        insist(len(raw)==len(FIELDS) and all(number(x) for x in raw),"invalid phase values")
        c=dict(zip(FIELDS,raw))
        insist(c["cold"] in (0,1) and c["upload"] in (0,1) and (not c["cold"] or c["upload"]),"cold/upload")
        insist(c["elements"]==rows and c["mismatch"]==0 and c["bf16_crop_diff"]==0,"oracle nonpass")
        insist(abs(c["total_ms"]-sum(c[k] for k in PHASES))<=0.011,"phase closure")
        calls.append(c)
    insist(len(calls)==0 or len(calls)==d["runs"],"incomplete call coverage")
    insist(run["row_checks"]==len(calls)*rows and run["warm_hits"]==sum(not c["cold"] and not c["upload"] for c in calls),"mismatched coverage")
    profiles=run["profile_ms"]
    if profiles is not None:
        insist(len(profiles)==d["runs"] and all(number(x) for x in profiles),"profile coverage")
        if calls:
            for p,c in zip(profiles,calls):
                insist(p+0.011>=c["total_ms"]+c["oracle_ms"],"profile contradicts helper/oracle")
    return calls
def inspect_lane(f,name,layout):
    lane=f[name];t=lane["tensor"];width,rows=t["shape"]
    insist(width%32==0 and t["quant"]==8 and t["storage_span_bytes"]==width//32*34*rows,"Q8 shape/bytes")
    payload={"weights":t["storage_span_bytes"],"activation":width//32*34,"result":rows*4}
    insist((layout["nb"],layout["rows"],layout["weight_bytes"],layout["activation_bytes"],layout["output_bytes"])==(width//32,rows,payload["weights"],payload["activation"],payload["result"]),"compile ABI mismatch")
    insist(layout["grid_x"]==(rows+3)//4 and layout["block_x"]==128 and layout["shared_bytes"]==width//32*38,"compile plan mismatch")
    result={"payload_bytes":payload,"runs":{}}
    callgroups={"cold_or_upload":[],"warm_no_upload":[]}
    for key,run in lane["runs"].items():
        calls=inspect_run(run,rows)
        cold=[c for c in calls if c["cold"] or c["upload"]];warm=[c for c in calls if not c["cold"] and not c["upload"]]
        callgroups["cold_or_upload"].extend(cold);callgroups["warm_no_upload"].extend(warm)
        result["runs"][key]={"decode":run["decode"],"calls":len(calls),"warm_hits":len(warm),"row_checks":run["row_checks"],
          "weight_upload_payload_bytes":sum(c["upload"]*payload["weights"] for c in calls),
          "activation_h2d_payload_bytes":len(calls)*payload["activation"],
          "result_d2h_payload_bytes":len(calls)*payload["result"],
          "warm_weight_source_validation_read_floor_bytes":len(warm)*payload["weights"]}
    for key,group in callgroups.items():
        result[key]={p:stat([c[p] for c in group]) for p in (*PHASES,"total_ms","oracle_ms")}
        result[key]["helper_plus_oracle_ms"]=stat([c["total_ms"]+c["oracle_ms"] for c in group])
        result[key]["note"]="Weight phase includes validation + upload on cold/upload rows; on warm no-upload rows this is host snapshot validation (not PCIe). Sync is host elapsed wait/device execution, not isolated kernel time."
    return result
def match(a,b):
    insist(a["decode"]["runs"]==b["decode"]["runs"] and a["output_sha256"]==b["output_sha256"],"unmatched output/length")
    return {"cpu":a["decode"],"gpu":b["decode"],"relative_tps_pct":round((b["decode"]["tokens_per_second"]/a["decode"]["tokens_per_second"]-1)*100,3)}
def analyze(f):
    check_sources(f);p=f["packed_candidate"]
    insist("no CUDA driver or GPU launch" in p["scope"] and "SM37" in p["sass"] and p["checks"]==12615,"candidate evidence boundary")
    h=inspect_lane(f,"hc",p["layouts"]["hc"])
    q=inspect_lane(f,"qkv",p["layouts"]["qkv0"])
    hr=f["hc"]["runs"];qr=f["qkv"]["runs"]
    insist(all(r["profile_ms"] is None for r in hr.values()),"HC direct CPU operator not established by this receipt")
    h["matched_decode"]={k:match(hr[a],hr[b]) for k,a,b in [("short_cold","cpu","gpu-cold"),("short_warm","cpu-repeat","gpu-warm"),("long_forward","long-cpu","long-gpu-warm"),("long_reverse","reverse-cpu","reverse-gpu-warm")]}
    hc_cpu=statistics.mean(hr[a]["decode"]["tokens_per_second"] for a in ("long-cpu","reverse-cpu"))
    hc_gpu=statistics.mean(hr[a]["decode"]["tokens_per_second"] for a in ("long-gpu-warm","reverse-gpu-warm"))
    h["long_mean_tps"]={"cpu":hc_cpu,"gpu":hc_gpu,"observed_delta_pct":round((hc_gpu/hc_cpu-1)*100,3),"causal_attribution":False}
    h["operator_break_even"]={"cpu_direct_ms":None,"status":"needs matched direct CPU HC profiling; helper plus oracle is a measured lower bound on checked operator elapsed, not a causal speedup"}
    q["matched_decode"]=match(qr["cpu"],qr["gpu-warm"])
    cpu=qr["cpu"]["profile_ms"];gpu=qr["gpu-warm"];calls=inspect_run(gpu,f["qkv"]["tensor"]["shape"][1])
    insist(cpu is not None and gpu["profile_ms"] is not None,"direct operator profiles required")
    obs=[(p,c) for p,c in zip(gpu["profile_ms"],calls) if not c["cold"] and not c["upload"]]
    cpu_max=max(cpu);cpu_min=min(cpu)
    non_sync=[p-c["sync_ms"] for p,c in obs]
    non_sync_non_snapshot=[p-c["sync_ms"]-c["weight_validate_copy_ms"] for p,c in obs]
    q["direct_operator"]={"cpu_ms":stat(cpu),"gpu_warm_checked_ms":stat([p for p,c in obs]),
      "gpu_cold_checked_ms":stat([p for p,c in zip(gpu["profile_ms"],calls) if c["cold"] or c["upload"]]),
      "enclosing_profile_residual_ms":stat([p-c["total_ms"]-c["oracle_ms"] for p,c in obs]),
      "snapshot_plus_oracle_ms":stat([c["weight_validate_copy_ms"]+c["oracle_ms"] for p,c in obs]),
      "kernel_only_zero_sync_floor_ms":stat(non_sync),
      "optimistic_cpu_max_sync_budget_ms":stat([cpu_max-v for v in non_sync]),
      "strict_cpu_min_sync_budget_ms":stat([cpu_min-v for v in non_sync]),
      "joint_snapshot_and_sync_headroom_ms":stat([cpu_max-v for v in non_sync_non_snapshot]),
      "kernel_only_can_break_even":min(non_sync)<cpu_max,
      "note":"Subtractions are counterfactual arithmetic on sequential measured enclosing profiles, not forecasts or approvals to omit validation. Zero sync is deliberately optimistic; it removes the whole host sync wait, not merely kernel instructions. Joint headroom is a maximum combined budget for a new legal snapshot + sync path with other measured phase/residual costs held fixed."}
    return {"schema":1,"source_pins":{n:f[n]["source"] for n in SOURCES},"scope":"observed phase accounting; no new hardware timing",
      "hc":h,"qkv":q,"packed_candidate":{"status":"compile/CPU only, timing unmeasured","checks":p["checks"],"layouts":p["layouts"]},
      "ranked_next_steps":["HC retained checked path: preserve current warm positive matched sequence and measure direct CPU HC; only then compare packed candidate on same exact ABI.",
        "QKV: mandatory host snapshot/custody cost and oracle exceed direct CPU alone; kernel-only improvement cannot break even with measured current path. Preserve checks, co-design valid snapshot/custody and device phase; repeat matched profiling after each independently qualified change.",
        "Packed Q8 candidate: compile/host arithmetic evidence and ABI match only; no launch, performance or occupancy inference."],
      "limits":"Payload lengths are not measured wire traffic; host snapshot read floor is not total memory traffic; no result generalizes to full-model residency, arbitrary workload or multi-die."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("fixture",type=Path);p.add_argument("--out",type=Path);a=p.parse_args()
    result=json.dumps(analyze(json.loads(a.fixture.read_text(encoding="utf-8-sig"))),indent=2)+"\n"
    if a.out:a.out.write_text(result,encoding="utf-8")
    else:print(result,end="")

