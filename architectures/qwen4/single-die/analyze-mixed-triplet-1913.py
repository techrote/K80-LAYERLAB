from pathlib import Path
import hashlib,base64,json,re,statistics,difflib,math,sys
d=Path(sys.argv[1]).resolve()
old=d.parent/"run-moe-group-down-1813"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stat(a): return {k:round(v,6) for k,v in zip(("min","median","max"),(min(a),statistics.median(a),max(a)))}
def fields(line): return dict(re.findall(r"(\w+)=([^ ]+)",line))
def read(run):
 p=d/run/"receipt.json";r=json.loads(p.read_text())
 r["receipt_sha256"]=sha(p)
 assert r["returncode"]==0 and r["stdout_sha256"]==sha(d/run/"stdout")
 return r
def profile(r):
 rs=[fields(line) for line in r["rows"]]
 assert len(rs)==1241 and rs[0]["layer"]=="39"
 rs=rs[1:]
 assert all([int(x["layer"]) for x in rs[i:i+40]]==list(range(40)) for i in range(0,len(rs),40))
 assert all(x["nodes"]=="12" and len(set(x["ids"].split(",")))==8 for x in rs)
 return rs
def pair(cpu,gpu):
 c,g=read(cpu),read(gpu);cr,gr=profile(c),profile(g)
 assert [(x["layer"],x["ids"],x["quant"]) for x in cr]==[(x["layer"],x["ids"],x["quant"]) for x in gr]
 assert c["stdout_sha256"]==g["stdout_sha256"]
 assert not c["group"]
 cc=[x for x in cr if x["layer"]=="38"];gg=[x for x in gr if x["layer"]=="38"]
 calls=[fields(x) for x in g["group"] if x.startswith("K80_MIXED executed")]
 oracle=[fields(x) for x in g["group"] if x.startswith("K80_MIXED oracle")]
 refusals=[x for x in g["group"] if x.startswith("K80_MIXED shape refusal")]
 assert len(calls)==len(oracle)==93 and len(refusals)==3
 for i,(x,y) in enumerate(zip(calls,oracle)):
  b=i%3
  assert int(x["bank"])==int(y["bank"])==b and x["pci"]=="0000:0B:00.0"
  assert int(y["elements"])==(16384 if b==2 else 4096) and y["mismatch"]==y["bf16_crop_diff"]=="0"
  assert (int(x["cold"]),int(x["upload"]))==((1,1) if i<3 else (0,0))
  assert tuple(int(x[k]) for k in ("xrows","weights","activation","output"))==((8,285212672,4384,65536) if b==2 else (1,220200960,18720,16384))
 assert all(math.isfinite(float(x["max_abs"])) and float(x["max_abs"])>=0 for x in oracle)
 samples=g["samples"]
 for frame in samples:
  assert len(frame)==2 and all(int(row[2])<80 for row in frame)
  for row in frame:
   if "0C:00.0" in row[0]: assert int(row[3])==0 and int(row[4])==9
 assert all(int(row[4])==9 for row in samples[-1])
 route_blob="\n".join(x["layer"]+":"+x["ids"]+":"+x["quant"] for x in cr).encode()
 same=dict(route_rows=len(cr),ordered_route_sha256=hashlib.sha256(route_blob).hexdigest(),stdout_sha256=c["stdout_sha256"])
 summary=dict(matched=same,cpu_receipt_sha256=c["receipt_sha256"],gpu_receipt_sha256=g["receipt_sha256"],cpu_perf=c["perf"],gpu_perf=g["perf"],
    selected_layer38_cpu=cc,selected_layer38_gpu=gg,actual_group_logs=g["group"],oracle_values=sum(int(x["elements"]) for x in oracle),
    max_abs=max(float(x["max_abs"]) for x in oracle),cold_bank_uploads=3,warm_zero_weight_uploads=90,
    temperatures={bus:max(int(row[2]) for frame in samples for row in frame if bus in row[0]) for bus in ("0B:00.0","0C:00.0")},
    reported_memory_peak_mib={bus:max(int(row[4]) for frame in samples for row in frame if bus in row[0]) for bus in ("0B:00.0","0C:00.0")},
    sibling_idle_all_samples=True,final_both_mib=9,telemetry_samples=len(samples),
    cpu_warm={k:stat([float(x[k]) for x in cc[1:]]) for k in ("gate_ms","up_ms","down_ms","total_ms")},
    gpu_warm={k:stat([float(x[k]) for x in gg[1:]]) for k in ("gate_ms","up_ms","down_ms","total_ms")},
    per_bank_warm=[dict(bank=b,**{k:stat([float(x[k]) for x in calls[3:] if int(x["bank"])==b]) for k in ("weight_validate_copy_ms","activation_copy_ms","sync_ms","output_copy_ms","total_ms")},oracle_ms=stat([float(x["oracle_ms"]) for x in oracle[3:] if int(x["bank"])==b])) for b in range(3)])
 return summary
p=pair("trial-cpu","trial-gpu");q=pair("holdout-cpu","holdout-gpu")
comp=json.loads((d/"native-compile/compile-receipt.json").read_text())
comp["ptxas_log"]=comp["ptxas_log"].replace(str(d/"native-compile")+"\\","")
scope="actual layer38 eight-selected gate/up Q6_K x Q8_K and down Q8_0 x Q8_0 in separate checked resident launches; CPU SwiGLU, down packing, weighted join, router and shared experts unchanged; no prefill offload, no fused whole device layer, no speed promotion"
ev=dict(scope=scope,base="f461c23893b0dcb6d31c541ca3a7d8c61ccd07d5",model_filename="Qwen4-35B-A3B-Q4_K_M.gguf",model_bytes=35763094048,donor_preimages={n:sha(old/n) for n in ("ggml-cpu.c","k80-single.h")},candidate_sha256={n:sha(d/n) for n in ("ggml-cpu.c","k80-single.h","ggml-cpu.dll","q6q8-mixed-1913.cu","layer-trial.py","compile-mixed.py","build-isolated.py")},compile=comp,coding=p,visual_holdout=q,
  bank_bytes=[220200960,220200960,285212672],raw_total_bank_bytes=725614592,per_token_activation_h2d_bytes=41824,per_token_output_d2h_bytes=98304,per_token_selected_weight_validation_bytes=22675456,total_oracle_values=p["oracle_values"]+q["oracle_values"],
  model_sha256="not reread; exact existing filename and checked byte size, same isolated process model and matched route/output evidence only")
patch=[]
for name in ("ggml-cpu.c","k80-single.h"):
 patch.extend(difflib.unified_diff((old/name).read_text().splitlines(keepends=True),(d/name).read_text().splitlines(keepends=True),fromfile="a/"+name,tofile="b/"+name))
(d/"moe-mixed-triplet-1913.patch").write_bytes("".join(patch).encode())
(d/"evidence.json").write_bytes((json.dumps(ev,separators=(",",":"))+"\n").encode())
print(json.dumps({k:{x:v[x] for x in ("oracle_values","max_abs","temperatures","reported_memory_peak_mib","cpu_warm","gpu_warm","cpu_perf","gpu_perf","matched","per_bank_warm")} for k,v in [("coding",p),("visual",q)]},indent=2))
