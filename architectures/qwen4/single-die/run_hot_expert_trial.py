import argparse,hashlib,json,os,pathlib,subprocess,time,re
p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True,type=pathlib.Path);p.add_argument("--model",required=True,type=pathlib.Path);p.add_argument("--cubin",required=True,type=pathlib.Path);p.add_argument("--output",required=True,type=pathlib.Path);p.add_argument("--mode",choices=("cpu","gpu"),required=True);p.add_argument("--prompt",required=True);a=p.parse_args()
assert not a.output.exists() and a.model.stat().st_size==35763094048
assert hashlib.sha256(a.cubin.read_bytes()).hexdigest()=="b2bbb4928f799b249bbb258b220e93a85c98f7a26c25f5987bf38e1d11cb0d75"
a.output.mkdir()
env=os.environ.copy()
for k in ("K80_SINGLE_PTX","K80_SINGLE_COLD","K80_SINGLE_TARGET","K80_QKV_PROFILE","K80_HC_PROFILE","K80_HOT_PTX"):env.pop(k,None)
env.update(K80_EXPERT_ROUTE="1",K80_HOT_PROFILE="1",K80_HOT_TENSOR="blk.38.ffn_down_exps.weight",K80_HOT_EXPERT="88")
if a.mode=="gpu":env["K80_HOT_PTX"]=str(a.cubin.resolve())
cmd=[str((a.run_dir/"llama-completion.exe").resolve()),"-m",str(a.model.resolve()),"-ngl","0","-t","12","-tb","12","-c","256","-n","32","-b","128","-ub","128","--temp","0","-s","42","-no-cnv","--no-display-prompt","--color","off","--no-warmup","-p",a.prompt]
def tele():
 rows=[r.split(", ") for r in subprocess.check_output(["nvidia-smi","--query-gpu=pci.bus_id,name,temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).splitlines() if "Tesla K80" in r]
 if len(rows)!=2 or not any("0B:00.0" in r[0] for r in rows) or not any("0C:00.0" in r[0] for r in rows) or any(int(r[2])>=80 for r in rows) or any(int(r[3])>0 for r in rows if "0C:00.0" in r[0]):raise RuntimeError(f"guard {rows}")
 return rows
samples=[tele()];start=time.monotonic()
with (a.output/"stdout").open("wb") as out,(a.output/"stderr").open("wb") as err:
 proc=subprocess.Popen(cmd,cwd=a.run_dir,env=env,stdout=out,stderr=err)
 try:
  while proc.poll() is None:
   samples.append(tele())
   if time.monotonic()-start>180:raise RuntimeError("bounded timeout")
   time.sleep(1)
 except BaseException:proc.kill();proc.wait();raise
samples.append(tele())
lines=(a.output/"stderr").read_text(errors="replace").splitlines()
relevant=[s for s in lines if "K80_SINGLE" in s or "K80_HOT " in s or "eval time" in s]
profile=[s for s in relevant if "K80_HOT profile" in s];route=[s for s in lines if s.startswith("K80_ROUTE")]
selected=[s for s in route if s.startswith("K80_ROUTE tensor=blk.38.ffn_down_exps.weight ") and 88 in list(map(int,s.split("ids=")[1].split(",")))]
receipt=dict(mode=a.mode,returncode=proc.returncode,samples=samples,elapsed=time.monotonic()-start,cmd=cmd,stdout_sha256=hashlib.sha256((a.output/"stdout").read_bytes()).hexdigest(),route_sha256=hashlib.sha256("\n".join(route).encode()).hexdigest(),route_rows=len(route),selected_actual_route_hits=len(selected),selected_log=relevant)
(a.output/"receipt.json").write_text(json.dumps(receipt,indent=2))
print("route hits",len(selected),"profiles",len(profile),"returncode",proc.returncode)
print("\n".join(relevant),flush=True)
assert proc.returncode==0
assert len(profile)==len(selected), "selected router route did not traverse generic expert or timing hook"
if a.mode=="cpu":assert all("gpu=0" in s for s in profile) and not any("K80_SINGLE" in s for s in relevant)
elif not selected:
 assert not any("K80_SINGLE" in s or "K80_HOT" in s for s in relevant)
else:
 calls=[s for s in relevant if "K80_SINGLE executed" in s];oracles=[s for s in relevant if "K80_HOT oracle" in s]
 assert len(calls)==len(oracles)==len(profile) and len(profile)>1
 assert all("gpu=1" in s for s in profile) and all("elements=2048" in s and "mismatch=0 " in s and "bf16_crop_diff=0 " in s for s in oracles)
 assert sum("cold=1 upload=1" in s for s in calls)==1 and sum("cold=0 upload=0" in s for s in calls)==len(calls)-1


