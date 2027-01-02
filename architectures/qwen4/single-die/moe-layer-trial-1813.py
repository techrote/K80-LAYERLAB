import argparse,hashlib,json,os,pathlib,subprocess,time,re
p=argparse.ArgumentParser()
p.add_argument("--run-dir",required=True,type=pathlib.Path);p.add_argument("--model",required=True,type=pathlib.Path);p.add_argument("--output",required=True,type=pathlib.Path);p.add_argument("--prompt",required=True)
p.add_argument("--mode",choices=("cpu","gpu"),required=True);p.add_argument("--cubin",type=pathlib.Path)
a=p.parse_args()
assert a.model.stat().st_size==35763094048 and not a.output.exists()
a.output.mkdir()
env=os.environ.copy()
for k in tuple(env):
 if k.startswith("K80_"):env.pop(k,None)
env["K80_MOE_LAYER_CPU"]="1"
if a.mode=="gpu":
 assert a.cubin and a.cubin.is_file()
 env["K80_GROUP_PTX"]=str(a.cubin.resolve())
cmd=[str(a.run_dir/"llama-completion.exe"),"-m",str(a.model),"-ngl","0","-t","12","-tb","12","-c","256","-n","32","-b","128","-ub","128","--temp","0","-s","42","-no-cnv","--no-display-prompt","--color","off","--no-warmup","-p",a.prompt]
def tele():
 rows=[r.split(", ") for r in subprocess.check_output(["nvidia-smi","--query-gpu=pci.bus_id,name,temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).splitlines() if "Tesla K80" in r]
 if len(rows)!=2 or not any("0B:00.0" in r[0] for r in rows) or not any("0C:00.0" in r[0] for r in rows) or any(int(r[2])>=80 or (int(r[3])>0 and (a.mode=="cpu" or "0C:00.0" in r[0])) for r in rows):raise RuntimeError(f"guard {rows}")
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
rows=[s for s in lines if s.startswith("K80_MOE_LAYER ")]
grp=[s for s in lines if s.startswith("K80_GROUP ")]
receipt=dict(group=grp,mode=a.mode,returncode=proc.returncode,samples=samples,elapsed=time.monotonic()-start,stdout_sha256=hashlib.sha256((a.output/"stdout").read_bytes()).hexdigest(),profile_sha256=hashlib.sha256("\n".join(rows).encode()).hexdigest(),rows=rows,perf=[s for s in lines if "eval time" in s])
(a.output/"receipt.json").write_text(json.dumps(receipt,indent=2))
print("rows",len(rows),"invalid",sum("invalid" in s for s in rows),"return",proc.returncode,"SHA",receipt["stdout_sha256"],flush=True)
print("\n".join(rows[:3]+rows[-3:]+grp[:4]+grp[-4:]+receipt["perf"]),flush=True)
assert proc.returncode==0 and rows and not any("invalid" in s for s in rows)

if a.mode=="gpu":
 calls=[s for s in grp if s.startswith("K80_GROUP executed")]
 oracle=[s for s in grp if s.startswith("K80_GROUP oracle")]
 assert len(calls)==len(oracle)==31 and not any("failure" in s for s in grp)
 assert all("elements=16384" in s and "mismatch=0 " in s and "bf16_crop_diff=0 " in s for s in oracle)
 assert sum("cold=1 upload=1" in s for s in calls)==1 and sum("cold=0 upload=0" in s for s in calls)==30
else: assert not grp
