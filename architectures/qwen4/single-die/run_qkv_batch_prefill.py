import argparse,hashlib,json,os,pathlib,subprocess,time,re
p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True,type=pathlib.Path);p.add_argument("--model",required=True,type=pathlib.Path);p.add_argument("--cubin",required=True,type=pathlib.Path);p.add_argument("--output",required=True,type=pathlib.Path);p.add_argument("--mode",choices=("cpu","gpu"),required=True);a=p.parse_args()
assert not a.output.exists();assert a.model.stat().st_size==35763094048
assert hashlib.sha256(a.cubin.read_bytes()).hexdigest()=="4a52777e727f171e8f4287ff31002fb77c9f404f35e3368e2f1fbce2e6d14496"
a.output.mkdir()
env=os.environ.copy();env.pop("K80_SINGLE_PTX",None);env.pop("K80_SINGLE_COLD",None);env["K80_SINGLE_TARGET"]="qkv0";env["K80_QKV_PROFILE"]="1"
if a.mode=="gpu":env["K80_SINGLE_PTX"]=str(a.cubin.resolve())
cmd=[str((a.run_dir/"llama-completion.exe").resolve()),"-m",str(a.model.resolve()),"-ngl","0","-t","12","-tb","12","-c","128","-n","4","-b","4","-ub","4","--temp","0","-s","42","-no-cnv","--no-display-prompt","--color","off","--no-warmup","-p","The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is"]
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
relevant=[s for s in lines if "K80_SINGLE" in s or "K80_QKV profile" in s or "eval time" in s or "ubatch" in s]
profiles=[s for s in relevant if "K80_QKV profile" in s]
receipt=dict(mode=a.mode,returncode=proc.returncode,samples=samples,elapsed=time.monotonic()-start,cmd=cmd,stdout_sha256=hashlib.sha256((a.output/"stdout").read_bytes()).hexdigest(),selected_log=relevant)
(a.output/"receipt.json").write_text(json.dumps(receipt,indent=2))
print("\n".join(relevant),flush=True)
assert proc.returncode==0
assert profiles and all(re.search(r"batch=(2|4) ",s) for s in profiles), "no actual eligible independent prefill projection columns"
if a.mode=="cpu":assert not any("K80_SINGLE" in s for s in relevant)
else:
 calls=[s for s in relevant if "K80_SINGLE executed" in s];oracles=[s for s in relevant if "K80_SINGLE operator=" in s]
 assert len(calls)==len(oracles)==len(profiles) and calls
 for s in oracles:
  b=int(re.search(r"batch=(\d+)",s)[1]);n=int(re.search(r"elements=(\d+)",s)[1]);assert b in (2,4) and n==12288*b and "mismatch=0 " in s and "bf16_crop_diff=0 " in s
 assert any("cold=0 upload=0" in s for s in calls)

