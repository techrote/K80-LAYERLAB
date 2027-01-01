import argparse,os,pathlib,subprocess,json,time,hashlib,re
p=argparse.ArgumentParser();p.add_argument("--run-dir",type=pathlib.Path,required=True);p.add_argument("--model",type=pathlib.Path,required=True);p.add_argument("--output",type=pathlib.Path,required=True);p.add_argument("--prompt",required=True);p.add_argument("--tokens",type=int,default=32);a=p.parse_args()
assert not a.output.exists() and 4<=a.tokens<=64
assert a.model.stat().st_size==35763094048;a.output.mkdir()
env=os.environ.copy()
for k in ("K80_SINGLE_PTX","K80_SINGLE_COLD","K80_SINGLE_TARGET","K80_QKV_PROFILE","K80_HC_PROFILE"):env.pop(k,None)
env["K80_EXPERT_ROUTE"]="1"
cmd=[str((a.run_dir/"llama-completion.exe").resolve()),"-m",str(a.model.resolve()),"-ngl","0","-t","12","-tb","12","-c","256","-n",str(a.tokens),"-b","128","-ub","128","--temp","0","-s","42","-no-cnv","--no-display-prompt","--color","off","--no-warmup","-p",a.prompt]
start=time.monotonic()
with (a.output/"stdout").open("wb") as out,(a.output/"stderr").open("wb") as err:
 proc=subprocess.Popen(cmd,cwd=a.run_dir,env=env,stdout=out,stderr=err)
 try:proc.wait(timeout=180)
 except BaseException:proc.kill();proc.wait();raise
log=(a.output/"stderr").read_text(errors="replace")
routes=[s for s in log.splitlines() if s.startswith("K80_ROUTE ")]
perf=[s for s in log.splitlines() if "eval time" in s]
assert proc.returncode==0 and routes
(a.output/"receipt.json").write_text(json.dumps(dict(mode="CPU decode routing",returncode=proc.returncode,prompt=a.prompt,requested_tokens=a.tokens,elapsed=time.monotonic()-start,stdout_sha256=hashlib.sha256((a.output/"stdout").read_bytes()).hexdigest(),route_rows=len(routes),perf=perf),indent=2))
print("route rows",len(routes),"perf",perf,flush=True)

