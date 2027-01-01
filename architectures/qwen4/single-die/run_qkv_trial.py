"""Bounded single-die Qwen4 comparative trial. Run only when host/model workload is available."""
import argparse, hashlib, json, os, pathlib, subprocess, time
p=argparse.ArgumentParser()
p.add_argument("--run-dir",required=True,type=pathlib.Path)
p.add_argument("--model",required=True,type=pathlib.Path)
p.add_argument("--ptx",required=True,type=pathlib.Path)
p.add_argument("--output",required=True,type=pathlib.Path)
p.add_argument("--mode",choices=("cpu","gpu-cold","gpu-warm"),required=True)
p.add_argument("--tokens",type=int,default=4)
p.add_argument("--threads",type=int,default=12)
a=p.parse_args()
assert 2 <= a.tokens <= 32 and 1 <= a.threads <= 18
assert not a.output.exists(), "Use a fresh output directory"
a.output.mkdir(parents=True)
env=os.environ.copy()
env.pop("K80_SINGLE_PTX",None);env.pop("K80_SINGLE_COLD",None)
env["K80_SINGLE_TARGET"]="qkv0";env["K80_QKV_PROFILE"]="1"
if a.mode!="cpu":env["K80_SINGLE_PTX"]=str(a.ptx.resolve())
if a.mode=="gpu-cold":env["K80_SINGLE_COLD"]="1"
cmd=[str((a.run_dir/"llama-completion.exe").resolve()),"-m",str(a.model.resolve()),"-ngl","0","-t",str(a.threads),"-tb",str(a.threads),"-c","128","-n",str(a.tokens),"--temp","0","-s","42","-no-cnv","--no-display-prompt","--color","off","--no-warmup","-p","The capital of France is"]
def tele():
    rows=[x.split(", ") for x in subprocess.check_output(["nvidia-smi","--query-gpu=index,pci.bus_id,name,temperature.gpu,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=5).splitlines() if "Tesla K80" in x]
    if len(rows)!=2 or not any(x[1].upper()=="00000000:0B:00.0" for x in rows) or any(int(x[3])>=80 for x in rows):raise RuntimeError(f"thermal/device guard: {rows}")
    return rows
samples=[tele()];start=time.monotonic()
with (a.output/"stdout").open("wb") as out,(a.output/"stderr").open("wb") as err:
    proc=subprocess.Popen(cmd,cwd=a.run_dir,env=env,stdout=out,stderr=err)
    try:
        while proc.poll() is None:
            samples.append(tele())
            if time.monotonic()-start>180:raise RuntimeError("bounded trial timeout")
            time.sleep(1)
    except BaseException:proc.kill();proc.wait();raise
samples.append(tele())
log=(a.output/"stderr").read_text(errors="replace");lines=[x for x in log.splitlines() if "K80_SINGLE" in x or "K80_QKV profile" in x or "eval time" in x]
receipt=dict(mode=a.mode,returncode=proc.returncode,elapsed=time.monotonic()-start,cmd=cmd,samples=samples,stdout_sha256=hashlib.sha256((a.output/"stdout").read_bytes()).hexdigest(),selected_log=lines)
(a.output/"receipt.json").write_text(json.dumps(receipt,indent=2))
assert proc.returncode==0
assert sum("K80_QKV profile" in x for x in lines)==a.tokens-1
if a.mode=="cpu":assert "K80_SINGLE" not in log
else:
    assert sum("K80_SINGLE executed" in x for x in lines)==a.tokens-1
    assert sum("mismatch=0" in x and "elements=12288" in x and "operator=blk.0.attn_qkv_gate.weight" in x for x in lines)==a.tokens-1
    if a.mode=="gpu-warm":assert any("cold=0 upload=0" in x for x in lines)
    else:assert all("cold=1 upload=1" in x for x in lines if "K80_SINGLE executed" in x)
