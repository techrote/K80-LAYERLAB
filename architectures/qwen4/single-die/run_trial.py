import os, sys, pathlib, subprocess, time, json, hashlib
root=pathlib.Path(r'Z:\Qwen-Research\llama-b13877-k80-single')
run=root/'run-single'
exe=run/'llama-completion.exe'
model=pathlib.Path(r'Z:\Qwen4-35B-A3B\Qwen4-35B-A3B-Q4_K_M.gguf')
smi=pathlib.Path(r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe')
cmd=[str(exe),'-m',str(model),'-ngl','0','-t','12','-tb','12','-c','128','-n','4','--temp','0','-s','42','-no-cnv','--no-display-prompt','--color','off','--no-warmup','-p','The capital of France is']
mode=sys.argv[1]
env=os.environ.copy();env.pop('K80_SINGLE_PTX',None)
if mode=='gpu':env['K80_SINGLE_PTX']=str(root/'ggml/src/ggml-cpu/k80-single.ptx')
def telemetry():
 r=subprocess.run([str(smi),'--query-gpu=index,pci.bus_id,name,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
 rows=[x.split(', ') for x in r.stdout.strip().splitlines() if 'Tesla K80' in x]
 if len(rows)!=2 or any(int(x[3])>=80 for x in rows):raise RuntimeError(f'thermal or telemetry guard: {rows}')
 return rows
start=time.monotonic();samples=[]
with (run/f'{mode}.out').open('wb') as out,(run/f'{mode}.err').open('wb') as err:
 p=subprocess.Popen(cmd,cwd=run,env=env,stdout=out,stderr=err)
 try:
  while p.poll() is None:
   if mode=='gpu':samples.append(dict(elapsed=time.monotonic()-start,gpu=telemetry()))
   if time.monotonic()-start>180:raise RuntimeError('bounded inference trial timeout')
   time.sleep(1)
 except BaseException:
  p.kill();p.wait();raise
rc=p.returncode
result=dict(mode=mode,returncode=rc,elapsed=time.monotonic()-start,cmd=cmd,samples=samples,stdout_sha256=hashlib.sha256((run/f'{mode}.out').read_bytes()).hexdigest(),stderr_sha256=hashlib.sha256((run/f'{mode}.err').read_bytes()).hexdigest())
(run/f'{mode}.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
print((run/f'{mode}.out').read_text(errors='replace'))
print('\n'.join(x for x in (run/f'{mode}.err').read_text(errors='replace').splitlines() if 'K80_SINGLE' in x or 'eval time' in x or 'error' in x.lower() or 'loaded' in x.lower())[-6000:])
sys.exit(rc)

