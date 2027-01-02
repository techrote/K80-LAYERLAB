#!/usr/bin/env python3
"""Bounded, local-only single-shard CPU completion control. No automatic acquisition."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'compatibility'))
from build import PINS, sha

PROMPT='The capital of France is'
SEED=20261204
FLAGS=['--device','none','--gpu-layers','0','--ctx-size','512','--n-predict','16',
       '--threads','2','--threads-batch','2','--seed',str(SEED),'--temp','0',
       '--no-conversation','--no-display-prompt','--no-context-shift','--no-warmup',
       '--flash-attn','off','--fit','off','--cache-type-k','f16','--cache-type-v','f16']


def require(ok,msg):
    if not ok: raise ValueError(msg)


def prepare(build,model,model_hash,model_id,revision):
    build=Path(build).resolve(); model=Path(model).resolve()
    manifest=build/'layerlab-build.json'; data=json.loads(manifest.read_text())
    require((data['source_commit'],data['source_tree']) in PINS.values() and data['patches']==[],'unrecognized upstream identity')
    require(data['scope']=='build_only' and '-DGGML_CUDA=OFF' in data['flags'] and '-DGGML_CUDA=ON' not in data['flags'],'requires CPU-only build')
    require('-DGGML_BACKEND_DL=OFF' in data['flags'] and '-DLLAMA_USE_SYSTEM_GGML=OFF' in data['flags'],'unverified backend policy')
    artifacts=data['artifacts']; require('llama-completion' in artifacts,'missing completion binary identity')
    require(all(Path(name).name==name for name in artifacts),'invalid artifact path')
    for name,expected in artifacts.items():
        p=build/'bin'/name; require(p.is_file() and sha(p)==expected,'artifact digest mismatch: '+name)
    require(re.fullmatch('[a-f0-9]{64}',model_hash) is not None and bool(model_id) and bool(revision),'exact model identity required')
    require(model.is_file() and 4<model.stat().st_size<=2*1024**3,'single small local GGUF required (max 2 GiB)')
    with model.open('rb') as f: require(f.read(4)==b'GGUF','not GGUF')
    require(sha(model)==model_hash,'model hash mismatch')
    return {'source_commit':data['source_commit'],'source_tree':data['source_tree'],'build_manifest_sha256':sha(manifest),'binary_sha256':artifacts['llama-completion'],'model_id':model_id,'model_revision':revision,'model_sha256':model_hash,'prompt':PROMPT,'seed':SEED,'template':'raw completion, conversation disabled','context_tokens':512,'max_generated_tokens':16,'threads':2,'argv':[str(build/'bin'/'llama-completion'),'--model',str(model),'--prompt',PROMPT,*FLAGS]}


def execute(a):
    require(a.owner_approved_local_cpu,'explicit owner approval for this local model required')
    require(1<=a.max_seconds<=120,'time cap must be 1..120 seconds')
    run=prepare(a.build,a.model,a.sha256,a.model_id,a.revision)
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=False)
    env={'PATH':'/usr/bin:/bin','LANG':'C','LC_ALL':'C','HOME':str(out),'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','CUDA_VISIBLE_DEVICES':'','GGML_BACKEND_PATH':'','LLAMA_CACHE':str(out)}
    run.update({'status':'INCONCLUSIVE','scope':'host_cpu','max_seconds_per_command':a.max_seconds,'help_exit':None,'completion_exit':None})
    try:
        help_run=subprocess.run([run['argv'][0],'--help'],env=env,cwd=out,stdin=subprocess.DEVNULL,capture_output=True,timeout=min(15,a.max_seconds))
        (out/'help.stdout').write_bytes(help_run.stdout); (out/'help.stderr').write_bytes(help_run.stderr); run['help_exit']=help_run.returncode
        text=(help_run.stdout+help_run.stderr).decode('utf-8','replace')
        require(help_run.returncode==0 and all(re.search(r'(?<![\w-])'+re.escape(f)+r'(?![\w-])',text) for f in ['--model','--prompt']),'binary help does not verify expected flags')
        # Flags have mixed arity; verify all long-option tokens independently.
        require(all(re.search(r'(?<![\w-])'+re.escape(f)+r'(?![\w-])',text) for f in FLAGS if f.startswith('--')),'binary help misses required flag')
        with (out/'stdout.txt').open('wb') as stdout,(out/'stderr.txt').open('wb') as stderr:
            result=subprocess.run(run['argv'],env=env,cwd=out,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,timeout=a.max_seconds)
        run['completion_exit']=result.returncode
        require(result.returncode==0,'completion process failed')
        after=prepare(a.build,a.model,a.sha256,a.model_id,a.revision)
        require(all(run[k]==v for k,v in after.items()),'input changed during execution')
        run['status']='INCONCLUSIVE'; run['reason']='Process exit zero only; independently review output/logits, effective CPU backend and actual token count before model PASS.'
    except (ValueError,OSError,subprocess.TimeoutExpired) as e:
        run['status']='FAIL'; run['reason']=str(e)
    finally:
        run['artifact_sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file() and not p.is_symlink()}
        (out/'receipt.local.json').write_text(json.dumps(run,indent=2)+'\n')
    return 0 if run['completion_exit']==0 and run['status']=='INCONCLUSIVE' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build','model','sha256','model-id','revision','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--max-seconds',type=int,default=60); p.add_argument('--owner-approved-local-cpu',action='store_true')
    try: return execute(p.parse_args())
    except (ValueError,OSError,KeyError) as e: print('REFUSED:',e,file=sys.stderr); return 1
if __name__=='__main__': sys.exit(main())
