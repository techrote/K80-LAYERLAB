"""Owner-local launch adapter. No guessed flags; never runs from a synthetic plan."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from layerlab import (ROOT, SHA, REV, bounded, digest, filehash, integer, private_write,
                      read_json, require, validate_plan, verify_artifacts, dense_kv_floor)

# Only finite local CLI roles. Names are candidate aliases, never capability claims.
ROLES={'model':('-m','--model'),'context':('-c','--ctx-size'),'tokens':('-n','--n-predict'),
       'seed':('--seed','-s'),'prompt':('-p','--prompt'),'temperature':('--temp',),
       'cache_k':('--cache-type-k','-ctk'),'cache_v':('--cache-type-v','-ctv')}
PLACEMENT={'-ngl','--n-gpu-layers','--split-mode','--tensor-split','--device','--main-gpu','-ot','--override-tensor','--ple'}
STAGES=('host','cpu-control','one-card','single-gpu','dual-gpu','x1','four-gpu','six-gpu','conventional-moe','qwen4')


def recipe(t,p,m,rt,fabric,directory,binary,prompt,limits):
    verified=verify_artifacts(m,directory)
    require(t['scope']=='observed','synthetic topology cannot launch')
    require(rt['local_only'] is True and rt['status']=='PASS' and REV.fullmatch(rt['source_commit']),'runtime not qualified')
    require(SHA.fullmatch(rt['binary_sha256']) and filehash(binary)==rt['binary_sha256'],'runtime binary mismatch')
    require(p['runtime_id']==rt['build_id'],'build mismatch')
    result=validate_plan(t,p,verified['model'],rt['build_id'],limits['context'],limits['cache'])
    for k,v in {'plan_sha256':result['plan_sha256'],'topology_sha256':result['topology_sha256'],
                'manifest_sha256':verified['manifest_sha256'],'runtime_id':rt['build_id'],'runtime_receipt_sha256':digest(rt)}.items():
        require(fabric[k]==v,'Fabric binding mismatch: '+k)
    require(fabric['status']=='PASS' and fabric['graph_budget_reviewed'] is True,'missing graph-specific budget review')
    require(p['mode'] in ('resident_layers','cpu_only'),'host-assisted flags/residency require separate reviewed adapter')
    require(all(a['role']!='ple' for a in m['artifacts']),'PLE execution adapter BLOCKED')
    # Floor only; workspace and unusual cache dimensions remain governed by the reviewed Fabric receipt.
    names={a['name'] for a in m['artifacts'] if a['role']=='decoder'}
    dec=[a for a in verified['verified'] if a['name'] in names]
    weight_floor=sum(a['tensor_bytes'] for a in dec)
    weight_alloc=sum(d['memory']['weights_bytes'] for d in p['devices'])+sum(x['bytes'] for x in p['host']['tensors'])
    require(weight_alloc>=weight_floor,'total weight allocation below GGUF tensor bytes')
    kv=dense_kv_floor(dec[0]['metadata'],limits['context'],limits['cache'])
    for d in p['devices']:
        require(d['memory']['kv_bytes']>=kv*sum(s['end']-s['start'] for s in d['layers']),'device cache below dense floor')
    if p['host']['layers']:
        require(sum(x['bytes'] for x in p['host']['tensors'])>=weight_floor+kv*m['decoder_layers'],'host weight/cache floor')
    n=integer(limits['tokens'],'output limit',1,128); sec=integer(limits['seconds'],'wall limit',1,120)
    seed=integer(limits['seed'],'seed',0,2**31-1)
    require(isinstance(prompt,str) and 0<len(prompt.encode())<=8192,'prompt limit')
    flags=rt['verified_roles']; require(set(flags)==set(ROLES),'incomplete runtime CLI evidence')
    require(all(flags[k] in ROLES[k] for k in ROLES),'unreviewed CLI role')
    place=fabric['placement_options']; args=[]; seen=set()
    for opt in place:
        flag,value=opt['flag'],opt['value']
        require(flag in PLACEMENT and flag in rt['verified_placement_flags'] and flag not in seen,'unverified/duplicate placement option')
        seen.add(flag); require(isinstance(value,str) and 0<len(value)<=1024 and not value.startswith('-') and '\x00' not in value,'invalid option value')
        require(flag not in ('-ot','--override-tensor','--ple'),'host-assisted option BLOCKED')
        args.extend([flag,value])
    require(len(seen & {'-ngl','--n-gpu-layers'})==1,'explicit GPU layer count required')
    count=sum(s['end']-s['start'] for d in p['devices'] for s in d['layers'])
    require(next(int(x['value']) for x in place if x['flag'] in ('-ngl','--n-gpu-layers'))==count,'GPU layer count mismatch')
    if count: require(fabric['device_order']==[d['id'] for d in p['devices']] and all(d['ordinal'] is not None for d in t['devices'] if d['id'] in fabric['device_order']),'CUDA device order not observed')
    first=next(a['name'] for a in m['artifacts'] if a['role']=='decoder')
    values={'model':str((Path(directory)/first).resolve()),'context':str(limits['context']),'tokens':str(n),
            'seed':str(seed),'prompt':prompt,'temperature':'0','cache_k':limits['cache'],'cache_v':limits['cache']}
    argv=[str(Path(binary).resolve())]+[x for k,v in values.items() for x in (flags[k],v)]+args
    match={'manifest':verified['manifest_sha256'],'runtime':digest(rt),'prompt_sha256':digest(prompt),
           'context':limits['context'],'cache':limits['cache'],'seed':seed,'tokens':n,'temperature':0}
    return {'argv':argv,'device_count':len(p['devices']),'mode':p['mode'],'seconds':sec,'max_tokens':n,'match_id':digest(match),'plan_sha256':digest(p),
            'topology_sha256':digest(t),'runtime_sha256':rt['binary_sha256'],'manifest_sha256':verified['manifest_sha256'],
            'status':'HOLD','reason':'Owner stage approval and independent runtime observation required.'}


def run_one(r, approval, outdir):
    """Call only with a freshly revalidated recipe; never auto-progress or retry."""
    require(approval['recipe_sha256']==digest(r) and approval['stage'] in ('cpu-control','single-gpu','dual-gpu','x1','four-gpu','six-gpu') and approval['owner_approved'] is True,'owner approval mismatch')
    stage=approval['stage']; expected={'cpu-control':(0,), 'single-gpu':(1,), 'dual-gpu':(2,), 'x1':(1,2), 'four-gpu':(4,), 'six-gpu':(6,)}
    require(r['device_count'] in expected[stage],'stage/device count mismatch')
    require((stage=='cpu-control')==(r['mode']=='cpu_only'),'stage/mode mismatch')
    if stage=='x1': require(approval['negotiated_x1_reviewed'] is True,'x1 review absent')
    idx=STAGES.index(stage); prior=approval['prior_gates']
    require(all(prior.get(s)=='PASS' for s in STAGES[:idx]),'earlier stage not passed')
    require(approval['power_airflow_reviewed'] is True and approval['abort_monitor_present'] is True,'safety review absent')
    path=Path(outdir).resolve(); require(not path.is_relative_to(ROOT),'private output must be outside repo')
    path.mkdir(mode=0o700,parents=True,exist_ok=True); require(path.stat().st_mode & 0o077==0,'private output mode')
    require(filehash(r['argv'][0])==r['runtime_sha256'],'runtime changed')
    run_id=approval['run_id']; require(isinstance(run_id,str) and 1<=len(run_id)<=64 and all(c in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in run_id),'unsafe run ID')
    # Reserve before invocation so repeated approvals cannot silently overwrite or rerun a receipt.
    private_write(path/('reservation-'+run_id+'.json'),{'recipe_sha256':digest(r),'stage':stage})
    outcome=bounded(r['argv'],r['seconds']); private_write(path/('run-'+run_id+'.json'),{'recipe':r,'outcome':outcome})
    return {'status':'INCONCLUSIVE' if outcome['state']=='ok' else 'FAIL','process_state':outcome['state'],'exit':outcome['exit'],
            'match_id':r['match_id'],'wall_seconds':outcome['seconds'],'reason':'Process evidence only; validate output, measured allocations and transport separately.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('bundle'); ap.add_argument('--approval'); ap.add_argument('--private-output'); ap.add_argument('--approve-run',action='store_true')
    ns=ap.parse_args(); b=read_json(ns.bundle)
    try:
        r=recipe(*(b[k] for k in ('topology','plan','manifest','runtime','fabric','directory','binary','prompt','limits')))
        if ns.approve_run:
            require(ns.approval and ns.private_output,'approval and private output required'); print(json.dumps(run_one(r,read_json(ns.approval),ns.private_output),indent=2))
        else:
            print(json.dumps({'status':'HOLD','recipe_sha256':digest(r),'match_id':r['match_id'],'reason':r['reason']},indent=2))
    except (ValueError,KeyError,TypeError,OSError) as e: ap.exit(2,'BLOCKED: '+str(e)+'\n')


if __name__=='__main__': main()
