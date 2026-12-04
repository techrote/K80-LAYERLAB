"""Read-only contract-v1 semantic gate and proposed argv; NEVER executes it."""
import argparse
import bisect
import hashlib
import json
import re
import struct
from pathlib import Path

MEMORY_KEYS={'weights_bytes','kv_bytes','recurrent_bytes','workspace_bytes','reserve_bytes','other_bytes'}


def require(ok, reason):
    if not ok: raise ValueError(reason)


def nat(x):
    require(type(x) is int and x>=0,'expected nonnegative integer bytes or index')
    return x


def identity(x):
    require(isinstance(x,str) and bool(x),'missing identity')
    return x


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def validate(top, plan):
    require(top['schema_version']==plan['schema_version']==1,'schema version')
    require(top['scope'] in ('synthetic','observed'),'invalid scope')
    require(identity(top['topology_id'])==plan['topology_id'] and top['scope']==plan['scope'],'topology/scope mismatch')
    identity(plan['plan_id']); identity(plan['model']['id'])
    if top['scope']=='observed':
        identity(plan['runtime_id']); identity(plan['model']['revision'])
        hashes=plan['model']['shard_sha256']; require(bool(hashes) and all(isinstance(h,str) and re.fullmatch(r'[a-f0-9]{64}',h) for h in hashes),'missing exact model hashes')
    td={identity(d['id']):d for d in top['devices']}; require(len(td)==len(top['devices']),'duplicate topology device')
    links={identity(l['id']) for l in top['links']}; require(len(links)==len(top['links']),'duplicate link')
    require(all(all(l in links for l in d['link_ids']) for d in td.values()),'unknown device link')
    n=nat(plan['model']['decoder_layers']); require(0<n<=10000,'invalid decoder count')
    require(nat(plan['context_tokens'])>0,'empty context')
    used=set(); spans=[]
    for d in plan['devices']:
        alias=d['id']; require(alias in td and alias not in used,'unknown/duplicate device'); used.add(alias)
        require(td[alias]['compute_capability']=='3.7','non-GK210 plan')
        limit=nat(d['budget_bytes']); require(limit<=nat(td[alias]['memory_free_bytes']),'device budget exceeds free bytes')
        require(set(d['memory'])==MEMORY_KEYS,'incomplete or unknown device memory components')
        require(sum(nat(v) for v in d['memory'].values())<=limit,'device memory overflow')
        require(len(d['layers'])<=1,'noncontiguous device assignment')
        for s in d['layers']: spans.append((nat(s['start']),nat(s['end']),alias))
    h=plan['host']; require(nat(h['budget_bytes'])<=nat(top['host']['memory_available_bytes']),'host budget exceeds available')
    names=[identity(t['name']) for t in h['tensors']]; require(len(names)==len(set(names)),'duplicate host tensor')
    require(sum(nat(t['bytes']) for t in h['tensors'])+sum(nat(h[k]) for k in ('workspace_bytes','reserve_bytes','other_bytes'))<=h['budget_bytes'],'host overflow')
    for s in h['layers']: spans.append((nat(s['start']),nat(s['end']),'host'))
    spans.sort(); cursor=0
    for start,end,_ in spans:
        require(start==cursor and start<end<=n,'gap, overlap or invalid interval'); cursor=end
    require(cursor==n,'incomplete layer coverage')
    return spans


def f32(x): return struct.unpack('<f',struct.pack('<f',x))[0]


def predict_assignment(n,ngl,ratios,aliases):
    """Source model of pinned llama-model.cpp, including n_layer_all + 1 output."""
    if ngl==0: return ['host']*(n+1)
    require(len(ratios)==len(aliases) and all(r>0 for r in ratios),'invalid ratios')
    total=0.0; cuts=[]
    for r in ratios:
        total=f32(total+f32(r)); cuts.append(total)
    cuts=[f32(x/total) for x in cuts]
    start=max(n+1-ngl,0); count=min(ngl,n+1)
    result=[]
    for i in range(n+1):
        if i<start or i-start>=count: result.append('host')
        else: result.append(aliases[bisect.bisect_right(cuts,f32(f32(i-start)/count))])
    return result


def propose(top,plan):
    spans=validate(top,plan)
    require(plan['admission']=='FIT_ESTIMATE','plan is not even a fit estimate')
    gpu=[(a,b,c) for a,b,c in spans if c!='host']; n=plan['model']['decoder_layers']
    require(len(gpu)<=6,'more than six GPUs')
    require(not gpu or gpu[-1][1]==n,'GPU layers must be suffix')
    require(not gpu or sum(b-a for a,b,_ in gpu)==n-gpu[0][0],'GPU suffix has host holes')
    mode=plan['mode']; require(mode in ('resident_layers','cpu_only','mixed_cpu_gpu','cpu_ple_gpu_layers'),'unsupported placement mode')
    require((mode=='cpu_only')==not_gpu(gpu),'CPU-only mode conflicts with assignment')
    require(mode not in ('resident_layers','cpu_ple_gpu_layers') or gpu[0][0]==0,'resident mode requires all decoder layers')
    require(plan['cache_dtype']=='f16','only f16 cache proposal')
    aliases=[c for _,_,c in gpu]; ratios=[b-a for a,b,_ in gpu]
    # The pinned source counts output as a layer; include it in the last GPU share.
    # Output allocation must be proven separately before commissioning.
    if ratios: ratios[-1]+=1
    ngl=sum(ratios); predicted=predict_assignment(n,ngl,ratios,aliases)
    expected=[c for a,b,c in spans for _ in range(a,b)]+[aliases[-1] if aliases else 'host']
    require(predicted==expected,'pinned float32 split rule cannot represent exact requested assignment')
    args=['--gpu-layers',str(ngl),'--ctx-size',str(plan['context_tokens']),'--cache-type-k','f16','--cache-type-v','f16','--flash-attn','off','--fit','off']
    if gpu: args+=['--split-mode','layer','--tensor-split',','.join(map(str,ratios))]
    else: args+=['--device','none']
    return {'scope':plan['scope'],'plan_id':plan['plan_id'],'plan_canonical_sha256':digest(plan),'topology_canonical_sha256':digest(top),'runtime_id':plan['runtime_id'],'ordered_aliases':aliases,'decoder_assignment_modelled':predicted[:-1],'input_assignment_modelled':'host','output_assignment_modelled':predicted[-1],'argv_candidate':args,'status':'BLOCKED','reason':'Require exact binary help, operator/model gates, stable alias-to-backend device mapping, explicit output-layer budget and observed tensor placement. PLE binding and implicit CPU fallback not inferred or accepted. No execution authorization.'}


def not_gpu(gpu): return not bool(gpu)


def staged_copy(src,dst,chunk):
    """Synthetic byte copy with bounded staging, two legs; not PCIe telemetry."""
    require(type(chunk) is int and chunk>0,'invalid staging size'); require(len(src)==len(dst),'copy length mismatch')
    calls=0
    for i in range(0,len(src),chunk):
        stage=bytes(src[i:i+chunk]); dst[i:i+len(stage)]=stage; calls+=1
    return {'logical_bytes':len(src),'modelled_leg_bytes':[len(src),len(src)],'modelled_copy_count':2*calls,'observed_wire_bytes':None,'observed_copy_count':None,'scope':'synthetic'}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('topology',type=Path); p.add_argument('plan',type=Path); a=p.parse_args()
    top,plan=(json.loads(x.read_text()) for x in (a.topology,a.plan))
    print(json.dumps(propose(top,plan),indent=2))
if __name__=='__main__': main()
