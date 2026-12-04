"""Read-only v1 plan validator and proposed launch arguments; NEVER executes them."""
import argparse
import hashlib
import json
from pathlib import Path


def require(ok, reason):
    if not ok: raise ValueError(reason)


def nat(x):
    require(type(x) is int and x>=0,'expected nonnegative integer bytes or index')
    return x


def validate(top, plan):
    require(top['schema_version']==plan['schema_version']==1,'schema version')
    require(top['topology_id']==plan['topology_id'] and top['scope']==plan['scope'],'topology/scope mismatch')
    td={d['id']:d for d in top['devices']}; require(len(td)==len(top['devices']),'duplicate topology device')
    n=nat(plan['model']['decoder_layers']); require(n>0,'empty model')
    used=set(); spans=[]
    for d in plan['devices']:
        alias=d['id']; require(alias in td and alias not in used,'unknown/duplicate device'); used.add(alias)
        require(td[alias]['compute_capability']=='3.7','non-GK210 plan')
        limit=nat(d['budget_bytes']); require(limit<=nat(td[alias]['memory_free_bytes']),'device budget exceeds free bytes')
        require(sum(nat(v) for v in d['memory'].values())<=limit,'device memory overflow')
        require(len(d['layers'])<=1,'noncontiguous device assignment')
        for s in d['layers']: spans.append((nat(s['start']),nat(s['end']),alias))
    h=plan['host']; require(nat(h['budget_bytes'])<=nat(top['host']['memory_available_bytes']),'host budget exceeds available')
    require(sum(nat(t['bytes']) for t in h['tensors'])+sum(nat(h[k]) for k in ('workspace_bytes','reserve_bytes','other_bytes'))<=h['budget_bytes'],'host overflow')
    for s in h['layers']: spans.append((nat(s['start']),nat(s['end']),'host'))
    spans.sort(); cursor=0
    for start,end,_ in spans:
        require(start==cursor and start<end<=n,'gap, overlap or invalid interval'); cursor=end
    require(cursor==n,'incomplete layer coverage')
    return spans


def propose(top,plan):
    spans=validate(top,plan)
    require(plan['admission']=='FIT_ESTIMATE','plan is not even a fit estimate')
    gpu=[(a,b,c) for a,b,c in spans if c!='host']
    require(len(gpu)<=6,'more than six GPUs')
    require(not gpu or gpu[-1][1]==plan['model']['decoder_layers'],'GPU layers must be suffix')
    require(not gpu or sum(b-a for a,b,_ in gpu)==gpu[-1][1]-gpu[0][0],'GPU suffix has host holes')
    require(plan['mode'] in ('resident_layers','cpu_only','mixed_cpu_gpu','cpu_ple_gpu_layers'),'unsupported placement mode')
    require(plan['cache_dtype']=='f16','only f16 cache proposal')
    args=['--gpu-layers',str(sum(b-a for a,b,_ in gpu)),'--ctx-size',str(nat(plan['context_tokens'])),'--cache-type-k','f16','--cache-type-v','f16','--flash-attn','off']
    if gpu: args+=['--split-mode','layer','--tensor-split',','.join(str(b-a) for a,b,_ in gpu)]
    else: args+=['--device','none']
    return {'scope':plan['scope'],'plan_id':plan['plan_id'],'runtime_id':plan['runtime_id'],'ordered_aliases':[c for _,_,c in gpu],'argv_candidate':args,'status':'BLOCKED','reason':'Require exact binary help, operator/model gates, stable alias-to-backend device mapping, output-layer and observed tensor placement; no execution authorization. PLE binding is not inferred.'}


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
