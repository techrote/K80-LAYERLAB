"""Generate explicitly fictional 1/2/4/6-device contract witnesses and replay semantic checks."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from layerlab import GIB, ROOT, MEMORY, digest, validate_plan, read_json, require
from pointer_plan import plan_pointer


def fixtures(n, width, shared):
    require(n in (1,2,4,6),'fixture count')
    t={'schema_version':1,'scope':'synthetic','host':{'memory_total_bytes':128*GIB,'memory_available_bytes':112*GIB},
       'devices':[],'links':[],'peer_access':[]}
    if shared: t['links'].append({'id':'shared','upstream_id':None,'generation':3,'width':width,'scope':'synthetic'})
    for board in range((n+1)//2):
        t['links'].append({'id':'uplink'+str(board),'upstream_id':'shared' if shared else None,'generation':3,'width':width,'scope':'synthetic'})
    for i in range(n):
        t['devices'].append({'id':'gpu'+str(i),'board_id':'card'+str(i//2),'ordinal':i,'compute_capability':'3.7',
                             'memory_total_bytes':12*GIB,'memory_free_bytes':10*GIB,'ecc':'enabled','link_ids':['uplink'+str(i//2)]})
    t['topology_id']=digest(t)
    model={'id':'fictional-12-layer-control','revision':None,'shard_sha256':[],'decoder_layers':12}
    p={'schema_version':1,'plan_id':'fixture-'+str(n)+'-x'+str(width)+'-'+str(shared).lower(),'topology_id':t['topology_id'],
       'scope':'synthetic','model':model,'runtime_id':None,'context_tokens':512,'cache_dtype':'f16','mode':'resident_layers',
       'admission':'FIT_ESTIMATE','devices':[],'host':{'budget_bytes':112*GIB,'layers':[],'tensors':[],'workspace_bytes':GIB,'reserve_bytes':4*GIB,'other_bytes':0}}
    # Fixed equal spans are fictional test data, not a Fabric algorithm or a real model fit claim.
    step=12//n
    for i in range(n):
        mem=dict.fromkeys(MEMORY,0); mem.update(weights_bytes=step*GIB//4,kv_bytes=step*GIB//64,workspace_bytes=GIB//2,reserve_bytes=GIB)
        p['devices'].append({'id':'gpu'+str(i),'budget_bytes':10*GIB,'layers':[{'start':i*step,'end':(i+1)*step}],'memory':mem})
    b={'schema_version':1,'run_id':p['plan_id']+'-not-run','stage':'decode','scope':'synthetic','status':'NOT RUN',
       'reason':'Fictional topology and plan; no inference','source_commit':None,'build_id':None,'model_id':model['id'],'topology_id':t['topology_id'],'plan_id':p['plan_id'],
       'limits':{'max_seconds':120,'repetitions':2,'max_generated_tokens':32},
       'metrics':[{'name':'decode_throughput','unit':'tokens/s','value':None,'kind':'unavailable','sample_count':0}],'artifacts':[]}
    return t,p,b


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--schemas',type=Path); args=ap.parse_args()
    validators=None
    if args.schemas:
        from jsonschema import Draft202012Validator
        validators=[]
        for name in ('topology','placement','benchmark'):
            s=read_json(args.schemas/(name+'.schema.json')); Draft202012Validator.check_schema(s); validators.append(Draft202012Validator(s))
    rows=[]
    for n,w,s in ((1,16,False),(2,16,False),(1,1,False),(2,1,False),(4,1,True),(6,1,True)):
        t,p,b=fixtures(n,w,s)
        if validators:
            for v,x in zip(validators,(t,p,b)): v.validate(x)
        r=validate_plan(t,p,p['model'],None,512,'f16')
        invalid=copy.deepcopy(p); invalid['devices'][0]['memory']['weights_bytes']=100*GIB
        try: validate_plan(t,invalid,p['model'],None,512,'f16')
        except ValueError: refusal=True
        else: raise AssertionError('oversubscribed allocation accepted')
        rows.append({'case':p['plan_id'],'topology_sha256':digest(t),'plan_sha256':digest(p),'fit':r['status'],'oversubscription_refused':refusal,'inference':b['status']})
    pointer=read_json(ROOT/'models'/'control-pointer.json'); require(plan_pointer(pointer,1)['status']=='NO_FIT','disk refusal')
    require(plan_pointer(pointer,4*GIB)['status']=='FIT_ESTIMATE','disk fit')
    print(json.dumps({'scope':'synthetic','schema_validations':len(rows)*3 if validators else 0,'cases':rows,'pointer_disk_checks':2},indent=2))

if __name__=='__main__': main()
