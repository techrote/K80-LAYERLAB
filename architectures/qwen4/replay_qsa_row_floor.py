"""Reproduce historical illustrative placements and apply the corrected row floor."""
import json,pathlib
import hybrid_residency as h
from hybrid_residency import GiB
x=json.loads((pathlib.Path(__file__).resolve().parents[2]/'evidence/qwen4/q6-q8-header-inventory-20270101.json').read_text())
shape=h.load_shape('qwen4')
new=h.state_floor
def old(shape,layer,context,sequences,kv_bytes=2,index_bytes=4,recurrence_bytes=4):
 if shape.sparse(layer):
  return (sequences*(context*2*shape.kv_heads*shape.head_dim*kv_bytes+(context+(context+shape.indexer_block-1)//shape.indexer_block)*shape.indexer_dim*index_bytes),0)
 return new(shape,layer,context,sequences,kv_bytes,index_bytes,recurrence_bytes)
def run(inv,n,context):
 l=[h.LayerInventory(row['dense_bytes'],row['max_dense_tensor_bytes'],(row['expert_bytes'],)*256,0,128*1024**2) for row in inv['layers']]
 d=[h.Device('gpu'+str(i),10*GiB,2*GiB,512*1024**2) for i in range(n)]
 p=h.plan_stages(shape,l,d,[40*i//n for i in range(n+1)],110*GiB,inv['ple_bytes'],8*GiB,2*GiB,inv['input_bytes'],inv['output_bytes']+sum(inv['global_tensors'].values()),context,1,{(i,j):1 for i in range(40) for j in range(256)})
 return {'status':p['status'],'hot':sum(len(x['hot']) for x in p['devices']),'kv':sum(x['kv_floor_bytes'] for x in p['devices']) if p['devices'] else None,'reason':p['reason']}
out={}
for variant,row in x['variants'].items():
 out[variant]={}
 for context in [2048,200000,262144]:
  out[variant][str(context)]={}
  for n in [1,2,4,6]:
   h.state_floor=old;a=run(row['inventory'],n,context)
   h.state_floor=new;b=run(row['inventory'],n,context)
   if context==2048:
    historical=next(p for p in row['illustrative_stage_floors'] if p['devices']==n)
    assert a['hot']==sum(s['hot_expert_count'] for s in historical['stage_summaries']),(variant,n,a,historical)
   out[variant][str(context)][str(n)]={'old':a,'corrected':b}
assert all(v['262144']['4']['old']['status']=='FIT_ESTIMATE' and v['262144']['4']['corrected']['status']=='NO_FIT' for v in out.values())
print(json.dumps(out,indent=2))

