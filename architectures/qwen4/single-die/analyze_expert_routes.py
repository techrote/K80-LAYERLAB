import pathlib,re,collections,json,hashlib,argparse
parser=argparse.ArgumentParser()
parser.add_argument("--root",type=pathlib.Path,required=True,help="Directory containing coding/stderr and visual/stderr")
parser.add_argument("--output",type=pathlib.Path,required=True)
parser.add_argument("--gpu-total-mib",type=int,required=True)
parser.add_argument("--gpu-existing-used-mib",type=int,required=True)
args=parser.parse_args()
assert args.gpu_total_mib>args.gpu_existing_used_mib+2048 and args.gpu_existing_used_mib>=0
p=args.root

rx=re.compile(r"^K80_ROUTE tensor=blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight quant=(\d+) width=(\d+) rows=(\d+) experts=(\d+) stride=(\d+) used=(\d+) input=(\d+) out=(\d+) ids=([0-9,-]+)$")
shape={}
def parse(label):
 raw=(p/label/"stderr").read_text(errors="replace");rows=[]
 for s in raw.splitlines():
  if not s.startswith("K80_ROUTE "):continue
  m=rx.fullmatch(s);assert m,s
  l,kind,quant,width,n,experts,stride,used,inp,out,ids=m.groups()
  l,quant,width,n,experts,stride,used,inp,out=map(int,(l,quant,width,n,experts,stride,used,inp,out));ids=list(map(int,ids.split(",")))
  assert experts==256 and used==len(ids)==8 and len(set(ids))==8 and all(0<=i<experts for i in ids)
  ident=(l,kind);v=dict(quant=quant,width=width,rows=n,experts=experts,bytes_per_expert=stride,input=inp,out=out)
  if ident in shape:assert shape[ident]==v
  else:shape[ident]=v
  rows.append((l,kind,ids))
 # First layer39-only singleton belongs to last prompt output; exclude before decode full blocks.
 assert len(rows)==3723 and [(l,k) for l,k,_ in rows[:3]]==[(39,"gate"),(39,"up"),(39,"down")]
 rows=rows[3:]
 expected=[(l,k) for l in range(40) for k in ("gate","up","down")]
 counts=collections.Counter();tokens=[]
 for i in range(0,len(rows),120):
  chunk=rows[i:i+120];assert [(l,k) for l,k,_ in chunk]==expected
  tok={}
  for j in range(0,120,3):
   l=chunk[j][0];ids=chunk[j][2];assert ids==chunk[j+1][2]==chunk[j+2][2]
   tok[str(l)]=ids;counts.update((l,e) for e in ids)
  tokens.append(tok)
 assert len(tokens)==31 and sum(counts.values())==31*40*8
 return counts,tokens
train,tr=parse("coding");hold,ho=parse("visual")
cost={l:sum(shape[(l,k)]["bytes_per_expert"] for k in ("gate","up","down")) for l in range(40)}
# Measured usable GPU memory, reserve at least two GiB for context/scratch.
total=args.gpu_total_mib*1024**2;used=args.gpu_existing_used_mib*1024**2
budget=min(10*1024**3,total-used-2*1024**3)
def summarize(selected):
 selected=set(selected);size=sum(cost[l] for l,e in selected)
 return dict(experts=len(selected),bytes=size,train_hits=sum(train[x] for x in selected),test_hits=sum(hold[x] for x in selected),train_total=sum(train.values()),test_total=sum(hold.values()),per_layer=[dict(layer=l,selected=sorted(e for ll,e in selected if ll==l),train_hits=sum(train[(l,e)] for ll,e in selected if ll==l),test_hits=sum(hold[(l,e)] for ll,e in selected if ll==l)) for l in range(40)])
ranked=sorted(train,key=lambda x:(-train[x]/cost[x[0]],-train[x],x));selection=[];used_bytes=0
for l,e in ranked:
 if used_bytes+cost[l]<=budget:selection.append((l,e));used_bytes+=cost[l]
plans={}
for k in (8,16,32,64):
 ids=[(l,e) for l in range(40) for e in sorted(range(256),key=lambda e:(-train[(l,e)],e))[:k] if train[(l,e)]>0]
 plans[str(k)]=summarize(ids)
q8_candidates=[x for x in train if shape[(x[0],"down")]["quant"]==8]
hot=min(q8_candidates,key=lambda x:(-train[x],x))
r=dict(scope="actual singleton decode expert selection; first layer39 prompt-only singleton excluded; 31 full decode steps x 40 layers x top8; gate/up/down routing identical per token/layer; training-only selection, holdout not used to choose",model_size=35763094048,metadata_shape=[dict(layer=l,kind=k,**v) for (l,k),v in sorted(shape.items())],gpu_total_bytes=total,gpu_existing_used_bytes=used,reserve_bytes=2*1024**3,budget_bytes=budget,training=tr,holdout=ho,fixed_top_per_layer=plans,budget_greedy=summarize(selection),hot_q8=dict(layer=hot[0],expert=hot[1],train_hits=train[hot],heldout_hits=hold[hot],bytes=shape[(hot[0],"down")]["bytes_per_expert"]))
args.output.write_text(json.dumps(r,indent=2))
print("budget GiB",budget/1024**3,"hot",r["hot_q8"])
for k,v in [*plans.items(),("budget",r["budget_greedy"])]:print(k,"GiB",round(v["bytes"]/1024**3,3),"train",v["train_hits"],"/",v["train_total"],"holdout",v["test_hits"],"/",v["test_total"],"selected",v["experts"])

