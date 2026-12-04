function canonical(x){if(x===null||typeof x!=="object")return JSON.stringify(x);if(Array.isArray(x))return "["+x.map(canonical).join(",")+"]";return "{"+Object.keys(x).sort().map(k=>JSON.stringify(k)+":"+canonical(x[k])).join(",")+"}";}

function sha256(str){
  const bytes=[];for(const c of str){const n=c.codePointAt(0);if(n<128)bytes.push(n);else if(n<2048)bytes.push(192|n>>6,128|n&63);else if(n<65536)bytes.push(224|n>>12,128|n>>6&63,128|n&63);else bytes.push(240|n>>18,128|n>>12&63,128|n>>6&63,128|n&63);}
  const bit=bytes.length*8;bytes.push(128);while(bytes.length%64!==56)bytes.push(0);for(let i=7;i>=0;i--)bytes.push(Math.floor(bit/2**(8*i))&255);
  const K=[0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
  const H=[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19],r=(x,n)=>(x>>>n)|(x<<(32-n));
  for(let off=0;off<bytes.length;off+=64){const w=Array(64);for(let i=0;i<16;i++){const j=off+i*4;w[i]=(bytes[j]<<24)|(bytes[j+1]<<16)|(bytes[j+2]<<8)|bytes[j+3];}for(let i=16;i<64;i++){const a=w[i-15],b=w[i-2];w[i]=(w[i-16]+(r(a,7)^r(a,18)^(a>>>3))+w[i-7]+(r(b,17)^r(b,19)^(b>>>10)))|0;}
    let [a,b,c,d,e,f,g,h]=H;for(let i=0;i<64;i++){const t1=(h+(r(e,6)^r(e,11)^r(e,25))+((e&f)^(~e&g))+K[i]+w[i])|0;const t2=((r(a,2)^r(a,13)^r(a,22))+((a&b)^(a&c)^(b&c)))|0;h=g;g=f;f=e;e=(d+t1)|0;d=c;c=b;b=a;a=(t1+t2)|0;}[a,b,c,d,e,f,g,h].forEach((v,i)=>H[i]=(H[i]+v)|0);}
  return H.map(x=>(x>>>0).toString(16).padStart(8,"0")).join("");
}

function planIdentity(t,m,p){const x={...p};delete x.plan_id;return "fabric-v1-"+sha256(canonical({topology:t,manifest:m,placement:x}));}

function maxTensor(m,start,end){let x=Math.max(start===0?m.embedding.bytes:0,end===m.layers.length?m.output.bytes:0);for(const l of m.layers.slice(start,end))for(const tensor of l.tensors)x=Math.max(x,tensor.bytes);return x;}

function fitsTensor(m,d,start,end){return m.device_max_tensor_bytes?.[d.id]==null?m.scope==="synthetic":maxTensor(m,start,end)<=m.device_max_tensor_bytes[d.id];}

function traceReceipt(t,m,p,events,coverage){
  validatePlan(t,m,p);need(p.admission==="FIT_ESTIMATE","trace requires plan");
  need(coverage&&coverage.topology_id===t.topology_id&&coverage.plan_id===p.plan_id&&coverage.runtime_id===p.runtime_id&&coverage.model_digest===sha256(canonical(m.model)),"trace identity mismatch");
  need(coverage.scope===t.scope,"trace scope mismatch");const endpoints=new Set(["host",...p.devices.map(d=>d.id)]);
  for(const e of events){need(endpoints.has(e.from)&&endpoints.has(e.to),"trace endpoint absent from placement");id(e.cache_id,"cache_id");integer(e.token_index,"token_index");if(e.elapsed_us!==null)number(e.elapsed_us,"elapsed_us");if(e.wait_us!==null)number(e.wait_us,"wait_us");need(Array.isArray(e.link_ids)&&e.link_ids.every(k=>t.links.some(l=>l.id===k)),"trace link");}
  const decode=events.filter(e=>e.stage==="decode");
  const hasDecodeWitness=integer(coverage.decode_tokens,"decoded tokens")>0&&coverage.instrumentation==="all_backend_copy_paths"&&coverage.dropped_events===0&&coverage.complete===true;
  const a=account(events,{complete:hasDecodeWitness});
  // Exact zero-copy result is allowed only when a positive decode witness and explicit
  // all-backend-copy-path accounting are present. Synthetic receipts never certify physical residency.
  const exactWeight=decode.some(e=>e.purpose==="weight"&&e.observation==="exact"&&e.api_bytes>0);
  return {...a,steady_state_no_weight_copy:exactWeight?"FAIL":hasDecodeWitness&&events.length===0?"PASS":hasDecodeWitness?a.steady_state_no_weight_copy:"INCONCLUSIVE",scope:t.scope,topology_id:t.topology_id,plan_id:p.plan_id,runtime_id:p.runtime_id,model_digest:coverage.model_digest,decode_tokens:coverage.decode_tokens,copy_timing:events.map(e=>({event_id:e.event_id,copy_id:e.copy_id,request_id:e.request_id,cache_id:e.cache_id,token_index:e.token_index,api_bytes:e.observation==="exact"?e.api_bytes:null,elapsed_us:e.elapsed_us,wait_us:e.wait_us,observation:e.observation})),warning:"A nonzero weight copy falsifies strict zero-weight-copy residency; repeated full streaming requires actual weight identity and coverage. No physical wire bytes inferred from API copies."};
}

function compareMatched(t,m,options={}){
  validateTopology(t);validateModel(m,t);need(t.scope==="synthetic","comparison is modelled only");
  const req=integer(options.requests??4,"requests",1),tokens=integer(options.tokens??8,"tokens",1);need(req<=32&&tokens<=256,"comparison limits");
  const cpuSpeed=number(options.cpu_relative_speed??0.15,"CPU speed",0.00001);
  const total=m.layers.reduce((s,l)=>s+l.compute_us,0);const cpuWeights=sum([...m.layers.flatMap(l=>l.tensors.map(x=>x.bytes)),m.embedding.bytes,m.output.bytes]);const cpuMemory=sum([hostBytes(hostAlloc(t,m)),cpuWeights,...m.layers.map(l=>sum([l.kv_bytes,l.recurrent_bytes])*req)]);
  const cpuUs=total/cpuSpeed*tokens*req;
  const cpu=t.host.memory_available_bytes!==null&&cpuMemory<=t.host.memory_available_bytes?{status:"MODELLED",latency_us:total/cpuSpeed*tokens,aggregate_tokens_per_second:req*tokens*1e6/cpuUs,required_host_bytes:cpuMemory}: {status:"NO_FIT_OR_UNKNOWN"};
  const p=optimize(t,m,Math.min(t.devices.length,m.layers.length));
  let split={status:p.admission};if(p.admission==="FIT_ESTIMATE"){try{const s=simulate(t,m,p,{requests:req,tokens});const one=simulate(t,m,p,{requests:1,tokens});split={status:s.status,latency_us:one.request_finish_us?.[0]??null,aggregate_tokens_per_second:s.aggregate_tokens_per_second};}catch(e){split={status:"BLOCKED",reason:String(e.message)};}}
  const eligible=t.devices.filter(d=>{const a=segment(m,d,0,m.layers.length);return a.budget_bytes!==null&&sum(Object.values(a.memory))<=a.budget_bytes&&fitsTensor(m,d,0,m.layers.length);});
  // Replicate all host allocations per worker rather than assuming PLE sharing. Conservative upper bound.
  const maxHost=t.host.memory_available_bytes===null?0:Math.floor(t.host.memory_available_bytes/Math.max(1,hostBytes(hostAlloc(t,m))));const workerCount=Math.min(req,eligible.length,maxHost);
  const independent=workerCount?{status:"MODELLED",worker_count:workerCount,latency_us:total*tokens,aggregate_tokens_per_second:req*tokens*1e6/(Math.ceil(req/workerCount)*total*tokens)}:{status:"NO_FIT_OR_UNKNOWN"};
  return {scope:"modelled",model:m.model,topology_id:t.topology_id,requests:req,tokens,cpu_only:cpu,split_model:split,independent_workers:independent,assumptions:"Decoder compute estimate only; host PLE and non-boundary graph operations not timed; workers replicate host allocation; independent worker load/copy contention not modelled."};
}

function need(c,m){if(!c)throw new Error(m);}

function integer(x,name,min=0){need(Number.isSafeInteger(x)&&x>=min,name+" must be a safe integer >= "+min);return x;}

function number(x,name,min=0){need(typeof x==="number"&&Number.isFinite(x)&&x>=min,name+" invalid");return x;}

function id(x,name){need(typeof x==="string"&&x.length>0&&x.length<=160,name+" invalid");return x;}

function sum(xs){return xs.reduce((a,b)=>integer(a+b,"byte total"),0);}

function unique(xs,key,name){const m=new Map();for(const x of xs){const k=key(x);need(!m.has(k),"duplicate "+name+": "+k);m.set(k,x);}return m;}

function keys(obj,required,optional=[]){need(obj&&typeof obj==="object"&&!Array.isArray(obj),"expected object");for(const k of required)need(Object.hasOwn(obj,k),"missing "+k);for(const k of Object.keys(obj))need(required.includes(k)||optional.includes(k),"unexpected "+k);}

function nullableInt(x,n){if(x!==null)integer(x,n);}

function validateTopology(t){
  keys(t,["schema_version","topology_id","scope","host","devices","links","peer_access"]);need(t.schema_version===1,"topology version");id(t.topology_id,"topology_id");need(["synthetic","observed"].includes(t.scope),"scope");
  keys(t.host,["memory_total_bytes","memory_available_bytes"],["numa_nodes","cpu_profile"]);for(const k of ["memory_total_bytes","memory_available_bytes"])nullableInt(t.host[k],k);
  if(t.host.numa_nodes!=null)integer(t.host.numa_nodes,"NUMA count",1);if(t.host.cpu_profile!=null)id(t.host.cpu_profile,"CPU profile");
  need(t.host.memory_total_bytes===null||t.host.memory_available_bytes===null||t.host.memory_available_bytes<=t.host.memory_total_bytes,"host free exceeds total");
  need(Array.isArray(t.devices)&&t.devices.length<=6&&Array.isArray(t.links)&&Array.isArray(t.peer_access),"bounded topology arrays");
  const links=unique(t.links,l=>id(l.id,"link ID"),"link"),devices=unique(t.devices,d=>id(d.id,"device ID"),"device");const ord=new Set(),boards=new Map();
  for(const l of links.values()){keys(l,["id","upstream_id","generation","width","scope"]);need(l.scope===t.scope,"mixed link scope");if(l.generation!==null)integer(l.generation,"generation",1);if(l.width!==null)integer(l.width,"width",1);let p=l;const seen=new Set();while(p){need(!seen.has(p.id),"link cycle");seen.add(p.id);if(p.upstream_id===null)break;need(links.has(p.upstream_id),"missing upstream");p=links.get(p.upstream_id);}}
  for(const d of devices.values()){keys(d,["id","board_id","ordinal","compute_capability","memory_total_bytes","memory_free_bytes","ecc","link_ids"],["numa_node"]);need(d.id!=="host","reserved host alias");id(d.board_id,"board");boards.set(d.board_id,(boards.get(d.board_id)||0)+1);need(boards.get(d.board_id)<=2,"more than two devices on K80 board");if(d.ordinal!==null){integer(d.ordinal,"ordinal");need(!ord.has(d.ordinal),"duplicate ordinal");ord.add(d.ordinal);}if(d.compute_capability!==null)id(d.compute_capability,"CC");for(const k of ["memory_total_bytes","memory_free_bytes"])nullableInt(d[k],k);need(d.memory_total_bytes===null||d.memory_free_bytes===null||d.memory_free_bytes<=d.memory_total_bytes,"device free exceeds total");need(["enabled","disabled","unknown"].includes(d.ecc),"ECC");need(Array.isArray(d.link_ids)&&new Set(d.link_ids).size===d.link_ids.length&&d.link_ids.every(x=>links.has(x)),"unknown/duplicate device link");if(d.numa_node!=null){integer(d.numa_node,"NUMA");need(t.host.numa_nodes==null||d.numa_node<t.host.numa_nodes,"NUMA out of range");}}
  unique(t.peer_access,e=>JSON.stringify([e.from,e.to]),"peer direction");for(const e of t.peer_access){keys(e,["from","to","capability","direct_copy_verified"]);need(devices.has(e.from)&&devices.has(e.to)&&e.from!==e.to,"invalid peer");need(["yes","no","unknown"].includes(e.capability)&&[true,false,null].includes(e.direct_copy_verified),"peer fields");need(e.direct_copy_verified!==true||e.capability==="yes","direct verification without capability");}
  return {devices,links};
}

function linkPath(t,device){const {devices,links}=validateTopology(t);need(devices.has(device),"unknown device");const out=new Set();for(let k of devices.get(device).link_ids){while(k!==null){out.add(k);k=links.get(k).upstream_id;}}return [...out];}

function transfer(t,from,to,bytes,assumptions={}){
  integer(bytes,"payload",1);const {devices,links}=validateTopology(t);need(from!==to&&(from==="host"||devices.has(from))&&(to==="host"||devices.has(to)),"transfer endpoints");
  const efficiency=number(assumptions.efficiency??0.65,"efficiency",0.01);need(efficiency<=1,"efficiency > 1");const latency=number(assumptions.latency_us??15,"latency");
  const edge=t.peer_access.find(e=>e.from===from&&e.to===to);
  const direct=from==="host"||to==="host"||edge?.direct_copy_verified===true;
  const pairs=direct?[[from,to]]:[[from,"host"],["host",to]];
  const legs=pairs.map(([a,b])=>{const path=[...new Set([...(a==="host"?[]:linkPath(t,a)),...(b==="host"?[]:linkPath(t,b))])];const rates=path.map(k=>{const l=links.get(k);const per={1:250e6,2:500e6,3:985e6,4:1969e6,5:3938e6}[l.generation];return per&&l.width?per*l.width*efficiency:null;});
  const rate=path.length&&rates.every(x=>x!==null)?Math.min(...rates):null;
  return {from:a,to:b,bytes,link_ids:path,modelled_us:rate===null?null:latency+bytes/rate*1e6};});
  return {from,to,kind:direct?"direct":"host_staged",logical_bytes:bytes,modelled_copy_bytes:sum(legs.map(x=>x.bytes)),observed_wire_bytes:null,copy_count:legs.length,legs,modelled_us:legs.every(x=>x.modelled_us!==null)?legs.reduce((a,l)=>a+l.modelled_us,0):null};
}

function makeTopology(n,variant){
  need([1,2,4,6].includes(n)&&["native","x1","shared","mixed"].includes(variant),"fixture configuration");
  const scope="synthetic", links=[],devices=[],peer_access=[];
  if(variant==="shared")links.push({id:"switch",upstream_id:null,generation:2,width:1,scope});
  for(let i=0;i<n;i++){const b=Math.floor(i/2);if(i%2===0)links.push({id:"up"+b,upstream_id:variant==="shared"?"switch":null,generation:variant==="mixed"?1+b:2,width:variant==="native"?8:1,scope});links.push({id:"leaf"+i,upstream_id:"up"+b,generation:3,width:8,scope});devices.push({id:"gpu"+i,board_id:"card"+b,ordinal:n-1-i,compute_capability:"3.7",memory_total_bytes:12e9,memory_free_bytes:10.5e9,ecc:"unknown",link_ids:["leaf"+i],numa_node:b%2});}
  for(const a of devices)for(const b of devices)if(a.id!==b.id)peer_access.push({from:a.id,to:b.id,capability:"unknown",direct_copy_verified:null});
  return {schema_version:1,topology_id:"fictional-"+n+"-"+variant,scope,host:{memory_total_bytes:137438953472,memory_available_bytes:120e9,numa_nodes:2,cpu_profile:"fictional-dual-root"},devices,links,peer_access};
}

function makeModel(n=40){
  return {model:{id:"fictional-variable-layer-"+n,revision:"fictional-v1",shard_sha256:[],decoder_layers:n},scope:"synthetic",runtime_id:null,context_tokens:1024,cache_dtype:"f16",tensor_source:"synthetic",layers:Array.from({length:n},(_,i)=>({tensors:[{name:"layer."+i+".dense",bytes:220e6+(i%5)*30e6},{name:"layer."+i+".experts",bytes:650e6+(i%3)*50e6}],kv_bytes:24e6,recurrent_bytes:8e6,compute_us:600+(i%5)*50})),embedding:{name:"embedding",bytes:300e6},output:{name:"output",bytes:500e6},host_tensors:[{name:"fictional-ple",bytes:15.36e9,dtype:"q5_1"}],host_workspace_bytes:1e9,host_reserve_bytes:8e9,host_staging_bytes:16*1024*1024,device_workspace_bytes:500e6,device_reserve_bytes:1e9,device_other_bytes:50e6,activation_bytes:4096};
}

function validateModel(m,t){
  need(m&&m.model&&Array.isArray(m.layers)&&m.layers.length===m.model.decoder_layers&&m.layers.length>=1&&m.layers.length<=128,"layer metadata");id(m.model.id,"model ID");need(m.scope===t.scope,"metadata scope");need(m.scope==="synthetic"||m.tensor_source==="authenticated_manifest","observed requires authenticated manifest");need(Array.isArray(m.model.shard_sha256)&&m.model.shard_sha256.every(h=>/^[0-9a-f]{64}$/.test(h)),"shard hashes");if(m.scope==="observed"){id(m.model.revision,"model revision");need(m.model.shard_sha256.length>0,"missing model hashes");id(m.runtime_id,"runtime build");need(m.tensor_manifest_sha256&&/^[0-9a-f]{64}$/.test(m.tensor_manifest_sha256),"missing tensor manifest hash");}
  if(m.device_max_tensor_bytes!==undefined){need(m.device_max_tensor_bytes&&typeof m.device_max_tensor_bytes==="object","tensor limits");for(const [k,v] of Object.entries(m.device_max_tensor_bytes)){need(t.devices.some(d=>d.id===k),"tensor limit device unknown");integer(v,"max tensor bytes",1);}}
  integer(m.context_tokens,"context",1);id(m.cache_dtype,"cache dtype");
  for(const k of ["host_workspace_bytes","host_reserve_bytes","host_staging_bytes","device_workspace_bytes","device_reserve_bytes","device_other_bytes","activation_bytes"])integer(m[k],k,k==="activation_bytes"?1:0);
  const tensors=[];for(const l of m.layers){need(Array.isArray(l.tensors)&&l.tensors.length>0&&l.tensors.length<=4096,"missing or excessive tensor metadata");tensors.push(...l.tensors);integer(l.kv_bytes,"KV bytes");integer(l.recurrent_bytes,"recurrent bytes");number(l.compute_us,"compute estimate",0.00001);}
  need(Array.isArray(m.host_tensors),"host tensors");tensors.push(m.embedding,m.output,...m.host_tensors);for(const x of tensors){need(x,"missing tensor");id(x.name,"tensor name");integer(x.bytes,"tensor bytes");}unique(tensors,x=>x.name,"tensor name");for(const x of m.host_tensors)id(x.dtype,"host tensor dtype");
}

function segment(m,d,start,end){
  const ls=m.layers.slice(start,end);
  const memory={weights_bytes:sum([...ls.flatMap(l=>l.tensors.map(x=>x.bytes)),start===0?m.embedding.bytes:0,end===m.layers.length?m.output.bytes:0]),kv_bytes:sum(ls.map(l=>l.kv_bytes)),recurrent_bytes:sum(ls.map(l=>l.recurrent_bytes)),workspace_bytes:m.device_workspace_bytes,reserve_bytes:m.device_reserve_bytes,other_bytes:m.device_other_bytes};
  return {id:d.id,budget_bytes:d.memory_free_bytes,layers:[{start,end}],memory};
}

function hostAlloc(t,m){
  return {budget_bytes:t.host.memory_available_bytes,layers:[],tensors:m.host_tensors.map(x=>({name:x.name,bytes:x.bytes,dtype:x.dtype})),workspace_bytes:m.host_workspace_bytes,reserve_bytes:m.host_reserve_bytes,other_bytes:m.host_staging_bytes};
}

function hostBytes(h){return sum([...h.tensors.map(x=>x.bytes),h.workspace_bytes,h.reserve_bytes,h.other_bytes]);}

function optimize(t,m,count,strategy="link-aware",speed={}){
  validateTopology(t);validateModel(m,t);integer(count,"device count",1);need(count<=6&&count<=t.devices.length&&count<=m.layers.length,"device count exceeds bound");need(["equal-layer","byte-balanced","compute-aware","link-aware"].includes(strategy),"strategy");
  for(const [k,v] of Object.entries(speed)){need(t.devices.some(d=>d.id===k),"speed device unknown");number(v,"device relative speed",0.0001);}
  const N=m.layers.length, D=t.devices, host=hostAlloc(t,m);
  const make=(admission,reason,devices=[])=>{const p={schema_version:1,plan_id:"",topology_id:t.topology_id,scope:t.scope,model:{...m.model},runtime_id:m.runtime_id,context_tokens:m.context_tokens,cache_dtype:m.cache_dtype,mode:m.host_tensors.length?"cpu_ple_gpu_layers":"resident_layers",admission,reason,devices,host};p.plan_id=planIdentity(t,m,p);return p;};
  if(host.budget_bytes===null||D.filter(d=>d.memory_free_bytes!==null).length<count)return make("BLOCKED","Memory availability unknown");
  if(m.scope==="observed"&&D.filter(d=>d.memory_free_bytes!==null&&m.device_max_tensor_bytes?.[d.id]!=null).length<count)return make("BLOCKED","Per-device maximum tensor allocation evidence unavailable");
  if(hostBytes(host)>host.budget_bytes)return make("NO_FIT","Host PLE/staging/reserve exceeds available memory");
  // DP state: exact used-device mask, last device, covered prefix; additive segment and boundary objective.
  const target=N/count;const totalWeights=sum(m.layers.flatMap(l=>l.tensors.map(x=>x.bytes)).concat([m.embedding.bytes,m.output.bytes]));
  const targetBytes=totalWeights/count;const targetCompute=m.layers.reduce((s,l)=>s+l.compute_us,0)/count;
  const cached=new Map();
  function candidate(j,s,e){const k=j+","+s+","+e;if(cached.has(k))return cached.get(k);const d=D[j],p=segment(m,d,s,e);if(p.budget_bytes===null||sum(Object.values(p.memory))>p.budget_bytes||!fitsTensor(m,d,s,e)){cached.set(k,null);return null;}const work=m.layers.slice(s,e).reduce((a,l)=>a+l.compute_us,0)/(speed[d.id]??1);
  let score=strategy==="equal-layer"?((e-s)/target-1)**2:strategy==="byte-balanced"?(p.memory.weights_bytes/targetBytes-1)**2:(work/targetCompute-1)**2+0.05*work/targetCompute;
  const v={p,score};cached.set(k,v);return v;}
  const boundary=new Map();
  for(let a=0;a<D.length;a++)for(let b=0;b<D.length;b++)if(a!==b){const x=transfer(t,D[a].id,D[b].id,m.activation_bytes);boundary.set(a+","+b,(x.modelled_us??1e6)/targetCompute+(D[a].board_id===D[b].board_id?0:0.15));}
  let states=new Map([["0,-1,0",{mask:0,last:-1,end:0,score:0,parts:[]}]]);
  for(let g=0;g<count;g++){const next=new Map();for(const st of states.values())for(let j=0;j<D.length;j++){if(st.mask&(1<<j))continue;for(let e=st.end+1;e<=N-(count-g-1);e++){if(g===count-1&&e!==N)continue;const c=candidate(j,st.end,e);if(!c)continue;const mask=st.mask|(1<<j),cost=st.score+c.score+(strategy==="link-aware"&&st.last!==-1?boundary.get(st.last+","+j):0);const k=mask+","+j+","+e;const old=next.get(k);if(!old||cost<old.score-1e-12)next.set(k,{mask,last:j,end:e,score:cost,parts:[...st.parts,c.p]});}}states=next;}
  const best=[...states.values()].filter(x=>x.end===N).sort((a,b)=>a.score-b.score)[0];if(!best)return make("NO_FIT","No contiguous per-device partition meets explicit budgets");
  const p=make("FIT_ESTIMATE","Arithmetic only; per-device capacity, backend and runtime allocations not physically verified",best.parts);validatePlan(t,m,p);return p;
}

function validatePlan(t,m,p){
  validateTopology(t);validateModel(m,t);need(p.plan_id===planIdentity(t,m,p),"plan content digest mismatch");need(p.topology_id===t.topology_id&&p.scope===t.scope&&JSON.stringify(p.model)===JSON.stringify(m.model)&&p.context_tokens===m.context_tokens&&p.cache_dtype===m.cache_dtype&&p.runtime_id===m.runtime_id,"plan identity mismatch");need(["FIT_ESTIMATE","MARGINAL","NO_FIT","BLOCKED"].includes(p.admission),"admission");if(!["FIT_ESTIMATE","MARGINAL"].includes(p.admission)){need(!p.devices.length,"refusal must not have allocations");return;}
  const h=hostAlloc(t,m);need(JSON.stringify(p.host)===JSON.stringify(h)&&h.budget_bytes!==null&&hostBytes(h)<=h.budget_bytes,"host allocation mismatch");
  unique(p.devices,x=>x.id,"plan device");let pos=0;for(const d of p.devices){const device=t.devices.find(x=>x.id===d.id);need(device&&d.layers.length===1,"device/interval");const {start,end}=d.layers[0];need(start===pos&&Number.isInteger(end)&&end>start&&end<=m.layers.length,"coverage gap, overlap or ordering");const expect=segment(m,device,start,end);need(JSON.stringify(d)===JSON.stringify(expect)&&d.budget_bytes!==null&&fitsTensor(m,device,start,end)&&sum(Object.values(d.memory))<=d.budget_bytes,"allocation mismatch/exceeded");pos=end;}need(pos===m.layers.length,"incomplete coverage");
}

function simulate(t,m,p,options={}){
  validatePlan(t,m,p);need(p.admission==="FIT_ESTIMATE","simulation requires estimate");
  const requests=integer(options.requests??1,"requests",1),tokens=integer(options.tokens??8,"tokens",1),prefill=integer(options.prefill_tokens??0,"prefill"),microbatch=integer(options.microbatch??1,"microbatch",1);need(requests<=32&&tokens<=256&&prefill<=2048&&microbatch<=64,"simulation limits");need(requests*(tokens+Math.ceil(prefill/microbatch))*(3*p.devices.length-2)<=100000,"simulation event budget exceeded");
  for(const d of p.devices)need(sum(Object.values(d.memory))+(requests-1)*sum([d.memory.kv_bytes,d.memory.recurrent_bytes])<=d.budget_bytes,"concurrent independent cache budget exceeded");
  const speed=options.speed??{};for(const [k,v] of Object.entries(speed)){need(p.devices.some(d=>d.id===k),"unknown device speed");number(v,"speed",0.00001);}
  const events=[],busy=new Map(),ready=Array(requests).fill(0),finish=Array(requests).fill(0);let unknown=false;
  const schedule=(rs,earliest,us,event)=>{if(us===null){unknown=true;return earliest;}const start=Math.max(earliest,...rs.map(k=>busy.get(k)??0)),end=start+us;for(const k of rs)busy.set(k,end);events.push({...event,start_us:start,end_us:end,resources:rs});return end;};
  // Round-robin requests, each with a separate cache identity. Stage resources and common link resources serialize conservatively.
  const run=(r,stage,index,batch)=>{let now=ready[r];for(let i=0;i<p.devices.length;i++){const d=p.devices[i],span=d.layers[0];if(i){const a=p.devices[i-1].id,x=transfer(t,a,d.id,m.activation_bytes*batch,options);for(const l of x.legs)now=schedule(["copy:"+l.from,"copy:"+l.to,...l.link_ids.map(k=>"link:"+k)],now,l.modelled_us,{request_id:"r"+r,cache_id:"cache"+r,stage,index,kind:"copy",from:l.from,to:l.to,bytes:l.bytes});}
  const us=m.layers.slice(span.start,span.end).reduce((s,l)=>s+l.compute_us,0)*batch/(speed[d.id]??1);now=schedule(["compute:"+d.id],now,us,{request_id:"r"+r,cache_id:"cache"+r,stage,index,kind:"compute",device:d.id,tokens:batch});}ready[r]=now;};
  for(let x=0;x<prefill;x+=microbatch)for(let r=0;r<requests;r++)run(r,"prefill",x,Math.min(microbatch,prefill-x));
  const prefillEnd=[...ready];for(let x=0;x<tokens;x++)for(let r=0;r<requests;r++)run(r,"decode",x,1);
  for(let r=0;r<requests;r++)finish[r]=ready[r];const makespan=Math.max(...finish);
  let firstDecode=Infinity,lastDecode=0,firstPrefill=Infinity,lastPrefill=0;for(const e of events){if(e.stage==="decode"){firstDecode=Math.min(firstDecode,e.start_us);lastDecode=Math.max(lastDecode,e.end_us);}else{firstPrefill=Math.min(firstPrefill,e.start_us);lastPrefill=Math.max(lastPrefill,e.end_us);}}
  const decodeWindow=lastDecode-firstDecode,prefillWindow=lastPrefill-firstPrefill;
  return {scope:"modelled",status:unknown?"INCONCLUSIVE":"PASS",reason:unknown?"Unknown negotiated path":"Conservative resource serialization; no hardware observation; no PLE/extra graph traffic assumed",events,request_finish_us:unknown?null:finish,prefill_finish_us:unknown?null:prefillEnd,aggregate_tokens_per_second:unknown?null:requests*tokens*1e6/makespan,decode_window_us:unknown?null:decodeWindow,decode_window_tokens_per_second:unknown?null:requests*tokens*1e6/decodeWindow,prefill_window_us:unknown||prefill===0?null:prefillWindow,decode_tokens:requests*tokens};
}

function account(events,coverage){
  need(Array.isArray(events)&&events.length<=100000,"bounded trace");need(coverage&&typeof coverage.complete==="boolean","trace completeness required");const groups=new Map();unique(events,e=>id(e.event_id,"event_id"),"event");
  for(const e of events){id(e.from,"from");id(e.to,"to");need(e.from!==e.to&&["load","prefill","decode","transfer"].includes(e.stage)&&["activation","weight","ple","kv","recurrent","other"].includes(e.purpose)&&["direct","host_staged","unknown"].includes(e.kind),"trace event");id(e.request_id,"request_id");id(e.copy_id,"copy_id");integer(e.api_bytes,"API copy bytes");need(e.wire_bytes===null||Number.isSafeInteger(e.wire_bytes)&&e.wire_bytes>=0,"wire bytes");need(["exact","proxy"].includes(e.observation),"observation");const k=JSON.stringify([e.stage,e.request_id,e.copy_id]);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(e);}
  const rows=[];let incomplete=!coverage.complete,decodeWeight=false;
  for(const es of groups.values()){const a=es[0];need(es.every(e=>e.stage===a.stage&&e.purpose===a.purpose&&e.kind===a.kind),"inconsistent copy group");
  let from=a.from,to=a.to,logical=null;const exact=es.every(e=>e.observation==="exact");
  if(a.kind==="host_staged"){const l=es.find(e=>e.to==="host"),r=es.find(e=>e.from==="host");if(es.length===2&&l&&r&&l.from!==r.to&&l.api_bytes===r.api_bytes){from=l.from;to=r.to;if(exact)logical=l.api_bytes;}else incomplete=true;}
  else if(es.length===1&&exact)logical=a.api_bytes;else incomplete=true;
  if(!exact)incomplete=true;if(a.stage==="decode"&&a.purpose==="weight"&&es.some(e=>e.api_bytes>0))decodeWeight=true;
  rows.push({from,to,stage:a.stage,purpose:a.purpose,kind:a.kind,logical_bytes:logical,observed_wire_bytes:exact&&es.every(e=>e.wire_bytes!==null)?sum(es.map(e=>e.wire_bytes)):null,copy_count:exact?es.length:null,link_ids:[...new Set(es.flatMap(e=>e.link_ids??[]))]});}
  return {transfers:rows,steady_state_no_weight_copy:incomplete||!events.some(e=>e.stage==="decode")?"INCONCLUSIVE":decodeWeight?"FAIL":"PASS",observed_decode_weight_copy:decodeWeight,coverage_complete:!incomplete};
}

function launchHandoff(t,m,p,runtime){
  validatePlan(t,m,p);const result={status:"BLOCKED",argv:null,reason:"No exact runtime placement witness",plan:p,assignments:p.devices.map(d=>({id:d.id,interval:d.layers[0],budget_bytes:d.budget_bytes})),embedding_device:p.devices[0]?.id??null,output_device:p.devices.at(-1)?.id??null,host_tensors:p.host.tensors};
  // Runtime owns flag translation. Even a witnessed argv is not authorization to execute.
  if(t.scope!=="observed"||p.admission!=="FIT_ESTIMATE"||!runtime||!p.runtime_id||runtime.runtime_id!==p.runtime_id||runtime.plan_id!==p.plan_id||runtime.topology_id!==p.topology_id||JSON.stringify(runtime.model)!==JSON.stringify(p.model)||runtime.context_tokens!==p.context_tokens||runtime.cache_dtype!==p.cache_dtype||JSON.stringify(runtime.assignments)!==JSON.stringify(result.assignments)||runtime.placement_verified!==true||!Array.isArray(runtime.verified_argv)||!runtime.verified_argv.length||!runtime.verified_argv.every(x=>typeof x==="string"&&x.length))return result;
  return {...result,status:"FIT_ESTIMATE",reason:"Runtime-supplied exact matched arguments; owner authorization still required",argv:runtime.verified_argv};
}

function runTests(){
  const names=[];function check(name,fn){fn();names.push(name);}function rejects(fn){let ok=false;try{fn();}catch{ok=true;}need(ok,"expected refusal");}
  for(const n of [1,2,4,6])for(const v of ["native","x1","shared","mixed"])check("topology "+n+" "+v,()=>validateTopology(makeTopology(n,v)));
  const t=makeTopology(6,"shared"),m=makeModel(12);
  check("ordinal not board mapping",()=>need(t.devices[0].ordinal===5&&t.devices[0].board_id==="card0","alias mismatch"));
  check("cycle refused",()=>{const x=makeTopology(2,"x1");x.links[0].upstream_id=x.links[1].id;rejects(()=>validateTopology(x));});
  check("duplicate refused",()=>{const x=makeTopology(2,"x1");x.devices[1].id=x.devices[0].id;rejects(()=>validateTopology(x));});
  check("peer inconsistency refused",()=>{const x=makeTopology(2,"x1");x.peer_access[0].direct_copy_verified=true;rejects(()=>validateTopology(x));});
  check("missing link refused",()=>{const x=makeTopology(2,"x1");x.devices[0].link_ids=["missing"];rejects(()=>validateTopology(x));});
  check("staged two legs",()=>{const x=transfer(t,"gpu0","gpu2",4096);need(x.copy_count===2&&x.modelled_copy_bytes===8192&&x.observed_wire_bytes===null,"staging");});
  check("directional verified peer",()=>{const x=makeTopology(2,"x1");Object.assign(x.peer_access[0],{capability:"yes",direct_copy_verified:true});need(transfer(x,"gpu0","gpu1",4096).copy_count===1&&transfer(x,"gpu1","gpu0",4096).copy_count===2,"direction");});
  check("unknown throughput",()=>{const x=makeTopology(2,"x1");x.links[0].width=null;need(transfer(x,"gpu0","gpu1",4096).modelled_us===null,"unknown rate");});
  for(const s of ["equal-layer","byte-balanced","compute-aware","link-aware"])check("valid plan "+s,()=>{const p=optimize(t,m,4,s);need(p.admission==="FIT_ESTIMATE","expected fit");validatePlan(t,m,p);});
  check("aggregate fit is not partition fit",()=>{const x=makeTopology(2,"x1"),y=makeModel(3);y.layers[1].tensors[0].bytes=11e9;need(optimize(x,y,2).admission==="NO_FIT","oversized layer");});
  check("host exhaustion",()=>{const x=makeTopology(2,"x1");x.host.memory_available_bytes=1e9;need(optimize(x,makeModel(4),2).admission==="NO_FIT","host");});
  check("unknown memory blocks",()=>{const x=makeTopology(2,"x1");x.devices[0].memory_free_bytes=null;need(optimize(x,makeModel(4),2).admission==="BLOCKED","unknown");});
  check("tampered plan",()=>{const p=optimize(t,m,4);p.devices[0].memory.weights_bytes--;rejects(()=>validatePlan(t,m,p));});
  check("missing metadata",()=>{const x=makeModel(3);x.layers[0].tensors=[];rejects(()=>optimize(t,x,2));});
  // Independent exhaustive enumeration for a small ordered and variable-size problem: verify optimal equal-layer loss.
  check("exhaustive small optimum",()=>{const x=makeTopology(4,"x1"),y=makeModel(7),p=optimize(x,y,3,"equal-layer");const loss=ds=>ds.reduce((a,d)=>a+((d.layers[0].end-d.layers[0].start)/(7/3)-1)**2,0);let best=Infinity;for(let a=1;a<6;a++)for(let b=a+1;b<7;b++)for(const d0 of x.devices)for(const d1 of x.devices)for(const d2 of x.devices){if(new Set([d0.id,d1.id,d2.id]).size!==3)continue;const ds=[segment(y,d0,0,a),segment(y,d1,a,b),segment(y,d2,b,7)];if(ds.every(d=>sum(Object.values(d.memory))<=d.budget_bytes))best=Math.min(best,loss(ds));}need(Math.abs(loss(p.devices)-best)<1e-10,"DP oracle");});
  check("six groups board transitions",()=>{const p=optimize(t,makeModel(40),6);need(p.admission==="FIT_ESTIMATE"&&p.devices.length===6,"six fit");const boards=p.devices.map(x=>t.devices.find(d=>d.id===x.id).board_id);need(boards.slice(1).filter((x,i)=>x!==boards[i]).length===2,"board transitions");});
  check("scheduler dependencies and resources",()=>{const p=optimize(t,m,3);const s=simulate(t,m,p,{requests:3,tokens:3,prefill_tokens:5,microbatch:2});need(s.status==="PASS"&&s.decode_tokens===9,"simulation");for(const r of ["r0","r1","r2"]){const ev=s.events.filter(e=>e.request_id===r);need(ev.every((e,i)=>!i||e.start_us>=ev[i-1].end_us),"request order");need(new Set(ev.map(e=>e.cache_id)).size===1,"cache id");}const resources=new Set(s.events.flatMap(e=>e.resources));for(const k of resources){const ev=s.events.filter(e=>e.resources.includes(k)).sort((a,b)=>a.start_us-b.start_us);need(ev.every((e,i)=>!i||e.start_us>=ev[i-1].end_us),"resource overlap");}});
  check("simulation bound",()=>rejects(()=>simulate(t,m,optimize(t,m,2),{requests:33})));
  const event=(id,from,to,other={})=>({event_id:id,copy_id:"c",request_id:"r",from,to,stage:"decode",purpose:"activation",kind:"host_staged",api_bytes:4096,wire_bytes:null,observation:"exact",...other});
  check("trace staged exact",()=>{const a=account([event("1","gpu0","host"),event("2","host","gpu1")],{complete:true});need(a.transfers[0].logical_bytes===4096&&a.transfers[0].copy_count===2&&a.transfers[0].observed_wire_bytes===null&&a.steady_state_no_weight_copy==="PASS","trace");});
  check("partial trace inconclusive",()=>need(account([event("1","gpu0","host")],{complete:true}).steady_state_no_weight_copy==="INCONCLUSIVE","trace coverage"));
  check("weight copy falsifies",()=>need(account([event("1","host","gpu0",{kind:"direct",purpose:"weight"})],{complete:true}).steady_state_no_weight_copy==="FAIL","weight evidence"));
  check("proxy does not prove resident",()=>need(account([event("1","host","gpu0",{kind:"direct",observation:"proxy"})],{complete:true}).steady_state_no_weight_copy==="INCONCLUSIVE","proxy"));
  check("synthetic launch refused",()=>need(launchHandoff(t,m,optimize(t,m,2),{}).argv===null,"synthetic argv"));
  return names;
}


function extraTests(){
  const out=[];const check=(n,c)=>{need(c,n);out.push(n);};const rejects=(fn)=>{try{fn();return false;}catch{return true;}};
  check("SHA-256 known vector",sha256("abc")==="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const t=makeTopology(6,"shared"),m=makeModel(40),p=optimize(t,m,6);validatePlan(t,m,p);
  const m2=makeModel(40);m2.context_tokens=2048;check("context changes plan identity",optimize(t,m2,6).plan_id!==p.plan_id);
  const x=makeModel(12);x.device_max_tensor_bytes=Object.fromEntries(t.devices.map(d=>[d.id,100]));check("individual tensor limit",optimize(t,x,3).admission==="NO_FIT");
  check("concurrency cache cap",rejects(()=>simulate(t,m,p,{requests:32,tokens:1})));
  check("empty unbound trace inconclusive",account([],{complete:true}).steady_state_no_weight_copy==="INCONCLUSIVE");
  const coverage={topology_id:t.topology_id,plan_id:p.plan_id,runtime_id:p.runtime_id,model_digest:sha256(canonical(m.model)),scope:t.scope,decode_tokens:0,instrumentation:"all_backend_copy_paths",dropped_events:0,complete:true};
  check("no decoded tokens inconclusive",traceReceipt(t,m,p,[],coverage).steady_state_no_weight_copy==="INCONCLUSIVE");
  check("trace identity refusal",rejects(()=>traceReceipt(t,m,p,[],{...coverage,plan_id:"wrong"})));
  check("positive zero-copy synthetic witness",traceReceipt(t,m,p,[],{...coverage,decode_tokens:1}).steady_state_no_weight_copy==="PASS");
  const a=compareMatched(makeTopology(4,"native"),makeModel(4));check("matched three-way model comparison",a.cpu_only.status==="MODELLED"&&a.split_model.status==="PASS"&&a.independent_workers.status==="MODELLED");
  return out;
}

function estimateLoad(t,m,p,opts={}){
  validatePlan(t,m,p);need(p.admission==="FIT_ESTIMATE","load requires fit estimate");const chunk=integer(opts.chunk_bytes??8*1024*1024,"chunk",1);need(chunk<=8*1024*1024,"load chunk bound");const rows=[];let total=0,unknown=false;
  for(const d of p.devices){const bytes=d.memory.weights_bytes,full=Math.floor(bytes/chunk),rest=bytes%chunk;let us=0;for(const [n,count] of [[chunk,full],[rest,rest?1:0]])if(count){const x=transfer(t,"host",d.id,n,opts);if(x.modelled_us===null){unknown=true;us=null;break;}us+=count*x.modelled_us;}if(us!==null)total+=us;rows.push({from:"host",to:d.id,purpose:"weight",logical_bytes:bytes,modelled_api_copy_bytes:bytes,modelled_copy_count:full+(rest?1:0),observed_wire_bytes:null,modelled_us:us});}
  return {scope:"modelled",stage:"load",status:unknown?"INCONCLUSIVE":"MODELLED",serial_load_us:unknown?null:total,rows,limitations:"GPU weight copies only. Excludes file IO, page faults, allocation, CPU PLE read/load and verification; no measurement."};
}

function moreTests(){
  const names=[];const c=(n,v)=>{need(v,n);names.push(n);};const t=makeTopology(4,"mixed"),m=makeModel(7);
  // Separate reference enumerates all combinations/orderings and cut points and recomputes
  // budgets and objective without using optimize() or segment().
  for(const strategy of ["equal-layer","byte-balanced","compute-aware","link-aware"]){
    const speeds={gpu0:.8,gpu1:1.2,gpu2:.9,gpu3:1.1},n=3,p=optimize(t,m,n,strategy,speeds);
    const targetN=m.layers.length/n,targetB=(m.layers.reduce((s,l)=>s+l.tensors.reduce((a,b)=>a+b.bytes,0),0)+m.embedding.bytes+m.output.bytes)/n,targetC=m.layers.reduce((s,l)=>s+l.compute_us,0)/n;
    const reference=(order,cuts)=>{let cost=0;for(let k=0;k<n;k++){const start=cuts[k],end=cuts[k+1],d=t.devices.find(x=>x.id===order[k]);let w=0,kv=0,rc=0,compute=0;for(let i=start;i<end;i++){const l=m.layers[i];for(const tensor of l.tensors)w+=tensor.bytes;kv+=l.kv_bytes;rc+=l.recurrent_bytes;compute+=l.compute_us;}if(start===0)w+=m.embedding.bytes;if(end===m.layers.length)w+=m.output.bytes;if(w+kv+rc+m.device_workspace_bytes+m.device_reserve_bytes+m.device_other_bytes>d.memory_free_bytes)return Infinity;const work=compute/speeds[d.id]/targetC;cost+=strategy==="equal-layer"?((end-start)/targetN-1)**2:strategy==="byte-balanced"?(w/targetB-1)**2:(work-1)**2+.05*work;if(strategy==="link-aware"&&k){const prev=t.devices.find(x=>x.id===order[k-1]);cost+=(transfer(t,prev.id,d.id,m.activation_bytes).modelled_us??1e6)/targetC+(prev.board_id===d.board_id?0:.15);}}return cost;};
    let best=Infinity;for(const a of t.devices)for(const b of t.devices)for(const d of t.devices)if(new Set([a.id,b.id,d.id]).size===3)for(let i=1;i<6;i++)for(let j=i+1;j<7;j++)best=Math.min(best,reference([a.id,b.id,d.id],[0,i,j,7]));
    const actual=reference(p.devices.map(x=>x.id),[0,...p.devices.map(x=>x.layers[0].end)]);c("independent exhaustive "+strategy,Math.abs(best-actual)<1e-10);
  }
  const p=optimize(t,m,3);const s=simulate(t,m,p,{requests:2,tokens:4,prefill_tokens:4,microbatch:2});c("separate stage windows",s.decode_window_us>0&&s.prefill_window_us>0&&s.decode_window_tokens_per_second>0);
  const load=estimateLoad(t,m,p);c("load bytes match GPU weights",load.rows.reduce((s,x)=>s+x.logical_bytes,0)===p.devices.reduce((s,d)=>s+d.memory.weights_bytes,0)&&load.rows.every(r=>r.observed_wire_bytes===null));
  return names;
}
export {estimateLoad, moreTests, extraTests, validateTopology, linkPath, transfer, makeTopology, makeModel, optimize, validatePlan, simulate, account, traceReceipt, compareMatched, launchHandoff, runTests, canonical, sha256};
