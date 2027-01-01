/* Offline resident-expert grouping screen; immutable saved receipt only.
 * Run: node hot-expert-group-screen.cjs receipt.json [output.json]
 * Placement maps use training only; holdout never ranks or fills a map.
 */
function invariant(b,m){if(!b)throw Error(m);}
function analyze(receipt){
 const p=receipt.profile, L=40,K=8,E=256;
 const costs=Array(L).fill(0), kinds=Array.from({length:L},()=>new Set());
 for(const m of p.metadata_shape){
  invariant(Number.isInteger(m.layer)&&m.layer>=0&&m.layer<L&&m.experts===E&&
    ['gate','up','down'].includes(m.kind)&&!kinds[m.layer].has(m.kind)&&
    Number.isSafeInteger(m.bytes_per_expert)&&m.bytes_per_expert>0,'invalid grouped expert metadata');
  const d=m.kind==='down';invariant(m.width===(d?512:2048)&&m.rows===(d?2048:512),'shape mismatch');
  kinds[m.layer].add(m.kind);costs[m.layer]+=m.bytes_per_expert;
 }
 invariant(kinds.every(s=>s.size===3),'incomplete mixed expert triplet');
 for(const rows of [p.training,p.holdout]){
  invariant(rows.length===31,'incomplete saved decode trial');
  for(const t of rows){invariant(Object.keys(t).length===L,'invalid layer count');
   for(let l=0;l<L;l++){const ids=t[l];invariant(ids?.length===K&&new Set(ids).size===K&&
      ids.every(e=>Number.isInteger(e)&&e>=0&&e<E),'invalid top-k route');}
  }
 }
 invariant(p.budget_bytes<=p.gpu_total_bytes-p.gpu_existing_used_bytes-p.reserve_bytes&&p.budget_bytes>0,'invalid budget');
 const blank=()=>Array.from({length:L},()=>new Set());
 const count=Array.from({length:L},()=>Array(E).fill(0));
 for(const t of p.training)for(let l=0;l<L;l++)for(const e of t[l])count[l][e]++;
 function bytes(map){return map.reduce((n,s,l)=>n+s.size*costs[l],0);}
 function score(map,rows){
  const hist=Array(K+1).fill(0);
  for(const t of rows)for(let l=0;l<L;l++)hist[t[l].filter(e=>map[l].has(e)).length]++;
  const eligible={};for(let k=1;k<=K;k++)eligible[k]={groups:hist.slice(k).reduce((a,b)=>a+b,0),resident_choices:hist.slice(k).reduce((a,b,i)=>a+b*(i+k),0)};
  return {hist,hits:eligible[1].resident_choices,eligible};
 }
 function packageMap(name,map,budget){
  invariant(bytes(map)<=budget,'placement exceeded budget');
  return {name,budget,bytes:bytes(map),unused:budget-bytes(map),full_layers:map.flatMap((s,l)=>s.size===E?[l]:[]),
   per_layer:map.map(s=>[...s].sort((a,b)=>a-b)),training:score(map,p.training),holdout:score(map,p.holdout)};
 }
 const fromObserved=()=>count.map(c=>new Set(c.flatMap((n,e)=>n?[e]:[])));
 function top(n){return count.map(c=>new Set(c.map((hits,e)=>({hits,e})).filter(x=>x.hits).sort((a,b)=>b.hits-a.hits||a.e-b.e).slice(0,n).map(x=>x.e)));}
 function complete(map,budget){
  let left=budget-bytes(map);invariant(left>=0,'initial placement over budget');
  let order=map.map((s,l)=>({l,missing:(E-s.size)*costs[l]})).sort((a,b)=>a.missing-b.missing||a.l-b.l);
  for(const {l,missing} of order){if(missing>left)continue;left-=missing;map[l]=new Set(Array.from({length:E},(_,e)=>e));}
  return map;
 }
 const maps=[];
 for(const n of [8,16,32,64]){const map=top(n);maps.push(packageMap('top-'+n,map,bytes(map)));}
 const observed=fromObserved(), observedBytes=bytes(observed);
 maps.push(packageMap('observed-all',observed,observedBytes));
 for(const budget of [bytes(top(32)),observedBytes,p.budget_bytes]){
  maps.push(packageMap('full-layer-only',complete(blank(),budget),budget));
 }
 maps.push(packageMap('observed-plus-full-layer-completion',complete(fromObserved(),p.budget_bytes),p.budget_bytes));
 function stats(a){invariant(a.length>0,'missing timing');a.sort((a,b)=>a-b);return {min:a[0],median:a[Math.floor(a.length/2)],max:a[a.length-1],count:a.length};}
 const field=(s,k)=>{const r=s.match(new RegExp(k+'=([0-9.]+)'));invariant(r,'missing '+k);return Number(r[1]);};
 const cpu=receipt.cpu.receipt.selected_log.filter(x=>x.includes('K80_HOT profile')).map(x=>field(x,'elapsed_ms'));
 const gp=receipt.gpu.receipt.selected_log;
 const warm=gp.filter(x=>x.includes('cold=0'));
 const warmGPU=gp.filter(x=>x.includes('K80_HOT profile')).slice(1).map(x=>field(x,'elapsed_ms'));
 invariant(cpu.length===17&&warm.length===16&&warmGPU.length===16,'timing count mismatch');
 return {scope:'saved actual singleton decode routes; no model/GPU execution; all maps hypothetical, complete mixed expert triplets, cold CPU fallback',total_triplet_bytes:costs.reduce((a,b)=>a+b*E,0),one_die_budget:p.budget_bytes,layer_triplet_bytes:costs,maps,
   actual_q8_single_expert:{cpu_ms:stats(cpu),checked_gpu_warm_ms:stats(warmGPU),
    snapshot_ms:stats(warm.map(x=>field(x,'weight_validate_copy_ms'))),
    activation_bytes:544,output_bytes:8192,cold_weight_bytes:1114112,
    caveat:'single selected Q8 down only; no complete mixed operator; timing not reusable as whole-FFN benchmark'}};
}
if(typeof module!=='undefined')module.exports={analyze};
if(typeof require!=='undefined'&&require.main===module){const fs=require('node:fs');const r=analyze(JSON.parse(fs.readFileSync(process.argv[2],'utf8')));const out=JSON.stringify(r,null,2)+'\n';if(process.argv[3])fs.writeFileSync(process.argv[3],out);else process.stdout.write(out);}
