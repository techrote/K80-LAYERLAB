// Qwen4 routed/shared FFN host algebra, not runtime or GPU qualification.
// Pinned llama.cpp 74e7f44650e264c311e777cd894e24f9847dc050,
// src/models/qwen4exp.cpp build_layer_ffn; src/llama-graph.cpp build_moe_ffn.
// Matrices below are plain dense row-major host arrays, not GGUF tensor bytes.
function need(x,m){if(!x)throw Error(m);}
function vector(v,n){need(Array.isArray(v)&&v.length===n&&v.every(Number.isFinite),"vector shape/value");return v;}
function dot(a,b){return a.reduce((s,x,i)=>s+x*b[i],0);}
function mm(w,x,n){need(Array.isArray(w)&&w.length===n,"matrix rows");return w.map(r=>dot(vector(r,x.length),x));}
function sig(x){return x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));}
function expert(x,e){
  const n=e.down?.[0]?.length;
  need(Number.isSafeInteger(n)&&n>0,"expert width");
  let g,u;
  if(e.gateUp!==undefined){
    need(e.gate===undefined&&e.up===undefined,"ambiguous fused/split weights");
    const y=mm(e.gateUp,x,2*n);
    g=y.slice(0,n);u=y.slice(n);
  }else{g=mm(e.gate,x,n);u=mm(e.up,x,n);}
  return vector(mm(e.down,g.map((z,i)=>z*sig(z)*u[i]),x.length),x.length);
}
export function routeQwen4(logits,k=8,{weightScale=1,normEps=0}={}){
  vector(logits,logits.length);
  need(Number.isSafeInteger(k)&&k>0&&k<=logits.length,"top-k");
  need(Number.isFinite(weightScale)&&weightScale>=0&&Number.isFinite(normEps)&&normEps>=0,"normalization");
  const max=Math.max(...logits), exp=logits.map(x=>Math.exp(x-max));
  const sum=exp.reduce((a,b)=>a+b,0), probs=exp.map(x=>x/sum);
  const ids=logits.map((_,i)=>i).sort((i,j)=>probs[j]-probs[i]||i-j).slice(0,k);
  const selected=ids.reduce((s,i)=>s+probs[i],0);
  const denom=normEps>0?selected+normEps:Math.max(selected,6.103515625e-5);
  // Zero scale is the upstream sentinel for no additional scaling.
  return {ids,weights:ids.map(i=>probs[i]/denom*(weightScale||1))};
}
export function splitQwen4(x,router,experts,shared,sharedGate,hot,k=8,options={}){
  vector(x,x.length);need(x.length>0&&router.length===experts.length,"router/expert count");
  need(hot instanceof Set&&[...hot].every(i=>Number.isSafeInteger(i)&&i>=0&&i<experts.length),"hot ID");
  const {ids,weights}=routeQwen4(mm(router,x,experts.length),k,options);
  const host=Array(x.length).fill(0),device=host.slice(),ordered=host.slice();
  const ownership=[];
  ids.forEach((id,j)=>{
    const y=expert(x,experts[id]),bucket=hot.has(id)?device:host;
    ownership.push(hot.has(id)?"device":"host");
    y.forEach((v,d)=>{const weighted=v*weights[j];bucket[d]+=weighted;ordered[d]+=weighted;});
  });
  const s=expert(x,shared).map(z=>z*sig(dot(vector(sharedGate,x.length),x)));
  const split=host.map((v,i)=>v+device[i]+s[i]);
  const unsplit=ordered.map((v,i)=>v+s[i]);
  vector(split,x.length);vector(unsplit,x.length);
  return {ids,weights,ownership,host,device,shared:s,split,unsplit};
}
