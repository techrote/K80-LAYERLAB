import {routeQwen4,splitQwen4} from "./moe_ffn_oracle.mjs";
const close=(a,b)=>Math.abs(a-b)<=1e-12*Math.max(1,Math.abs(a),Math.abs(b));
const assert=(x,s)=>{if(!x)throw Error(s);};
let tests=0;
function check(name,fn){fn();tests++;console.log("PASS "+name);}
const x=[1,-2], router=[[3,0],[4,1],[-1,-1],[1,1]];
const e={gate:[[1,0],[0,1]],up:[[2,0],[0,3]],down:[[1,0],[0,1]]};
const fused={gateUp:[...e.gate,...e.up],down:e.down};
const experts=[e,fused,e,fused],shared=e,sg=[1,0];
const run=(hot,options={},bank=experts)=>splitQwen4(x,router,bank,shared,sg,new Set(hot),2,options);
const equal=(a,b)=>a.length===b.length&&a.every((v,i)=>close(v,b[i]));
check("published shape 256 routed / 8 selected",()=>{
 const r=routeQwen4(Array.from({length:256},(_,i)=>i/32));
 assert(JSON.stringify(r.ids)===JSON.stringify([255,254,253,252,251,250,249,248]),"ids");
 assert(close(r.weights.reduce((a,b)=>a+b),1),"renormalization");
});
check("router scale and no-scale sentinel",()=>{
 const a=routeQwen4([2,1,0],2),b=routeQwen4([2,1,0],2,{weightScale:2}),c=routeQwen4([2,1,0],2,{weightScale:0});
 assert(equal(b.weights,a.weights.map(v=>2*v))&&equal(c.weights,a.weights),"scale");
});
check("positive epsilon after full-softmax selected sum",()=>{
 const p=routeQwen4([0,0,0,0],2,{normEps:0.5});
 assert(equal(p.weights,[0.25,0.25]),"epsilon/global normalization");
});
check("fused gate/up row split and independently calculated nonlinear output",()=>{
 const r=run([0,1]);
 const a=2/(1+Math.exp(-1)),b=12/(1+Math.exp(2)),s=1/(1+Math.exp(-1));
 assert(equal(r.unsplit,[a*(1+s),b*(1+s)]),"SwiGLU/down/shared sigmoid");
 assert(equal(r.shared,[a*s,b*s]),"shared once");
 assert(equal(r.unsplit,run([0,1],{},[e,e,e,e]).unsplit),"fused vs separate");
});
check("all 16 residency patterns preserve output and exact selected IDs",()=>{
 const baseline=run([]);assert(JSON.stringify(baseline.ids)==="[0,1]","routing distinct logits fixture");
 for(let mask=0;mask<16;mask++){
   const hot=Array.from({length:4},(_,i)=>i).filter(i=>mask&(1<<i));
   const r=run(hot);
   assert(equal(r.split,baseline.unsplit)&&equal(r.unsplit,baseline.unsplit),"mixed sum");
   assert(r.ownership.every((v,i)=>v===(hot.includes(r.ids[i])?"device":"host")),"ownership");
 }
});
check("different routed experts, original global weights applied after nonlinear down",()=>{
 const scaled={...fused,down:[[3,0],[0,-2]]};
 const r=run([0],{},[e,scaled,e,e]);
 const a=2/(1+Math.exp(-1)),b=12/(1+Math.exp(2)),s=1/(1+Math.exp(-1)),w=1/(1+Math.exp(-1));
 assert(equal(r.device,[a*w,b*w]),"device contribution");
 assert(equal(r.host,[3*a*(1-w),-2*b*(1-w)]),"host contribution");
 assert(equal(r.split,[a*(w+3*(1-w)+s),b*(w-2*(1-w)+s)]),"weighted sum");
});
check("negative, saturated logits remain finite",()=>{
 const r=routeQwen4([1000,999,-1000],2);
 assert(r.weights.every(Number.isFinite)&&close(r.weights[0],1/(1+Math.exp(-1))),"stable softmax");
});
check("malformed rank and ambiguous fused format fail",()=>{
 for(const fn of [()=>routeQwen4([NaN],1),()=>routeQwen4([1],2),()=>run([8]),()=>run([],{weightScale:-1}),()=>run([],{},[{...e,gateUp:fused.gateUp},e,e,e])]){
   let threw=false;try{fn();}catch{threw=true;}assert(threw,"reject invalid");
 }
});
console.log(tests+" focused controls passed");
