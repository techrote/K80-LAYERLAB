const {analyze}=require('./hot-expert-group-screen.cjs');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const raw=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const x=analyze(raw);
assert.equal(x.total_triplet_bytes,20732444672);
assert.equal(x.one_die_budget,10651435008);
assert.equal(x.maps[0].holdout.eligible[4].groups,0);
assert.equal(x.maps[2].holdout.eligible[4].groups,150);
assert.equal(x.maps[4].holdout.eligible[8].groups,13);
assert.equal(x.maps[7].full_layers.length,22);
assert.equal(x.maps[7].holdout.eligible[8].groups,682);
assert.equal(x.maps[8].full_layers.length,14);
assert.equal(x.maps[8].holdout.eligible[4].groups,770);
assert.equal(x.maps[8].holdout.eligible[8].groups,438);
const changed=structuredClone(raw);changed.profile.holdout=changed.profile.training;
assert.deepEqual(analyze(changed).maps.map(m=>m.per_layer),x.maps.map(m=>m.per_layer));
for(const m of x.maps){
 assert(m.bytes<=m.budget);assert.equal(m.training.hist.reduce((a,b)=>a+b),1240);assert.equal(m.holdout.hist.reduce((a,b)=>a+b),1240);
}
for(const mutate of [a=>a.profile.metadata_shape.pop(),a=>a.profile.metadata_shape[0].width=513,a=>a.profile.training[0][0][1]=a.profile.training[0][0][0],a=>a.profile.training[0][0][0]=256,a=>a.profile.holdout.pop(),a=>a.profile.budget_bytes=2**40,a=>a.gpu.receipt.selected_log=a.gpu.receipt.selected_log.filter(s=>!s.includes('cold=0'))]){
 const bad=structuredClone(raw);mutate(bad);assert.throws(()=>analyze(bad));
}
assert(x.actual_q8_single_expert.snapshot_ms.min>x.actual_q8_single_expert.cpu_ms.max);
console.log('Saved route grouping and negative controls PASS');
