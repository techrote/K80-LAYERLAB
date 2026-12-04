import fs from "node:fs";
import {validateTopology, makeTopology, makeModel, optimize, simulate, account, launchHandoff, runTests, extraTests, traceReceipt, compareMatched, estimateLoad, moreTests} from "./lab.mjs";
const [cmd,...args]=process.argv.slice(2);
const read=p=>JSON.parse(fs.readFileSync(p,"utf8"));
try {
let out;
if(cmd==="test"&&!args.length)out={status:"PASS",tests:[...runTests(),...extraTests(),...moreTests()]};
else if(cmd==="fixture"&&args.length===2)out=makeTopology(Number(args[0]),args[1]);
else if(cmd==="model-fixture"&&args.length===1)out=makeModel(Number(args[0]));
else if(cmd==="validate-topology"&&args.length===1){validateTopology(read(args[0]));out={status:"PASS"};}
else if(cmd==="plan"&&args.length===4)out=optimize(read(args[0]),read(args[1]),Number(args[2]),args[3]);
else if(cmd==="simulate"&&args.length===4)out=simulate(read(args[0]),read(args[1]),read(args[2]),read(args[3]));
else if(cmd==="account"&&args.length===2)out=account(read(args[0]),read(args[1]));
else if(cmd==="load"&&args.length===4)out=estimateLoad(read(args[0]),read(args[1]),read(args[2]),read(args[3]));
else if(cmd==="trace"&&args.length===5)out=traceReceipt(read(args[0]),read(args[1]),read(args[2]),read(args[3]),read(args[4]));
else if(cmd==="compare"&&args.length===3)out=compareMatched(read(args[0]),read(args[1]),read(args[2]));
else if(cmd==="handoff"&&args.length===4)out=launchHandoff(read(args[0]),read(args[1]),read(args[2]),read(args[3]));
else throw Error("usage: test | fixture N variant | model-fixture N | validate-topology TOPO | plan TOPO MODEL N STRATEGY | simulate TOPO MODEL PLAN OPTIONS | account EVENTS COVERAGE | load TOPO MODEL PLAN OPTIONS | trace TOPO MODEL PLAN EVENTS COVERAGE | compare TOPO MODEL OPTIONS | handoff TOPO MODEL PLAN RUNTIME");
console.log(JSON.stringify(out,null,2));
}catch(e){console.error(e.message);process.exitCode=2;}
