"""Host-only reference checks using exact pinned KAT header and tiny dispatch oracle."""
import json, math, sys
import kat_dual as k

def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected refusal")

def run(path):
    h=k.read_header(path)
    assert len(h["tensors"])==733
    assert sum(t["dtype"]=="Q6_K" for t in h["tensors"])==432
    assert sum(t["dtype"]=="F32" for t in h["tensors"])==301
    assert sum(t["bytes"] for t in h["tensors"])==15249162752
    assert h["data_start"]==10988928
    assert h["header_sha256"]==k.PIN["header_sha256"]
    assertions=6
    tests=[]
    for ctx,expect in [(512,"FIT_ESTIMATE"),(8192,"FIT_ESTIMATE"),(32768,"FIT_ESTIMATE"),(65536,"FIT_ESTIMATE"),(131072,"FIT_ESTIMATE"),(200000,"FIT_ESTIMATE"),(204800,"FIT_ESTIMATE"),(225000,"FIT_ESTIMATE"),(229376,"FIT_ESTIMATE"),(245760,"FIT_ESTIMATE"),(248341,"FIT_ESTIMATE"),(248342,"NO_FIT"),(256000,"NO_FIT"),(262144,"NO_FIT")]:
        m=k.describe(h,ctx)
        assert sum(l["kind"]=="attention" for l in m["layers"])==10
        assert sum(l["kind"]=="recurrent" for l in m["layers"])==30
        assert sum(l["kv_bytes"] for l in m["layers"])==ctx*2048*10
        assert sum(l["recurrent_bytes"] for l in m["layers"])==65863680
        p=k.dispatch_plan(m,[11*k.GIB]*2,512*1024**2,k.GIB,1024**2)
        assert p["admission"]==expect, (ctx,p["admission"])
        assertions+=5
        if expect=="FIT_ESTIMATE":
            assert p["devices"][0]["interval"]==[0,20] and p["devices"][1]["interval"]==[20,40]
            spans=k.assignments(m,p)
            flat=[t for d in spans for t in d["tensor_spans"]]
            assert len(flat)==len({t["name"] for t in flat})==733
            assert sum(t["bytes"] for t in flat)==15249162752
            assert all(t["file_offset"]==t["offset"]+h["data_start"] for t in flat)
            assert all(t["expert_stride_bytes"]==860160 and t["expert_count"]==128 for t in flat if "expert_count" in t)
            assert len([t for t in flat if "expert_count" in t])==120
            assert p["boundary"]["logical_bytes_per_token"]==8192 and p["boundary"]["planned_api_bytes_per_token"]==16384
            assert p["runtime_argv"] is None and not p["boundary"]["peer_assumed"]
            assertions+=8
        tests.append({"context":ctx,"result":expect,"required":[d["required_bytes"] for d in p["devices"]]})
    m=k.describe(h,32768)
    # Independent prefix brute arithmetic with asymmetric budget; validate all valid cuts and objective.
    budgets=[10*k.GIB,11*k.GIB]
    p=k.dispatch_plan(m,budgets,512*1024**2,k.GIB,1024**2)
    costs=[]
    edge0=sum(t["bytes"] for t in m["first"]);edge1=sum(t["bytes"] for t in m["last"])
    all_layer=[l["weights_bytes"]+l["kv_bytes"]+l["recurrent_bytes"] for l in m["layers"]]
    overhead=int(1.5*k.GIB)+8192
    for cut in range(1,40):
        a=sum(all_layer[:cut])+edge0+overhead
        b=sum(all_layer[cut:])+edge1+overhead
        if a<=budgets[0] and b<=budgets[1]:costs.append((max(a/budgets[0],b/budgets[1]),abs(a-b),cut))
    assert p["devices"][0]["interval"][1]==min(costs)[2]
    assert k.dispatch_plan(m,[7*k.GIB]*2,0,0,8192)["admission"]=="NO_FIT"
    assert k.dispatch_plan(m,[11*k.GIB]*2,0,0,8192,[400*1024**2]*2)["admission"]=="FIT_ESTIMATE"
    assert k.dispatch_plan(m,[11*k.GIB]*2,0,0,8192,[300*1024**2]*2)["admission"]=="NO_FIT"
    rejects(lambda:k.dispatch_plan(m,[11*k.GIB]*2,0,0,8191))
    rejects(lambda:k.describe(h,262145))
    rejects(lambda:k.describe(h,32768,33))
    bad={**p,"workspace_bytes":0}
    rejects(lambda:k.assignments(m,bad))
    rejects(lambda:k.assignments(k.describe(h,8192),p))
    assertions+=9
    for cut in range(1,4):
        actual,states,events=k.cpu_toy_dispatch([1.,2.,3.],[2,3,4,5],cut,12)
        expected=[1.,2.,3.];refstates=[]
        for fac in [2,3,4,5]:
            expected=[x*fac+i for i,x in enumerate(expected)]
            refstates.append(sum(expected))
        assert actual==expected and states==refstates
        assert events==[["gpu0","host",12],["host","gpu1",12]]
        assertions+=2
    rejects(lambda:k.cpu_toy_dispatch([1.,2.,3.],[2,3],1,11))
    assertions+=1
    return {"status":"PASS","scope":"actual local header arithmetic + synthetic CPU transfer/dispatch oracle; no CUDA calls", "assertions":assertions,"matrix":tests}

if __name__=="__main__":
    print(json.dumps(run(sys.argv[1]),indent=2))

