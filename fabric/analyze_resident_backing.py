import json,re,statistics
from pathlib import Path
def analyze(f):
    assert f["source_commit"]=="f461c23893b0dcb6d31c541ca3a7d8c61ccd07d5" and f["source_blob"]=="f8f002addadfe8ce4c31084c921be471395c3933"
    assert f["paired_all_routes_equal"] and f["paired_stdout_equal"]
    c,g=f["rows_cpu"],f["rows_gpu"]
    assert len(c)==len(g)==31 and f["oracle_values"]==31*16384
    gl=f["logs"]
    execute=[s for s in gl if s.startswith("K80_GROUP executed")]
    oracle=[s for s in gl if s.startswith("K80_GROUP oracle")]
    assert len(execute)==len(oracle)==31
    def vals(s): return dict(re.findall(r"(\w+)=([\w.:-]+)",s))
    e,o=list(map(vals,execute)),list(map(vals,oracle))
    for i,(x,y,p,q) in enumerate(zip(c,g,e,o)):
        assert x["layer"]==y["layer"]=="38" and x["quant"]==y["quant"]=="14,14,8"
        ids=list(map(int,x["ids"].split(",")))
        assert x["ids"]==y["ids"] and len(set(ids))==8 and all(0<=v<256 for v in ids)
        assert (int(p["cold"]),int(p["upload"]))==((1,1) if i==0 else (0,0))
        assert (int(p["weights"]),int(p["activation"]),int(p["output"]))==(285212672,4384,65536)
        assert int(q["elements"])==16384 and q["mismatch"]==q["bf16_crop_diff"]=="0"
    warm=list(zip(c[1:],g[1:],e[1:],o[1:]))
    residual=[float(y["down_ms"])-float(p["weight_validate_copy_ms"]) for x,y,p,q in warm]
    gaps=[r-float(x["down_ms"]) for r,(x,y,p,q) in zip(residual,warm)]
    def summary(x):return {k:round(v,6) for k,v in zip(("min","median","max"),(min(x),statistics.median(x),max(x)))}
    return dict(source_commit=f["source_commit"],source_blob=f["source_blob"],warm_calls=len(warm),exact_oracle_values=f["oracle_values"],
        full_bank_bytes=285212672,selected_bytes_per_warm=1114112*8,selected_bytes_over_30=1114112*8*30,
        payload_bytes=dict(activation=4384,output=65536,combined=69920,weight_warm=0),
        full_layer38_triplet_raw_bytes=(2*860160+1114112)*256,
        down_bank_plus_dispatch_bytes=285212672+4384+65536,
        cold_group_gpu_down_ms=float(g[0]["down_ms"]),cpu_down_ms=summary([float(x["down_ms"]) for x,y,p,q in warm]),
        gpu_down_ms=summary([float(y["down_ms"]) for x,y,p,q in warm]),
        measured_snapshot_ms=summary([float(p["weight_validate_copy_ms"]) for x,y,p,q in warm]),
        hypothetical_gpu_after_zero_snapshot_ms=summary(residual),
        hypothetical_paired_gpu_minus_cpu_ms=summary(gaps),hypothetical_wins=sum(z<0 for z in gaps),
        disposition="Keep CPU default; existing source cannot prove immutable GGML backing. Arithmetic removes only measured validation time, not a new GPU measurement.")
if __name__=="__main__":
    import sys
    from hashlib import sha1
    raw=Path(sys.argv[1]).read_bytes()
    blob=sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()
    assert blob=="f8f002addadfe8ce4c31084c921be471395c3933", "actual donor blob mismatch"
    v=json.loads(raw)
    f=dict(source_commit="f461c23893b0dcb6d31c541ca3a7d8c61ccd07d5",source_blob=blob,
           rows_cpu=v["paired_layer38_cpu"],rows_gpu=v["paired_layer38_gpu"],logs=v["all_gpu_group_logs"],
           oracle_values=v["oracle_values"],paired_all_routes_equal=v["paired_all_routes_equal"],paired_stdout_equal=v["paired_stdout_equal"])
    print(json.dumps(analyze(f),indent=2))

