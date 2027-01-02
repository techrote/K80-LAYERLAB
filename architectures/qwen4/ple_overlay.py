"""Header-only Qwen4 Q6 + external PLE overlay preflight.

Source contract: llama.cpp 74e7f44650e264c311e777cd894e24f9847dc050.
Never downloads, modifies, hashes payloads, executes, or loads weights.
Caller must separately verify full file identities and actual runtime dispatch.
"""
import argparse
import json
from pathlib import Path
from gguf_inventory import combine_shards, parse_file, Reader

NAME = "per_layer_token_embd.weight"
REVISION = "32a098ccfab6b92702735d15dc71ecc591d2ff68"
MODEL = "Xylolabs/Qwen4-35B-A3B-GGUF"
RUNTIME_SOURCE = "74e7f44650e264c311e777cd894e24f9847dc050"
EXPECTED_DIMS = (128, 160003584)
BINDINGS = {
    "Qwen4-35B-A3B-Q6_K-00001-of-00002.gguf": (44930605216, "0f9d87097e052fbd29dc2756db5345b82895f3bcde662067e8d3389c6342a4cc"),
    "Qwen4-35B-A3B-Q6_K-00002-of-00002.gguf": (7747822176, "9cd4fe0c4e7ed9f24ad10280330bc5ecf92098410c72ec6f98cb519013ca140b"),
    "ple-Qwen4-35B-A3B-BF16.gguf": (40960920384, "c1bbc30da49c81f30d1c266d63031d73c900b11f23b8d982e24d82d1835cecfe"),
    "ple-Qwen4-35B-A3B-Q8_0.gguf": (21760487680, "65d1eb9e0d854d03dd00a21d7322f9c03fdf8becd44c9944a45f8097ca21e829"),
}

def validate_overlay(backbone, overlay, dtype="BF16", expected_dims=EXPECTED_DIMS):
    """Exactly one matching PLE tensor, no other override or duplicate allowed."""
    if dtype not in ("BF16","Q8_0"):
        raise ValueError("supported candidate types are BF16 and Q8_0")
    base=combine_shards(backbone)
    matches=[t for t in base if t.name==NAME]
    if len(matches)!=1 or matches[0].dtype!="Q8_0" or tuple(matches[0].dims)!=tuple(expected_dims):
        raise ValueError("embedded Q8_0 PLE identity/shape mismatch")
    old=matches[0]
    if old.name+".scale" in {t.name for t in base}:
        raise ValueError("unsupported scaled FP8 backbone")
    if overlay["metadata"].get("general.architecture")!="qwen4exp":
        raise ValueError("overlay architecture mismatch")
    if any(k.startswith("split.") for k in overlay["metadata"]):
        raise ValueError("overlay must be standalone PLE-only")
    ts=overlay["tensors"]
    if len(ts)!=1 or ts[0].name!=NAME or tuple(ts[0].dims)!=tuple(expected_dims) or ts[0].dtype!=dtype:
        raise ValueError("overlay must contain exactly the matching PLE tensor and dtype")
    new=ts[0]
    if new.offset!=0 or overlay["data_start"]+new.nbytes!=overlay["file_size"]:
        raise ValueError("overlay contains a gap, truncation or trailing bytes")
    baseline=sum(t.nbytes for t in base)
    return {"status":"HEADER_COMPATIBLE_NOT_ADMITTED","base_tensor_count":len(base),
            "effective_tensor_count":len(base),"embedded_ple_bytes":old.nbytes,
            "external_ple_bytes":new.nbytes,"effective_packed_tensor_bytes":baseline-old.nbytes+new.nbytes,
            "baseline_packed_tensor_bytes":baseline,
            "extra_file_bytes":overlay["file_size"],
            "total_retained_file_bytes":sum(h["file_size"] for h in backbone)+overlay["file_size"],
            "dtype":dtype,"dims":tuple(new.dims),"data_start":overlay["data_start"],
            "payload_identity":"NOT VERIFIED","effective_runtime_override":"NOT RUN"}

def read_ple_metadata(stream, limit):
    """Capture only the selected PLE scalar and integer array header values."""
    r=Reader(stream,limit)
    if r.read(4)!=b"GGUF" or r.scalar("I")!=3:
        raise ValueError("invalid GGUF")
    nt,nk=r.scalar("Q"),r.scalar("Q")
    if not 0<nt<=100_000 or nk>100_000:
        raise ValueError("invalid header counts")
    selected={}
    seen=set()
    for _ in range(nk):
        k=r.string(); kind=r.scalar("I")
        if k in seen: raise ValueError("duplicate metadata key")
        seen.add(k)
        keep=k.startswith("qwen4exp.ple.") or k=="qwen4exp.embedding_length_per_layer_input"
        v=r.value(kind,keep)
        if keep: selected[k]=v
    return selected

def verify_hash_metadata(base, overlay, dtype):
    keys={"qwen4exp.ple."+k for k in ("layers","ngram_size","heads_per_ngram","conv_kernel","eos_token_id","image_token_id","layer_multipliers","head_offsets","head_vocab_sizes")}
    keys.add("qwen4exp.embedding_length_per_layer_input")
    if not keys.issubset(base): raise ValueError("missing backbone PLE metadata")
    if dtype=="BF16" and base!=overlay:
        raise ValueError("BF16 hash/layer metadata mismatch")
    if dtype=="Q8_0" and overlay and base!=overlay:
        raise ValueError("Q8 hash/layer metadata mismatch")
    return "exact match" if overlay else "external table has no PLE hash metadata; backbone authoritative"

def inspect_candidate(base_paths, external, dtype="BF16"):
    paths=[Path(p) for p in base_paths]+[Path(external)]
    expected_names=list(BINDINGS)[:2]+[f"ple-Qwen4-35B-A3B-{dtype}.gguf"]
    if [p.name for p in paths]!=expected_names:
        raise ValueError("pinned filename order mismatch")
    headers=[parse_file(p) for p in paths]
    for p,h in zip(paths,headers):
        if h["file_size"]!=BINDINGS[p.name][0]:
            raise ValueError("pinned file size mismatch")
    result=validate_overlay(headers[:-1],headers[-1],dtype)
    if result["base_tensor_count"]!=912:
        raise ValueError("pinned backbone tensor count mismatch")
    with paths[0].open("rb") as f:
        base_md=read_ple_metadata(f,headers[0]["data_start"])
    with paths[-1].open("rb") as f:
        external_md=read_ple_metadata(f,headers[-1]["data_start"])
    result["ple_hash_metadata"]=verify_hash_metadata(base_md,external_md,dtype)
    return {**result,"publisher":MODEL,"revision":REVISION,"runtime_source":RUNTIME_SOURCE,
            "expected_publisher_file_sha256":{p.name:BINDINGS[p.name][1] for p in paths}}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("q6_first"); p.add_argument("q6_second"); p.add_argument("overlay")
    p.add_argument("--dtype", choices=("BF16","Q8_0"),default="BF16")
    a=p.parse_args()
    print(json.dumps(inspect_candidate((a.q6_first,a.q6_second),a.overlay,a.dtype),indent=2))
