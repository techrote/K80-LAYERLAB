"""Bounded GGUF v3 metadata-only reader for split Qwen4 archives.

No mmap, model weights, tensor reads, downloads or GPU dispatch. Input can be a
local file or caller-owned bounded header stream; fail closed on unknown layout.
"""
import re
import struct
from dataclasses import dataclass
from math import prod

# ggml enum type -> (name, block elements, packed block bytes).
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 23: ("IQ4_NL", 32, 18),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
    27: ("I64", 1, 8), 28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}
MAX_HEADER = 32 * 1024 * 1024
SCALARS = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}

@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple
    dtype: str
    offset: int
    nbytes: int

class Reader:
    def __init__(self, stream, limit):
        if not 24 <= limit <= MAX_HEADER:
            raise ValueError("invalid header bound")
        self.stream, self.limit, self.pos = stream, limit, 0

    def read(self, n):
        if n < 0 or n > self.limit-self.pos:
            raise ValueError("header exceeds configured bound")
        value = self.stream.read(n)
        if len(value)!=n:
            raise ValueError("truncated GGUF header")
        self.pos += n
        return value

    def scalar(self, fmt):
        return struct.unpack("<"+fmt, self.read(struct.calcsize("<"+fmt)))[0]

    def string(self, keep=True):
        n=self.scalar("Q")
        raw=self.read(n)
        return raw.decode("utf-8") if keep else None

    def value(self, t, keep=False, depth=0):
        if t in SCALARS:
            result=self.scalar(SCALARS[t])
            return result if keep else None
        if t==8: return self.string(keep)
        if t!=9 or depth: raise ValueError("unsupported/nested metadata type")
        item, n=self.scalar("I"), self.scalar("Q")
        if n>2_000_000: raise ValueError("metadata array too long")
        if item in SCALARS and not keep:
            self.read(n*struct.calcsize("<"+SCALARS[item]))
            return None
        if item not in SCALARS and item!=8:
            raise ValueError("unsupported array type")
        if keep and n>4096: raise ValueError("selected metadata array too long")
        vals=[] if keep else None
        for _ in range(n):
            x=self.value(item,keep,depth+1)
            if keep: vals.append(x)
        return vals

def parse_header(stream, file_size, limit=MAX_HEADER):
    r=Reader(stream,limit)
    if r.read(4)!=b"GGUF" or r.scalar("I")!=3:
        raise ValueError("only little-endian GGUF v3 accepted")
    nt, nk=r.scalar("Q"),r.scalar("Q")
    if not 0<nt<=100_000 or nk>100_000:
        raise ValueError("header count bounds")
    meta, seen = {},set()
    for _ in range(nk):
        key=r.string()
        if key in seen: raise ValueError("duplicate metadata key")
        seen.add(key)
        typ=r.scalar("I")
        keep=key.startswith(("general.","split.","qwen4")) and typ!=9
        value=r.value(typ,keep)
        if keep: meta[key]=value
    alignment=meta.get("general.alignment",32)
    if type(alignment)!=int or alignment<=0 or alignment>4096 or alignment&(alignment-1):
        raise ValueError("invalid alignment")
    tensors=[]; seen=set()
    for _ in range(nt):
        name=r.string()
        nd=r.scalar("I")
        if name in seen or not 1<=nd<=4:
            raise ValueError("duplicate tensor or invalid rank")
        seen.add(name)
        dims=tuple(r.scalar("Q") for _ in range(nd))
        kind, off=r.scalar("I"),r.scalar("Q")
        if kind not in TYPES: raise ValueError(f"unimplemented GGML type {kind} for {name}")
        dtype, block, size=TYPES[kind]
        if not all(dims) or dims[0]%block or off%alignment:
            raise ValueError(f"bad row block/alignment for {name}")
        nbytes=prod(dims)//block*size
        tensors.append(Tensor(name,dims,dtype,off,nbytes))
    start=(r.pos+alignment-1)//alignment*alignment
    end=0
    for tensor in sorted(tensors,key=lambda t:t.offset):
        if tensor.offset<end or start+tensor.offset+tensor.nbytes>file_size:
            raise ValueError(f"overlap/out of range: {tensor.name}")
        end=tensor.offset+tensor.nbytes
    return {"metadata":meta,"data_start":start,"header_read":r.pos,"tensors":tensors,
            "file_size":file_size}

def parse_file(path):
    """Explicit caller local archive; read exclusively metadata."""
    from pathlib import Path
    p=Path(path)
    with p.open("rb") as f:
        return parse_header(f,p.stat().st_size)

def combine_shards(shards):
    """Strict exact split coverage, architecture and unique tensor names."""
    if not shards: raise ValueError("no shards")
    md=[s["metadata"] for s in shards]
    if len(shards)>1 or any(m.get("split.count",1)>1 for m in md):
        if any(m.get("split.count")!=len(shards) for m in md) or sorted(m.get("split.no",-1) for m in md)!=list(range(len(shards))):
            raise ValueError("split set incomplete")
        if any(m.get("split.tensors.count")!=sum(len(s["tensors"]) for s in shards) for m in md):
            raise ValueError("tensor count mismatch")
    architecture={m.get("general.architecture") for m in md if "general.architecture" in m}
    if len(architecture)!=1 or not next(iter(architecture)).startswith("qwen4"):
        raise ValueError("not a single Qwen4 architecture")
    items=[t for s in shards for t in s["tensors"]]
    if len({t.name for t in items})!=len(items): raise ValueError("duplicate tensors across shards")
    return items

def summarize(tensors, layers=40, experts=256):
    """Map packed split GGUF to stage inventory, rejecting unclassified tensors.

    Dense bytes include every per-layer non-routed tensor; expert banks must
    be three separate rank-3 gate/up/down matrices with the expert axis last.
    This is byte accounting, not a loaded-resource or runtime-layout claim.
    """
    names={t.name:t for t in tensors}
    ple=names.pop("per_layer_token_embd.weight")
    inp=names.pop("token_embd.weight")
    out=names.pop("output.weight")
    if len(ple.dims)!=2 or ple.dims[0]*16!=2048:
        raise ValueError("PLE row shape mismatch")
    groups=[[] for _ in range(layers)]
    mtp=[]
    global_tensors=[]
    for t in names.values():
        m=re.fullmatch(r"blk\.(\d+)\.(.+)",t.name)
        if m and int(m[1])<layers: groups[int(m[1])].append(t)
        elif m and int(m[1])==layers: mtp.append(t)
        elif m: raise ValueError(f"out-of-range block: {t.name}")
        else: global_tensors.append(t)
    rows=[]
    for i, group in enumerate(groups):
        bank=[t for t in group if re.fullmatch(r"blk\.\d+\.ffn_(gate|up|down)_exps\.weight",t.name)]
        dense=[t for t in group if t not in bank]
        if len(bank)!=3 or not dense or any(t.dims!=( (512,2048,experts) if ".ffn_down_exps." in t.name else (2048,512,experts)) or t.nbytes%experts for t in bank):
            raise ValueError(f"invalid expert bank at {i}")
        rows.append({"layer":i,"dense_bytes":sum(t.nbytes for t in dense),"max_dense_tensor_bytes":max(t.nbytes for t in dense),
                     "expert_bytes":sum(t.nbytes//experts for t in bank),"packed_expert_bank_bytes":sum(t.nbytes for t in bank),
                     "expert_formats":{t.name.split(".")[-2]:t.dtype for t in bank}})
    return {"ple_bytes":ple.nbytes,"ple_dtype":ple.dtype,"ple_dims":ple.dims,"input_bytes":inp.nbytes,"output_bytes":out.nbytes,
            "global_tensors":{t.name:t.nbytes for t in global_tensors},"layers":rows,
            "optional_mtp_tensor_bytes":sum(t.nbytes for t in mtp),"optional_mtp_tensor_count":len(mtp),
            "total_tensor_bytes":sum(t.nbytes for t in tensors)}

if __name__ == "__main__":
    import argparse
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", nargs="+", help="all local shard paths, no weights read")
    args = p.parse_args()
    headers = [parse_file(path) for path in args.shard]
    print(json.dumps(summarize(combine_shards(headers)), indent=2, sort_keys=True))
