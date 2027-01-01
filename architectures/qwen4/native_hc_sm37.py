"""Standalone tiny, deterministic Qwen4exp HC operator witness.
Usage: python -B native_hc_sm37.py --toolkit PATH --receipt out.json
Only synthetic inputs; no model loading, no full inference, no timing claim.
Runs an explicitly bounded sequence on each enumerated sm_37 device.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct

HC=4
B=128
P=C.c_uint64
I=C.c_int
F=C.c_float
S=C.c_size_t
V=C.c_void_p

def check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what}: {rc}")

def sig(x):
    if x>=0: return 1/(1+math.exp(-x))
    y=math.exp(x)
    return y/(1+y)

def rows_q8(rng, nrows, cols):
    if cols<=0 or cols%32: raise ValueError("Q8_0 row width is not a multiple of 32")
    out=bytearray()
    for i in range(nrows*(cols//32)):
        # Exercise distinct finite, half-exact scales including zero and a subnormal.
        d=(2**-11,2**-12,2**-13,0.0,2**-24)[i%5]
        out.extend(struct.pack("<e",d))
        out.extend(rng.randbytes(32))
    return bytes(out)

def project(w, xs, cols, rows, scale):
    stride=cols//32*34
    if len(w)!=rows*stride or any(len(x)!=cols for x in xs):
        raise ValueError("invalid packed matrix/vector dimensions")
    out=[[] for x in xs]
    for row in range(rows):
        weights=[]
        off=row*stride
        for p in range(off,off+stride,34):
            d,*q=struct.unpack_from("<e32b",w,p)
            if not math.isfinite(d): raise ValueError("nonfinite packed scale")
            weights.extend(a*d for a in q)
        for t,x in enumerate(xs):
            out[t].append(scale*math.fsum(a*b for a,b in zip(weights,x)))
    return out

def f32(v): return list((F*len(v))(*v))
def flatten(v): return [a for row in v for a in row]
def fixture(h,rank,nt,head,seed):
    if h<=0 or rank<=0 or (HC*h)%32 or rank%32 or not 1<=nt<=2:
        raise ValueError("invalid bounded fixture")
    rng=random.Random(seed)
    x=f32([rng.uniform(-2,2)*(1+c%HC) for c in range(nt*HC) for j in range(h)])
    # Exact zero stream exercises zero input. Strongly distinct other streams and tokens.
    x[h:2*h]=[0.0]*h
    g=f32([rng.uniform(-1,2) for _ in range(HC*h)])
    u=f32([rng.uniform(-1,1) for _ in range(nt*h)])
    n=HC*h;rows=rank+(0 if head else HC)
    down=rows_q8(rng,rows,n); up=rows_q8(rng,n,rank)
    eps=F(1e-6).value
    xs=[]
    for t in range(nt):
        norm=[]
        for c in range(HC):
            vals=x[(t*HC+c)*h:(t*HC+c+1)*h]
            d=math.sqrt(math.fsum(a*a for a in vals)/h+eps)
            norm.extend(a/d*b for a,b in zip(vals,g[c*h:(c+1)*h]))
        xs.append(norm)
    all_rows=project(down,xs,n,rows,1/HC)
    lo=[[a*sig(a) for a in row[:rank]] for row in all_rows]
    gate=project(up,lo,rank,n,1)
    mixed=[math.fsum(xs[t][c*h+j]*sig(gate[t][c*h+j]) for c in range(HC))/HC
           for t in range(nt) for j in range(h)]
    out=None if head else [x[(t*HC+c)*h+j]+2*sig(all_rows[t][rank+c])*u[t*h+j]
           for t in range(nt) for c in range(HC) for j in range(h)]
    return x,g,u,down,up,eps,rows,{"norm":flatten(xs),"down":flatten(all_rows),
          "silu":flatten(lo),"gate":flatten(gate),"mixed":mixed,**({"scatter":out} if not head else {})}

def compile_ptx(root, source):
    lib=next(root.glob("cuda_nvrtc/*/lib/nvrtc64_112_0.dll"))
    # Older NVRTC's internal LoadLibrary follows cwd/PATH, not merely Python add_dll_directory.
    oldpath=os.environ["PATH"];oldcwd=os.getcwd()
    with os.add_dll_directory(str(lib.parent)):
        try:
            os.environ["PATH"]=str(lib.parent)+os.pathsep+oldpath
            os.chdir(lib.parent)
            builtins=C.CDLL(str(lib.parent/"nvrtc-builtins64_114.dll"))
            R=C.CDLL(str(lib))
            prog=V()
            check(R.nvrtcCreateProgram(C.byref(prog),source,b"native_hc_sm37.cu",0,None,None),"nvrtcCreateProgram")
            try:
                opt=(C.c_char_p*1)(b"--gpu-architecture=compute_37")
                rc=R.nvrtcCompileProgram(prog,1,opt)
                sz=S();check(R.nvrtcGetProgramLogSize(prog,C.byref(sz)),"log size")
                log=C.create_string_buffer(max(1,sz.value))
                check(R.nvrtcGetProgramLog(prog,log),"log")
                if rc: raise RuntimeError(log.value.decode(errors="replace"))
                check(R.nvrtcGetPTXSize(prog,C.byref(sz)),"PTX size")
                ptx=C.create_string_buffer(sz.value)
                check(R.nvrtcGetPTX(prog,ptx),"PTX")
                return ptx, log.value.decode(errors="replace")
            finally:
                check(R.nvrtcDestroyProgram(C.byref(prog)),"destroy program")
        finally:
            os.chdir(oldcwd);os.environ["PATH"]=oldpath

def validate(got,expected):
    if len(got)!=len(expected):raise AssertionError("length")
    err=0.0
    for i,(a,b) in enumerate(zip(got,expected)):
        if not math.isfinite(a) or abs(a-b)>3e-5+3e-5*abs(b):
            raise AssertionError(f"mismatch at {i}: {a} vs {b}")
        err=max(err,abs(a-b))
    return {"values":len(got),"max_abs_error":err}

def run_on(D,device,ptx,fixtures):
    ctx=V();module=V(); dev=I()
    check(D.cuDeviceGet(C.byref(dev),device),"device")
    ma=I();mi=I()
    check(D.cuDeviceComputeCapability(C.byref(ma),C.byref(mi),dev),"capability")
    if (ma.value,mi.value)!=(3,7):raise ValueError("refusing non-sm_37 device")
    check(D.cuCtxCreate_v2(C.byref(ctx),0,dev),"context")
    result=[]
    alloc=[]
    def reserve(nbytes):
        p=P();check(D.cuMemAlloc_v2(C.byref(p),S(nbytes)),"alloc");alloc.append(p);return p
    def put(v):
        data=C.create_string_buffer(v,len(v)) if isinstance(v,bytes) else (F*len(v))(*v)
        p=reserve(C.sizeof(data))
        check(D.cuMemcpyHtoD_v2(p,data,S(C.sizeof(data))),"upload");return p
    def pull(p,n):
        data=(F*n)();check(D.cuMemcpyDtoH_v2(data,p,S(C.sizeof(data))),"download");return list(data)
    def launch(name,grid,*args):
        f=V();check(D.cuModuleGetFunction(C.byref(f),module,name.encode()),"function "+name)
        ar=(V*len(args))(*(C.cast(C.byref(a),V) for a in args))
        check(D.cuLaunchKernel(f,grid,1,1,B,1,1,0,None,ar,None),"launch "+name)
    def divup(n):return (n+B-1)//B
    try:
        check(D.cuModuleLoadData(C.byref(module),ptx),"module")
        for h,rank,nt,head,seed,data in fixtures:
            x,g,u,wd,wu,eps,rows,expected=data
            n=HC*h;pX=put(x);pG=put(g);pU=put(u);pD=put(wd);pW=put(wu)
            pN=reserve(nt*n*4);pA=reserve(nt*rows*4);pL=reserve(nt*rank*4)
            pGate=reserve(nt*n*4);pMix=reserve(nt*h*4)
            launch("hc_norm",nt*HC,pX,pG,pN,I(h),F(eps))
            launch("q8_project",nt*rows,pD,pN,pA,I(n),I(rows),F(1/HC))
            launch("hc_silu",divup(nt*rank),pA,pL,I(rank),I(rows),I(nt))
            launch("q8_project",nt*n,pW,pL,pGate,I(rank),I(n),F(1))
            launch("hc_pre",divup(nt*h),pN,pGate,pMix,I(h),I(nt))
            buffers={"norm":(pN,nt*n),"down":(pA,nt*rows),"silu":(pL,nt*rank),
                     "gate":(pGate,nt*n),"mixed":(pMix,nt*h)}
            if not head:
                pOut=reserve(nt*n*4)
                launch("hc_post",divup(nt*n),pX,pU,pA,pOut,I(h),I(rank),I(rows),I(nt))
                buffers["scatter"]=(pOut,nt*n)
            check(D.cuCtxSynchronize(),"synchronize")
            checks={name:validate(pull(p,c),expected[name]) for name,(p,c) in buffers.items()}
            result.append({"h":h,"rank":rank,"tokens":nt,"head":head,"seed":seed,"checks":checks})
            for p in alloc:check(D.cuMemFree_v2(p),"free")
            alloc.clear()
        return result
    finally:
        for p in alloc:D.cuMemFree_v2(p)
        if module.value:D.cuModuleUnload(module)
        D.cuCtxDestroy_v2(ctx)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--toolkit",required=True,type=Path);ap.add_argument("--receipt",required=True,type=Path)
    opt=ap.parse_args()
    # CPU oracle/refusals before any GPU context.
    for bad in [(31,32,1,False,1),(32,31,1,False,1),(32,32,3,False,1)]:
        try:fixture(*bad)
        except ValueError:continue
        raise AssertionError("invalid shape admitted")
    try:project(struct.pack("<e32b",float("inf"),*([0]*32)),[[0.]*32],32,1,1)
    except ValueError:pass
    else:raise AssertionError("nonfinite scale admitted")
    shapes=[(32,32,2,True,1901),(2048,256,2,False,1902)]
    fixtures=[(*v,fixture(*v)) for v in shapes]
    source=Path(__file__).with_suffix(".cu").read_bytes()
    ptx,log=compile_ptx(opt.toolkit,source)
    if b".target sm_37" not in ptx.raw:raise RuntimeError("unexpected PTX target")
    D=C.WinDLL("nvcuda.dll");check(D.cuInit(0),"cuInit")
    count=I();check(D.cuDeviceGetCount(C.byref(count)),"count")
    if count.value!=2:raise ValueError("expected exactly two devices for qualification")
    devs=[]
    for i in range(count.value):
        devs.append({"device":i,"fixtures":run_on(D,i,ptx,fixtures)})
    receipt={"schema":"qwen4exp-hc-f32-q8-sm37-v1","scope":"synthetic bounded standalone native operator, no real weights",
             "ptx_target":"sm_37","ptx_sha256":hashlib.sha256(ptx.raw).hexdigest(),
             "source_sha256":hashlib.sha256(source).hexdigest(),"compile_log":log,
             "cpu_refusal_checks":4,"devices":devs}
    opt.receipt.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt))
if __name__=="__main__":main()
