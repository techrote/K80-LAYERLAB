import ctypes as C,struct,math,random,pathlib,json,subprocess,hashlib,argparse
P=C.c_uint64; V=C.c_void_p; I=C.c_int; U=C.c_uint; S=C.c_size_t; F=C.c_float
parser=argparse.ArgumentParser(description="Bounded, independent packed Q8xQ8 native K80 verification (Windows CUDA Driver API).")
parser.add_argument("--cubin",required=True,type=pathlib.Path,help="Exact qualified SM37 cubin")
parser.add_argument("--output",required=True,type=pathlib.Path,help="Fresh JSON result path")
parser.add_argument("--selected-pci",required=True,help="Selected GK210 PCI BDF, e.g. 0000:0B:00.0")
parser.add_argument("--other-pci",required=True,help="Other GK210 PCI BDF, required idle")
args=parser.parse_args()
def canonical_pci(v):
    v=v.upper()
    fields=v.split(":")
    if len(fields)!=3 or len(fields[0]) not in (4,8): raise ValueError("PCI BDF must include domain")
    return fields[0].zfill(8)+":"+fields[1]+":"+fields[2]
selected=canonical_pci(args.selected_pci)
other=canonical_pci(args.other_pci)
if selected==other:parser.error("selected and other PCI devices must differ")
if args.output.exists():parser.error("--output must be a fresh path")
cubin=args.cubin.read_bytes()
assert hashlib.sha256(cubin).hexdigest()=="b2bbb4928f799b249bbb258b220e93a85c98f7a26c25f5987bf38e1d11cb0d75"
def ck(v,label):
    if v: raise RuntimeError(f"{label}: {v}")
def tele():
    rows=[r.split(", ") for r in subprocess.check_output(["nvidia-smi","--query-gpu=pci.bus_id,temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).splitlines() if canonical_pci(r.split(", ")[0]) in (selected,other)]
    if len(rows)!=2 or any(int(r[1])>=80 for r in rows) or any(int(r[2])!=0 for r in rows if canonical_pci(r[0])==other):raise RuntimeError(f"guard {rows}")
    return rows
samples=[tele()]
D=C.WinDLL("nvcuda.dll");ck(D.cuInit(0),"init"); dev=I();ck(D.cuDeviceGetByPCIBusId(C.byref(dev),selected[-12:].encode("ascii")),"PCI")
a=I(); b=I();ck(D.cuDeviceComputeCapability(C.byref(a),C.byref(b),dev),"cc");assert (a.value,b.value)==(3,7)
ctx=V(); mod=V();fn=V();ck(D.cuCtxCreate_v2(C.byref(ctx),0,dev),"context")
results=[]
try:
    ck(D.cuModuleLoadData(C.byref(mod),C.create_string_buffer(cubin)),"module");ck(D.cuModuleGetFunction(C.byref(fn),mod,b"q8q8_group4_warp4"),"function")
    rng=random.Random(42)
    def packed(n):
        return b"".join(struct.pack("<e32b",rng.choice([0.,2**-24,-2**-8,2**-5,0.25]),*[rng.randrange(-128,128) for _ in range(32)]) for i in range(n))
    def reference(w,x,nb,rows):
        out=[]
        for r in range(rows):
            values=[]
            for k in range(nb):
                wd,*wq=struct.unpack_from("<e32b",w,(r*nb+k)*34);xd,*xq=struct.unpack_from("<e32b",x,k*34)
                values.append(wd*xd*sum(a*b for a,b in zip(wq,xq)))
            out.append(math.fsum(values))
        return out
    for nb,rows,nonfinite in [(1,1,"none"),(2,1,"none"),(3,1,"none"),(4,1,"none"),(7,3,"none"),(8,4,"none"),(9,5,"none")]:
        samples.append(tele());w=b"".join(struct.pack("<e32b",1.,*[i%8+1]*32) for i in range(nb*rows));x=b"".join(struct.pack("<e32b",1.,*[1]*32) for i in range(nb));expected=reference(w,x,nb,rows)
        if nonfinite=="weights":w=w[:nb*34]+struct.pack("<H",0x7c00)+w[nb*34+2:];expected[1]=float("nan")
        if nonfinite=="activation":x=struct.pack("<H",0x7e00)+x[2:];expected=[float("nan")]*rows
        ptr=[]
        try:
            for buf in [w,x,bytes(rows*4)]:
                p=P();ck(D.cuMemAlloc_v2(C.byref(p),S(len(buf))),"alloc");ptr.append(p);ck(D.cuMemcpyHtoD_v2(p,C.create_string_buffer(buf,len(buf)),S(len(buf))),"upload")
            args=[*ptr,U(nb),U(rows)]; arr=(V*5)(*[C.cast(C.byref(v),V) for v in args]); shared=((17*nb+1)&~1)*2+nb*4
            ck(D.cuLaunchKernel(fn,(rows+3)//4,1,1,128,1,1,shared,None,arr,None),"launch");ck(D.cuCtxSynchronize(),"sync")
            output=(F*rows)();ck(D.cuMemcpyDtoH_v2(output,ptr[2],S(rows*4)),"download")
            errs=[]
            for got,exp in zip(output,expected):
                if math.isnan(exp):assert math.isnan(got),(got,exp)
                else:assert got==exp,(nb,rows,got,exp);errs.append(abs(got-exp))
            results.append({"nb":nb,"rows":rows,"nonfinite":nonfinite,"max_abs":max(errs,default=0),"nan_count":sum(math.isnan(v) for v in output)})
            print(results[-1],flush=True)
        finally:
            for p in ptr:ck(D.cuMemFree_v2(p),"free")
finally:
    if mod.value:D.cuModuleUnload(mod)
    D.cuCtxDestroy_v2(ctx)
samples.append(tele())
args.output.write_text(json.dumps({"pci":selected,"other_pci":other,"cubin_sha256":hashlib.sha256(cubin).hexdigest(),"checks":results,"telemetry":samples},indent=2))



