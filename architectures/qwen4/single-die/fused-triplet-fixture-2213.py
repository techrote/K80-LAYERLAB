"""Bounded synthetic exact-width top8 packed resident experiment, no model.
Physical launch requires explicit --run-device. CPU default is metadata/oracle only.
All intermediate outputs downloaded for independent native GGML comparison.
"""
import argparse,ctypes as C,hashlib,json,math,os,random,struct,subprocess,time
from pathlib import Path
P=C.c_uint64;I=C.c_int;S=C.c_size_t;F=C.c_float;V=C.c_void_p
def sha(b):return hashlib.sha256(b).hexdigest()
def f32(x):return F(x).value
def bf(x):
    u=struct.unpack('<I',struct.pack('<f',x))[0]
    return struct.unpack('<f',struct.pack('<I',(u+0x7fff+((u>>16)&1))&0xffff0000))[0]
def valid(ids):return len(ids)==8 and len(set(ids))==8 and all(type(i) is int and 0<=i<8 for i in ids)
def check(rc,what):
    if rc:raise RuntimeError(f'{what}: {rc}')
def telemetry():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=pci.bus_id,name,utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'],text=True)
    a=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
    rows=[x.split(', ') for x in s.strip().splitlines() if 'Tesla K80' in x]
    if len(rows)!=2:raise RuntimeError('expected exactly two visible GK210 dies')
    if any(int(r[5])>=75 or int(r[2])>5 or int(r[3])>64 for r in rows):raise RuntimeError('contended or hot die')
    if any(line.strip() not in ('','[N/A], [N/A], [N/A]') for line in a.splitlines()):raise RuntimeError('active compute application')
    return rows
class Traits(C.Structure):
    _fields_=[('quant',V),('dot',V),('dot_type',I),('nrows',C.c_int64)]
QT=C.CFUNCTYPE(None,C.POINTER(F),V,C.c_int64)
DT=C.CFUNCTYPE(None,I,C.POINTER(F),S,V,S,V,S,I)
class Oracle:
    def __init__(self,dll):
        self.keep=os.add_dll_directory(str(dll.parent))
        if sha(dll.read_bytes())!='b6c67f534a2e711d07a99e528ddb634821eb6e85bec6de9db9a07c283dcdcf58':raise RuntimeError('retained CPU binary hash mismatch')
        self.lib=C.CDLL(str(dll));self.lib.ggml_cpu_init()
        self.lib.ggml_get_type_traits_cpu.argtypes=[I];self.lib.ggml_get_type_traits_cpu.restype=C.POINTER(Traits)
        self.t={i:self.lib.ggml_get_type_traits_cpu(i).contents for i in (8,14,15)}
        assert self.t[14].dot_type==15 and self.t[8].dot_type==8
        self.exp=C.CDLL('ucrtbase.dll').expf;self.exp.argtypes=[F];self.exp.restype=F
    def quant(self,typ,x,nb):
        src=(F*len(x))(*x);dst=C.create_string_buffer(nb)
        QT(self.t[typ].quant)(src,dst,len(x));return dst.raw
    def project(self,typ,bank,ids,x,rows,w,wr,xr):
        assert valid(ids) and len(bank)==8*rows*wr and len(x) in (xr,8*xr)
        wb=C.create_string_buffer(bank);xb=C.create_string_buffer(x);fn=DT(self.t[typ].dot)
        out=[]
        for slot,expert in enumerate(ids):
            xp=C.addressof(xb)+(slot if len(x)>xr else 0)*xr
            for row in range(rows):
                y=F();fn(w,C.byref(y),0,C.addressof(wb)+(expert*rows+row)*wr,0,xp,0,1);out.append(y.value)
        return out
    def act(self,g,u,crop):
        r=[]
        for a,b in zip(g,u):
            if crop:a,b=bf(a),bf(b)
            r.append(bf(f32(f32(a/f32(1+self.exp(-a)))*b)))
        return r
    def join(self,d,w,crop):
        z=[]
        for i in range(2048):
            v=0.
            for e in range(8):
                d0=bf(d[e*2048+i]) if crop else d[e*2048+i]
                a=bf(f32(d0*w[e]));v=bf(f32(v+a)) if e else a
            z.append(v)
        return z
def bank(typ,rows,seed):
    rng=random.Random(seed);blocks=8 if typ==14 else 16
    templates=[]
    for j in range(257):
        b=bytearray()
        for k in range(blocks):
            if typ==14:
                b+=rng.randbytes(192)+bytes((rng.randrange(-16,17)&255) for _ in range(16))+struct.pack('<e',2**-14)
            else:b+=struct.pack('<e',2**-12)+rng.randbytes(32)
        templates.append(bytes(b))
    return b''.join(templates[(i*31+(i//rows)*13)%257] for i in range(8*rows))
def compared(got,ref,crop=False):
    assert len(got)==len(ref);bad=0;bd=0;mx=0.
    for a,b in zip(got,ref):
        if not math.isfinite(a) or not math.isfinite(b):bad+=1;continue
        e=abs(a-b);mx=max(mx,e);bad+=int(e>1e-3+1e-4*abs(b));bd+=int(crop and bf(a)!=bf(b))
    return dict(elements=len(got),mismatch=bad,crop_diff=bd,max_abs=mx)
def cpu(oracle,banks,ids,x,w,crop):
    t=time.perf_counter()
    g=oracle.project(14,banks[0],ids,x,512,2048,1680,2336);u=oracle.project(14,banks[1],ids,x,512,2048,1680,2336)
    a=oracle.act(g,u,crop)
    q=b''.join(oracle.quant(8,a[i*512:(i+1)*512],544) for i in range(8))
    down=oracle.project(8,banks[2],ids,q,2048,512,544,544)
    return (g,u,a,q,down,oracle.join(down,w,crop)),(time.perf_counter()-t)*1000
def physical(args,oracle,banks,fixtures):
    before=telemetry();D=C.WinDLL('nvcuda.dll');check(D.cuInit(0),'init');n=I();check(D.cuDeviceGetCount(C.byref(n)),'count');selected=None
    for i in range(n.value):
        dev=I();check(D.cuDeviceGet(C.byref(dev),i),'device');maj=I();minor=I();bus=C.create_string_buffer(32);name=C.create_string_buffer(128)
        check(D.cuDeviceComputeCapability(C.byref(maj),C.byref(minor),dev),'cap');check(D.cuDeviceGetPCIBusId(bus,32,dev),'pci');check(D.cuDeviceGetName(name,128,dev),'name')
        if (maj.value,minor.value)==(3,7) and bus.value.lower()==b'0000:0b:00.0' and b'K80' in name.value:selected=dev
    if selected is None:raise RuntimeError('exact single 0B GK210 unavailable')
    ctx=V();mod=V();check(D.cuCtxCreate_v2(C.byref(ctx),0,selected),'context')
    allocations=[];results=[]
    def reserve(n):
        p=P();check(D.cuMemAlloc_v2(C.byref(p),S(n)),'reserve');allocations.append(p);return p
    def put(p,b,offset=0):
        buf=C.create_string_buffer(b,len(b));check(D.cuMemcpyHtoD_v2(P(p.value+offset),buf,S(len(b))),'upload')
    def pull(p,n):
        b=C.create_string_buffer(n);check(D.cuMemcpyDtoH_v2(b,p,S(n)),'download');return b.raw
    def floats(p,n):return list(struct.unpack('<'+str(n)+'f',pull(p,n*4)))
    def launch(name,gx,gy,shared,*a):
        f=V();check(D.cuModuleGetFunction(C.byref(f),mod,name.encode()),name)
        v=(V*len(a))(*(C.cast(C.byref(x),V) for x in a));check(D.cuLaunchKernel(f,gx,gy,1,128,1,1,shared,None,v,None),name)
    try:
        check(D.cuModuleLoad(C.byref(mod),str(args.cubin.resolve()).encode()),'module')
        dw=[reserve(len(b)) for b in banks];snap=[bytes(b) for b in banks]
        for p,b in zip(dw,banks):put(p,b)
        dx=reserve(2368);dg=reserve(16384);du=reserve(16384);da=reserve(16384);dq=reserve(4384);dd=reserve(65536);dr=reserve(8192);rw=reserve(32)
        # All current selected bytes remain compared before every launch, including
        # transition after controlled fixture mutation. No pointer-based cache.
        for label,ids,x,w,crop,mutate in fixtures:
            assert valid(ids) and len(x)==2336 and len(w)==8 and all(math.isfinite(v) for v in w)
            if mutate:
                j=ids[3]*860160+13;b=bytearray(banks[0]);b[j]^=1;banks[0]=bytes(b)
            ref,cpu_ms=cpu(oracle,banks,ids,x,w,crop)
            validate_start=time.perf_counter();uploads=0;scanned=0
            for k,one in enumerate((860160,860160,1114112)):
                for expert in ids:
                    a=expert*one;b=a+one;scanned+=one
                    if banks[k][a:b]!=snap[k][a:b]:
                        put(dw[k],banks[k][a:b],a);tmp=bytearray(snap[k]);tmp[a:b]=banks[k][a:b];snap[k]=bytes(tmp);uploads+=one
            custody_ms=(time.perf_counter()-validate_start)*1000
            t=time.perf_counter();put(dx,x+struct.pack('<8i',*ids));put(rw,struct.pack('<8f',*w))
            launch('q6q8_pair_resident',128,8,2336,dw[0],dw[1],dx,dg,du,I(8))
            launch('swiglu_pack_resident',32,1,0,dg,du,dx,dq,da,I(crop))
            launch('q8q8_group4_warp4',512,8,608,dw[2],dq,dd,I(16),I(2048))
            launch('weighted_join_resident',16,1,0,dd,rw,dr,I(crop))
            check(D.cuCtxSynchronize(),'sync');compute_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter()
            got=(floats(dg,4096),floats(du,4096),floats(da,4096),pull(dq,4384),floats(dd,16384),floats(dr,2048))
            download_ms=(time.perf_counter()-t)*1000
            report=dict(label=label,crop_inputs_and_down=crop,cpu_oracle_ms=cpu_ms,custody_ms=custody_ms,device_pipeline_ms=compute_ms,oracle_download_ms=download_ms,scanned_bytes=scanned,selected_weight_upload_bytes=uploads,activation_and_router_h2d=2400,all_oracle_d2h=127264,compact_output_only_bytes=8192,gate=compared(got[0],ref[0],crop),up=compared(got[1],ref[1],crop),activation=compared(got[2],ref[2],True),packed_differences=sum(x!=y for x,y in zip(got[3],ref[3]+struct.pack('<8i',*ids))),down=compared(got[4],ref[4],crop),weighted=compared(got[5],ref[5],True))
            report['accepted']=not report['packed_differences'] and all(not report[k]['mismatch'] and not report[k]['crop_diff'] for k in ('gate','up','activation','down','weighted'))
            results.append(report);print(json.dumps(report),flush=True)
            # Emit each actual observation before postflight so a failed guard
            # cannot erase evidence or silently certify the process.
            args.receipt.with_suffix(".partial.json").write_text(json.dumps({"preflight":before,"results":results,"complete":False},indent=2))
        # Deliberately corrupt a synthetic activation scale (not model bytes).
        # The kernels must expose nonfinite values all the way to the join.
        badx=struct.pack("<I",0x7fc00000)+x[4:]
        put(dx,badx+struct.pack("<8i",*ids))
        launch("q6q8_pair_resident",128,8,2336,dw[0],dw[1],dx,dg,du,I(8))
        launch("swiglu_pack_resident",32,1,0,dg,du,dx,dq,da,I(1))
        launch("q8q8_group4_warp4",512,8,608,dw[2],dq,dd,I(16),I(2048))
        launch("weighted_join_resident",16,1,0,dd,rw,dr,I(1))
        check(D.cuCtxSynchronize(),"negative sync")
        negative=dict(gate_nan=sum(math.isnan(v) for v in floats(dg,4096)),up_nan=sum(math.isnan(v) for v in floats(du,4096)),weighted_nan=sum(math.isnan(v) for v in floats(dr,2048)))
        assert negative==dict(gate_nan=4096,up_nan=4096,weighted_nan=2048)
    finally:
        for p in reversed(allocations):check(D.cuMemFree_v2(p),'free')
        check(D.cuCtxDestroy_v2(ctx),'destroy')
    # NVIDIA utilization is a sampled trailing window; after destroying only
    # our context, allow one fixed second for that old sample to settle.
    time.sleep(1.2)
    return dict(preflight=before,postflight=telemetry(),initial_upload_bytes=sum(map(len,banks)),results=results,nonfinite_negative=negative)
def admitted(receipt):
    # A successful exit is only a synthetic experiment receipt. It never
    # enables the real GGML path; all exact checks are mandatory.
    r=receipt.get("results",[])
    return len(r)==3 and [x.get("selected_weight_upload_bytes") for x in r]==[0,860160,0] and all(
        x.get("scanned_bytes")==22675456 and x.get("accepted") is True and x.get("packed_differences")==0 and
        all(x[k]["elements"]==n and not x[k]["mismatch"] and not x[k]["crop_diff"] for k,n in
            (("gate",4096),("up",4096),("activation",4096),("down",16384),("weighted",2048))) for x in r
    ) and receipt.get("nonfinite_negative")==dict(gate_nan=4096,up_nan=4096,weighted_nan=2048)
def main():
    p=argparse.ArgumentParser();p.add_argument('--dll',type=Path,required=True);p.add_argument('--cubin',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--run-device',action='store_true');a=p.parse_args()
    oracle=Oracle(a.dll);banks=[bank(14,512,31),bank(14,512,73),bank(8,2048,97)]
    rng=random.Random(61);x=oracle.quant(15,[rng.uniform(-.8,.8) for _ in range(2048)],2336);w=[f32(v/36) for v in (1,2,3,4,5,6,7,8)]
    ids=[7,2,4,0,6,1,3,5];assert not valid([0]*8) and not valid([0,1,2,3,4,5,6,8])
    fixtures=[('bf16/initial-resident',ids,x,w,1,False),('bf16/warm-mutated',list(reversed(ids)),x,w,1,True),('f32-dot/bf16-activation',ids,x,w,0,False)]
    receipt=dict(scope='synthetic exact-width 8 resident slots, not real Qwen graph or prompt',cpu_dll_sha256=sha(a.dll.read_bytes()),banks_bytes=list(map(len,banks)),cpu_default=True,invalid_ids_refused=True)
    if a.run_device:
        if not a.cubin or sha(a.cubin.read_bytes())!='d663d5cfc3ea8cbb27c9422ed1ff28f5f622bd802851ec2eca68fac25fedb3cf':raise RuntimeError('exact compiled cubin required')
        receipt.update(physical(a,oracle,banks,fixtures));receipt['cubin_sha256']=sha(a.cubin.read_bytes())
    else:
        r,ms=cpu(oracle,banks,ids,x,w,1);receipt['cpu_oracle_only']=dict(milliseconds=ms,outputs=[len(x) for x in r])
    a.receipt.write_text(json.dumps(receipt,indent=2));print('RECEIPT',a.receipt,flush=True)
    if a.run_device and not admitted(receipt):raise SystemExit(2)
if __name__=='__main__':main()
