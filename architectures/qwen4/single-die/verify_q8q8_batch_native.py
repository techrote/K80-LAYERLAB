"""Windows CUDA Driver API, bounded physical B2/B4 independent columns, synthetic evidence only."""
import argparse,ctypes as C,hashlib,json,math,pathlib,random,struct,subprocess,time
p=argparse.ArgumentParser()
p.add_argument("--cubin",required=True,type=pathlib.Path);p.add_argument("--oracle",required=True,type=pathlib.Path)
p.add_argument("--output",required=True,type=pathlib.Path);p.add_argument("--selected-pci",required=True);p.add_argument("--other-pci",required=True)
a=p.parse_args()
assert not a.output.exists()
a.output.mkdir()
def pci(v):
 d,b,f=v.upper().split(":");return d.zfill(8)+":"+b+":"+f
selected,other=pci(a.selected_pci),pci(a.other_pci);assert selected!=other
cubin=a.cubin.read_bytes();digest=hashlib.sha256(cubin).hexdigest();assert digest=="4a52777e727f171e8f4287ff31002fb77c9f404f35e3368e2f1fbce2e6d14496"
P=C.c_uint64;V=C.c_void_p;I=C.c_int;U=C.c_uint;S=C.c_size_t;F=C.c_float
def check(rc,label):
 if rc:raise RuntimeError(f"{label}: {rc}")
def tele():
 rows=[r.split(", ") for r in subprocess.check_output(["nvidia-smi","--query-gpu=pci.bus_id,name,temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).splitlines()]
 rows=[r for r in rows if pci(r[0]) in (selected,other)]
 if len(rows)!=2 or {pci(r[0]) for r in rows}!={selected,other} or any("K80" not in r[1] or int(r[2])>=80 for r in rows) or any(int(r[3])!=0 for r in rows if pci(r[0])==other):raise RuntimeError(f"thermal/device guard {rows}")
 return rows
samples=[tele()]
D=C.WinDLL("nvcuda.dll");check(D.cuInit(0),"init");dev=I();check(D.cuDeviceGetByPCIBusId(C.byref(dev),selected[-12:].encode()),"PCI")
ma=I();mi=I();check(D.cuDeviceComputeCapability(C.byref(ma),C.byref(mi),dev),"capability");assert (ma.value,mi.value)==(3,7)
ctx=V();mod=V();check(D.cuCtxCreate_v2(C.byref(ctx),0,dev),"context")
results=[]
try:
 check(D.cuModuleLoadData(C.byref(mod),C.create_string_buffer(cubin)),"module")
 rng=random.Random(417)
 def packed(n):
  scales=[0.,2**-24,-2**-8,2**-5,0.125,2**-9]
  return b"".join(struct.pack("<e",scales[i%len(scales)])+rng.randbytes(32) for i in range(n))
 for batch,nb,rows,kind in [(2,1,1,"exact"),(4,7,3,"exact"),(2,9,5,"random"),(4,9,5,"random"),(2,256,7,"random"),(4,256,7,"random"),(2,64,12288,"random"),(4,64,12288,"random"),(4,9,5,"bad_weight"),(4,9,5,"bad_column")]:
  samples.append(tele());stride=nb*34
  if kind=="exact":
   w=b"".join(struct.pack("<e32b",1.,*[i%8+1]*32) for i in range(nb*rows))
   x=b"".join(struct.pack("<e32b",1.,*[t+1]*32) for t in range(batch) for i in range(nb))
  else:w=packed(nb*rows);x=packed(nb*batch)
  if kind=="bad_weight":w=w[:stride]+struct.pack("<H",0x7c00)+w[stride+2:]
  if kind=="bad_column":x=x[:stride*2]+struct.pack("<H",0x7e00)+x[stride*2+2:]
  f=a.output/f"b{batch}-nb{nb}-r{rows}-{kind}";f.mkdir()
  wp=f/"weights.bin";xp=f/"activation.bin";op=f/"oracle.bin"
  wp.write_bytes(w);xp.write_bytes(x)
  t=time.perf_counter();subprocess.run([str(a.oracle.resolve()),str(nb),str(rows),str(batch),str(wp.resolve()),str(xp.resolve()),str(op.resolve())],check=True,timeout=45);oracle_ms=(time.perf_counter()-t)*1000
  raw=op.read_bytes();assert len(raw)==rows*batch*8
  expected=struct.unpack("<"+"d"*(rows*batch),raw)
  ptr=[]
  try:
   for buf in [w,x,bytes(rows*batch*4)]:
    v=P();check(D.cuMemAlloc_v2(C.byref(v),S(len(buf))),"alloc");ptr.append(v);check(D.cuMemcpyHtoD_v2(v,C.create_string_buffer(buf,len(buf)),S(len(buf))),"upload")
   fn=V();check(D.cuModuleGetFunction(C.byref(fn),mod,f"q8q8_batch{batch}_warp4".encode()),"function")
   params=[*ptr,U(nb),U(rows)];args=(V*5)(*[C.cast(C.byref(v),V) for v in params]);shared=batch*(((17*nb+1)&~1)*2+nb*4)
   t=time.perf_counter();check(D.cuLaunchKernel(fn,(rows+3)//4,1,1,128,1,1,shared,None,args,None),"launch");check(D.cuCtxSynchronize(),"sync");host_launch_sync_ms=(time.perf_counter()-t)*1000
   output=(F*(rows*batch))();check(D.cuMemcpyDtoH_v2(output,ptr[2],S(rows*batch*4)),"download")
   errs=[];bad_count=0
   for i,(got,exp) in enumerate(zip(output,expected)):
    if math.isnan(exp):assert math.isnan(got),(batch,nb,rows,kind,i,got,exp);bad_count+=1
    else:
     assert math.isfinite(got) and (got==exp if kind=="exact" else abs(got-exp)<=1e-3+1e-4*abs(exp)),(batch,nb,rows,kind,i,got,exp)
     errs.append(abs(got-exp))
   r=dict(batch=batch,nb=nb,rows=rows,kind=kind,values=len(output),max_abs=max(errs,default=0),nan_count=bad_count,host_launch_sync_ms=host_launch_sync_ms,independent_oracle_subprocess_ms=oracle_ms,weight_sha256=hashlib.sha256(w).hexdigest(),activation_sha256=hashlib.sha256(x).hexdigest())
   print(r,flush=True);results.append(r)
  finally:
   for v in ptr:check(D.cuMemFree_v2(v),"free")
finally:
 if mod.value:D.cuModuleUnload(mod)
 D.cuCtxDestroy_v2(ctx)
samples.append(tele())
(a.output/"receipt.json").write_text(json.dumps(dict(scope="physical selected GK210 synthetic independent packed columns; no model or direct CPU optimized comparison; host launch+sync elapsed not kernel-only, oracle subprocess includes I/O",pci=selected,other_pci=other,cubin_sha256=digest,oracle_sha256=hashlib.sha256(a.oracle.read_bytes()).hexdigest(),results=results,samples=samples),indent=2))

