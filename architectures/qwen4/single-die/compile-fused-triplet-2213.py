"""Compile-only CUDA 11.4 NVRTC->PTX->ptxas->SM37 SASS; no driver/GPU use."""
import argparse, ctypes as C, hashlib, json, os, re, subprocess
from pathlib import Path
P=argparse.ArgumentParser()
P.add_argument("--toolkit",required=True,type=Path)
P.add_argument("--source",required=True,type=Path)
P.add_argument("--out",required=True,type=Path)
a=P.parse_args()
a.toolkit=a.toolkit.resolve();a.source=a.source.resolve();a.out=a.out.resolve()
if a.out.exists():P.error("--out must be a new directory")
a.out.mkdir(parents=True)
def one(pattern):
    files=list(a.toolkit.glob(pattern))
    if len(files)!=1:raise RuntimeError(f"expected one {pattern}")
    return files[0]
def check(rc,what):
    if rc:raise RuntimeError(f"{what}: {rc}")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lib=one("cuda_nvrtc/*/lib/nvrtc64_112_0.dll")
builtins=one("cuda_nvrtc/*/lib/nvrtc-builtins64_114.dll")
ptxas=one("cuda_nvcc/*/bin/ptxas.exe")
dis=one("cuda_nvdisasm/*/bin/nvdisasm.exe")
EXPECTED={
    "nvrtc64_112_0.dll":"43c323524fec22f4a41135fc85699152edc31d9725ea0b444821acdf5c496631",
    "nvrtc-builtins64_114.dll":"b6f328deb83e29a1094d50bbdfb570432addacf1c9f2a3828b6dfb1a2bca70f6",
    "ptxas.exe":"5642c3fa4cd655deb27288c9ce416fdfd8aff894f6e45073762e1ac124ca7b9f",
    "nvdisasm.exe":"22424c29c14080a9a19977714e38bbffbc2aad953bcc367e929d6e7a7c59a3e2",
}
for it in (lib,builtins,ptxas,dis):
    if sha(it)!=EXPECTED[it.name]:raise RuntimeError("compiler component hash mismatch: "+it.name)
src=a.source.read_bytes()
oldpath=os.environ["PATH"];oldcwd=os.getcwd()
with os.add_dll_directory(str(lib.parent)):
    try:
        os.environ["PATH"]=str(lib.parent)+os.pathsep+oldpath
        os.chdir(lib.parent)
        C.CDLL(str(builtins));R=C.CDLL(str(lib))
        ma=C.c_int();mi=C.c_int()
        check(R.nvrtcVersion(C.byref(ma),C.byref(mi)),"version")
        def compile_for(arch):
            prog=C.c_void_p()
            check(R.nvrtcCreateProgram(C.byref(prog),src,a.source.name.encode(),0,None,None),"create")
            try:
                opts=(C.c_char_p*4)(f"--gpu-architecture={arch}".encode(),b"--fmad=false",b"--ftz=false",b"--std=c++11")
                rc=R.nvrtcCompileProgram(prog,len(opts),opts)
                n=C.c_size_t()
                check(R.nvrtcGetProgramLogSize(prog,C.byref(n)),"log size")
                log=C.create_string_buffer(max(1,n.value));check(R.nvrtcGetProgramLog(prog,log),"log")
                text=log.value.decode(errors="replace")
                if rc:return rc,text,None
                check(R.nvrtcGetPTXSize(prog,C.byref(n)),"ptx size")
                data=C.create_string_buffer(n.value);check(R.nvrtcGetPTX(prog,data),"ptx")
                return rc,text,data.raw
            finally:check(R.nvrtcDestroyProgram(C.byref(prog)),"destroy")
        rc,log,ptx=compile_for("compute_37")
        (a.out/"nvrtc-sm37.log").write_text(log)
        if rc or not ptx:raise RuntimeError(f"sm37 compile failed ({rc}): {log}")
        neg,neglog,negptx=compile_for("compute_50")
        (a.out/"nvrtc-sm50-refusal.log").write_text(neglog)
        if not neg or negptx is not None or "compute_37 candidate only" not in neglog:
            raise RuntimeError("wrong-target negative unexpectedly succeeded or failed ambiguously")
    finally:
        os.chdir(oldcwd);os.environ["PATH"]=oldpath
ptxpath=a.out/"fused-triplet-2213.ptx";ptxpath.write_bytes(ptx.rstrip(b"\0")+b"\n")
assert b".target sm_37" in ptx and b".entry q6q8_group4_warp4" in ptx and b".entry q8q8_group4_warp4" in ptx and all(b".entry "+k in ptx for k in [b"q6q8_pair_resident",b"swiglu_pack_resident",b"weighted_join_resident"])
cubin=a.out/"fused-triplet-2213.cubin"
p=subprocess.run([str(ptxas),"-arch=sm_37","-v",str(ptxpath),"-o",str(cubin)],capture_output=True,text=True,check=True)
ptxaslog=p.stdout+p.stderr;(a.out/"ptxas.log").write_text(ptxaslog)
s=subprocess.check_output([str(dis),str(cubin)],text=True);sass=a.out/"fused-triplet-2213.sass";sass.write_text(s)
if ".headerflags" not in s or "q6q8_group4_warp4" not in s or "q8q8_group4_warp4" not in s or not all(k in s for k in ["q6q8_pair_resident","swiglu_pack_resident","weighted_join_resident"]):raise RuntimeError("expected SASS metadata absent")
if re.search(r"\b(DP4A|HMMA|IMMA)\b",s):raise RuntimeError("unsupported instruction")
summary=dict(scope="offline NVRTC/PTX/ptxas/SASS compile only; no CUDA driver or GPU launch",nvrtc=f"{ma.value}.{mi.value}",tool_sha256={p.name:sha(p) for p in (lib,builtins,ptxas,dis)},source_sha256=sha(a.source),artifacts={p.name:sha(p) for p in (ptxpath,cubin,sass)},nvrtc_log=log,wrong_target_exit=neg,wrong_target_log=neglog,ptxas_log=ptxaslog,sass_counts={name:len(re.findall(r"\b"+name+r"\b",s)) for name in ["SHFL","BAR","LDG","LDS","STS","FFMA","DP4A"]},reserved_shared="static shared input reuse; not actual occupancy")
(a.out/"compile-receipt.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))


