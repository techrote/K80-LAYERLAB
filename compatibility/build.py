#!/usr/bin/env python3
"""Offline build and native inspection; never executes model or GPU operations."""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

PINS = {
    'qwen4': ('74e7f44650e264c311e777cd894e24f9847dc050', 'b9ab13d21d7a14929b0b7dd2ab6618f22b18ab72'),
    'older': ('56381e407c0ccfb3a6f71e668a27a901001d22ce', '24d31963e64a61fc390ecbdd12f7245a9feb73f9'),
}

def run(args, cwd=None):
    print('+', ' '.join(map(str, args)), flush=True)
    result = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True, timeout=600)
    print(result.stdout, end=''); print(result.stderr, end='', file=sys.stderr)
    print('exit:', result.returncode, flush=True)
    if result.returncode:
        raise RuntimeError('command failed; retain transcript')
    return result.stdout.strip()

def need(ok, message):
    if not ok:
        raise ValueError(message)

def tool(path):
    p = pathlib.Path(path)
    need(p.is_absolute() and p.is_file(), 'missing explicit tool: '+str(p))
    return p.resolve()

def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def build(a):
    root = pathlib.Path(a.source).resolve(); dest = pathlib.Path(a.build).resolve()
    cmake, ninja, cc, cxx = map(tool, (a.cmake,a.ninja,a.cc,a.cxx))
    flags = ['-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=ON','-DGGML_NATIVE=OFF',
             '-DGGML_CPU=ON','-DGGML_BACKEND_DL=OFF','-DLLAMA_USE_SYSTEM_GGML=OFF',
             '-DLLAMA_BUILD_COMMON=ON','-DLLAMA_BUILD_TOOLS=ON','-DLLAMA_BUILD_TESTS=ON',
             '-DLLAMA_BUILD_SERVER=OFF','-DLLAMA_BUILD_APP=OFF','-DLLAMA_BUILD_UI=OFF',
             '-DLLAMA_BUILD_EXAMPLES=OFF','-DLLAMA_BUILD_MTMD=OFF','-DLLAMA_OPENSSL=OFF',
             '-DLLAMA_LLGUIDANCE=OFF','-DGGML_CCACHE=OFF','-DGGML_OPENMP=OFF',
             '-DGGML_BLAS=OFF','-DGGML_CPU_ALL_VARIANTS=OFF','-DGGML_CPU_REPACK=OFF',
             '-DGGML_SSE42=OFF','-DGGML_AVX=OFF','-DGGML_AVX2=OFF','-DGGML_LLAMAFILE=OFF',
             '-DGGML_AVX512=OFF','-DGGML_FMA=OFF','-DGGML_F16C=OFF','-DGGML_BMI2=OFF',
             '-DFETCHCONTENT_FULLY_DISCONNECTED=ON','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
    if a.cuda:
        toolkit = pathlib.Path(a.cuda_root).resolve() if a.cuda_root else None
        need(toolkit is not None and toolkit.is_dir(), 'BLOCKED: explicit CUDA 11.8 toolkit root missing')
        nvcc, dump = tool(toolkit/'bin/nvcc'), tool(toolkit/'bin/cuobjdump')
        need('release 11.8,' in run([nvcc,'--version']), 'requires CUDA 11.8 nvcc')
        need('release 11.8,' in run([dump,'--version']), 'requires matching cuobjdump')
        gcc = run([cxx,'-dumpfullversion','-dumpversion'])
        need(re.fullmatch(r'11\.[0-9.]+',gcc) is not None and run([cc,'-dumpfullversion','-dumpversion'])==gcc, 'candidate host profile requires matched GCC/G++ 11.x')
        flags += ['-DGGML_CUDA=ON','-DCMAKE_CUDA_ARCHITECTURES=37-real','-DGGML_CUDA_NO_VMM=ON',
                  '-DGGML_CUDA_GRAPHS=OFF','-DGGML_CUDA_FA=OFF','-DGGML_CUDA_NCCL=OFF',
                  '-DGGML_CUDA_NO_PEER_COPY=ON','-DGGML_CUDA_FORCE_MMQ=OFF','-DGGML_CUDA_FORCE_CUBLAS=OFF',
                  ('-DGGML_CUDA_CCCL_VERSION=' if a.pin=='qwen4' else '-DGGML_CUDA_CUB_3DOT2=OFF'),
                  '-DCUDAToolkit_ROOT='+str(toolkit),'-DCMAKE_CUDA_COMPILER='+str(nvcc),'-DCMAKE_CUDA_HOST_COMPILER='+str(cxx)]
    else:
        flags += ['-DGGML_CUDA=OFF']
    need(root.is_dir() and (root/'.git').exists(), 'BLOCKED: pinned upstream checkout missing')
    need(not dest.exists() and root not in dest.parents and dest!=root, 'fresh external build required')
    commit, tree = PINS[a.pin]
    need(run(['git','rev-parse','HEAD'],root)==commit,'wrong upstream commit')
    need(run(['git','rev-parse','HEAD^{tree}'],root)==tree,'wrong upstream tree')
    need(not run(['git','status','--porcelain','--untracked-files=all','--ignored'],root),'dirty or extra upstream content')
    for t in (cmake,ninja,cc,cxx): run([t,'--version'])
    flags += ['-DCMAKE_MAKE_PROGRAM='+str(ninja),'-DCMAKE_C_COMPILER='+str(cc),'-DCMAKE_CXX_COMPILER='+str(cxx)]
    run([cmake,'-S',root,'-B',dest,'-G','Ninja',*flags])
    targets=['llama-completion','test-backend-ops']+(['ggml-cuda'] if a.cuda else [])
    run([cmake,'--build',dest,'--parallel','2','--verbose','--target',*targets])
    files = [p for p in (dest/'bin').glob('*') if p.is_file() and not p.is_symlink()]
    manifest={'source_commit':commit,'source_tree':tree,'patches':[], 'flags':flags,'tool_sha256':{t.name:sha(t) for t in (cmake,ninja,cc,cxx)},'artifacts':{p.name:sha(p) for p in files},'scope':'build_only','driver_compatibility':'UNVERIFIED','model_execution':'NOT RUN'}
    if a.cuda:
        manifest['tool_sha256'].update({nvcc.name:sha(nvcc),dump.name:sha(dump)})
        manifest['toolkit_library_hashes']={p.name:sha(p) for p in (toolkit/'lib64').glob('libcu*.so*') if p.is_file() and not p.is_symlink()}
    (dest/'layerlab-build.json').write_text(json.dumps(manifest,indent=2)+'\n')

def native_functions(elf,sass):
    need(re.search(r'(?m)^\s*ELF file\s+\d+:.*\.sm_37\.cubin\s*$',elf),'no native sm_37 ELF')
    arch=fn=None; found=set()
    for line in sass.splitlines():
        m=re.match(r'\s*(?:arch\s*=|code for)\s+(sm_\w+)\s*$',line)
        if m: arch,fn=m[1],None
        m=re.match(r'\s*Function\s*:\s*(\S+)',line)
        if m: fn=m[1]
        if arch=='sm_37' and fn and re.search(r'/\*[0-9a-fA-F]+\*/\s+[^/]*;\s*/\*\s*0x[0-9a-fA-F]+\s*\*/',line): found.add(fn)
    need(found,'no native sm_37 SASS instructions')
    return sorted(found)

def inspect(a):
    p=pathlib.Path(a.artifact).resolve(); dump=tool(a.cuobjdump)
    need(p.is_file() and re.fullmatch(r'libggml-cuda\.so(?:\.[0-9]+)*',p.name),'requires actual backend shared object')
    before=sha(p); need('release 11.8,' in run([dump,'--version']),'requires matching CUDA 11.8 tool')
    elf=run([dump,'--list-elf',p]); sass=run([dump,'--gpu-architecture','sm_37','--dump-sass',p]); run([dump,'--list-ptx',p])
    functions=native_functions(elf,sass); need(sha(p)==before,'artifact changed'); print(json.dumps({'backend_sha256':before,'functions':functions,'scope':'native_binary_inspection'}))

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build'); b.add_argument('--pin',choices=PINS,required=True); b.add_argument('--source',required=True); b.add_argument('--build',required=True)
    for name in ('cmake','ninja','cc','cxx'): b.add_argument('--'+name,required=True)
    b.add_argument('--cuda',action='store_true'); b.add_argument('--cuda-root')
    i=sub.add_parser('inspect'); i.add_argument('--artifact',required=True); i.add_argument('--cuobjdump',required=True)
    a=p.parse_args()
    try: (build if a.cmd=='build' else inspect)(a)
    except (ValueError,RuntimeError,OSError,subprocess.TimeoutExpired) as e: print(str(e),file=sys.stderr); return 1
    return 0
if __name__=='__main__': sys.exit(main())
