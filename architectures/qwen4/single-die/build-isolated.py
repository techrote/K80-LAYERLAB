from pathlib import Path
import json,shlex,subprocess,shutil,re,hashlib
r=Path(__file__).resolve().parent.parent
d=Path(__file__).resolve().parent
b=r/'build-k80-llama'
old=r/'run-persistent-1413'
entry=next(x for x in json.loads((b/'compile_commands.json').read_text()) if x['file'].replace('\\','/').endswith('/ggml-cpu.c'))
cmd=[x.strip('"') for x in shlex.split(entry['command'],posix=False)]
assert cmd[-2]=='-c'
cmd[-1]=str(d/'ggml-cpu.c')
for i,x in enumerate(cmd):
 if x.startswith('/Fo'):cmd[i]='/Fo'+str(d/'ggml-cpu.c.obj')
 if x.startswith('/Fd'):cmd[i]='/Fd'+str(d/'candidate-compile.pdb')
subprocess.run(cmd,cwd=b,check=True)
line=next(x for x in (b/'build.ninja').read_text().splitlines() if x.startswith('build bin\\ggml-cpu.dll:'))
objects=line.split(': CXX_MODULE_LIBRARY_LINKER__ggml-cpu_Release ')[1].split(' | ')[0].split()
assert len(objects)==17
objects=[str(d/'ggml-cpu.c.obj') if x.endswith('\\ggml-cpu.c.obj') else str(b/x) for x in objects]
assert all(Path(x).exists() for x in objects)
link=str(Path(cmd[0]).with_name('link.exe'))
subprocess.run([link,'/nologo',*objects,'/out:'+str(d/'ggml-cpu.dll'),'/implib:'+str(d/'ggml-cpu.lib'),'/pdb:'+str(d/'ggml-cpu.pdb'),'/dll','/version:1.4','/machine:x64','/INCREMENTAL:NO',str(b/'ggml/src/ggml-base.lib'),*'kernel32.lib user32.lib gdi32.lib winspool.lib shell32.lib ole32.lib oleaut32.lib uuid.lib comdlg32.lib advapi32.lib'.split()],check=True,cwd=d)
for p in old.iterdir():
 if p.suffix.lower() in ('.exe','.dll') and p.name not in ('ggml-cpu.dll','fixture.exe','graph-fixture.exe'):
  shutil.copy2(p,d/p.name)
subprocess.run([cmd[0],'/nologo','/O2','/DGGML_SHARED','/DGGML_BACKEND_SHARED','/I'+str(r/'ggml/include'),str(d/'qkv-graph-fixture.c'),'/Fe:'+str(d/'qkv-graph-fixture.exe'),'/link',str(d/'ggml-cpu.lib'),str(b/'ggml/src/ggml-base.lib')],cwd=d,check=True)
print('candidate DLL+graph fixture built')
