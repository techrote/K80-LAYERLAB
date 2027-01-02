"""Host-only refusal regression; compile against abort-on-call shim, never CUDA."""
import json
import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    exe = pathlib.Path(tmp) / 'refusal-only'
    subprocess.run(['g++','-x','c++','-std=c++14','-Wall','-Wextra','-Werror','-pedantic','-pthread','-I',str(root/'tests'/'mock'),str(root/'copy.cu'),'-o',str(exe)],check=True,timeout=60)
    base=['--owner-approved','pinned-h2d','0','fixture-pci','gpu0','1024','1','1']
    mut=lambda i,v:base[:i]+[v]+base[i+1:]
    cases=[[],mut(0,'--wrong'),mut(1,'invalid'),mut(2,'-1'),mut(4,'bad alias'),mut(5,'0'),mut(5,'8388609'),mut(6,'129'),mut(7,'31'),
        ['--owner-approved','pinned-h2d','0','fixture-pci','gpu0','8388608','128','1'],
        ['--owner-approved','peer','0','fixture-pci','gpu0','1024','1','1','1','fixture-pci2','gpu1'],
        ['--owner-approved','peer','0','fixture-pci','gpu0','1024','1','1','1','fixture-pci2','gpu1','--wrong'],
        ['--owner-approved','staged','0','fixture-pci','gpu0','1024','1','1','0','fixture-pci2','gpu1']]
    for case in cases:
        r=subprocess.run([str(exe),*case],capture_output=True,text=True,timeout=3)
        assert r.returncode==1 and r.stderr.startswith('FAIL (no complete receipt)') and not r.stdout,(case,r.returncode,r.stdout,r.stderr)
    print(json.dumps({'scope':'host_refusal_only','status':'PASS','cases':len(cases),'cuda_calls':0}))
