import argparse
import json
from pathlib import Path
import tempfile
import unittest
from cpu_control import FLAGS, PINS, execute, prepare, sha


class CPUControl(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.build=self.root/'build'; (self.build/'bin').mkdir(parents=True)
        self.binary=self.build/'bin'/'llama-completion'; self.model=self.root/'fixture.gguf'; self.model.write_bytes(b'GGUFsynthetic-not-a-model')
        # A fake command parser, not a runtime or model. Used only for wrapper controls.
        self.binary.write_text('#!/usr/bin/python3\nimport sys\nif "--help" in sys.argv: print('+repr(' '.join(['--model','--prompt',*FLAGS]))+')\nelse: print("synthetic wrapper witness")\n'); self.binary.chmod(0o700)
        c,t=PINS['qwen4']; self.data={'source_commit':c,'source_tree':t,'patches':[],'scope':'build_only','flags':['-DGGML_CUDA=OFF','-DGGML_BACKEND_DL=OFF','-DLLAMA_USE_SYSTEM_GGML=OFF'],'artifacts':{'llama-completion':sha(self.binary)}}; self.manifest=self.build/'layerlab-build.json'; self.save()
        self.args=argparse.Namespace(build=str(self.build),model=str(self.model),sha256=sha(self.model),model_id='synthetic',revision='fixture',output=str(self.root/'run'),owner_approved_local_cpu=True,max_seconds=5)
    def tearDown(self): self.tmp.cleanup()
    def save(self): self.manifest.write_text(json.dumps(self.data))
    def prepare(self): return prepare(self.args.build,self.args.model,self.args.sha256,self.args.model_id,self.args.revision)
    def test_identity(self): self.assertEqual(self.prepare()['binary_sha256'],sha(self.binary))
    def test_bad_model(self):
        self.args.sha256='0'*64
        with self.assertRaises(ValueError): self.prepare()
    def test_binary_mutation(self):
        self.binary.write_text('changed')
        with self.assertRaises(ValueError): self.prepare()
    def test_cuda_reject(self):
        self.data['flags'].append('-DGGML_CUDA=ON'); self.save()
        with self.assertRaises(ValueError): self.prepare()
    def test_no_approval(self):
        self.args.owner_approved_local_cpu=False
        with self.assertRaises(ValueError): execute(self.args)
    def test_synthetic_wrapper(self):
        self.assertEqual(execute(self.args),0); r=json.loads((Path(self.args.output)/'receipt.local.json').read_text()); self.assertEqual(r['status'],'INCONCLUSIVE'); self.assertEqual(r['completion_exit'],0); self.assertIn('stdout.txt',r['artifact_sha256'])
    def test_wrong_help(self):
        self.binary.write_text('#!/usr/bin/python3\nprint("not the expected flags")\n'); self.binary.chmod(0o700); self.data['artifacts']['llama-completion']=sha(self.binary); self.save()
        self.assertEqual(execute(self.args),1); r=json.loads((Path(self.args.output)/'receipt.local.json').read_text()); self.assertIsNone(r['completion_exit']); self.assertEqual(r['status'],'FAIL')
if __name__=='__main__': unittest.main()
