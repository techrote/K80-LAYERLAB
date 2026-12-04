import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import layerlab as L
import launch as A

SALT=b'fixture-key-only-not-a-secret-12345678'
UUID='GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'
UUID2='GPU-11111111-2222-3333-4444-555555555555'
def ok(s): return {'state':'ok','stdout':s}
def raw():
    r={'gpu_ids':ok(UUID+'\n'+UUID2+'\n'),'meminfo':ok('MemTotal: 131072 kB\nMemAvailable: 65536 kB\n'),
       'lscpu':ok('Flags: avx avx2 fma sse4_2\nNUMA node(s): 2\n')}
    for k,v in [('memory.total','128'),('memory.free','100'),('ecc.mode.current','Enabled'),('compute_cap','3.7'),('pcie.link.gen.current','2'),('pcie.link.width.current','1')]:
        r[k]=ok(UUID+', '+v+'\n'+UUID2+', '+v+'\n')
    r['pci.bus_id']=ok(UUID+', 0000:99:01.0\n')
    return r

def topology(n=2):
    t=L.parse_inventory(raw(),SALT,'synthetic'); t['devices']=t['devices'][:n]
    return t

def plan(t):
    m={'id':'fictional','revision':None,'shard_sha256':[],'decoder_layers':2}
    ds=[]
    for i,d in enumerate(t['devices']):
        mem=dict.fromkeys(L.MEMORY,0); mem['weights_bytes']=1024; mem['kv_bytes']=2048
        ds.append({'id':d['id'],'budget_bytes':10000,'layers':[{'start':i,'end':i+1}],'memory':mem})
    return {'schema_version':1,'plan_id':'fixture-plan','topology_id':t['topology_id'],'scope':'synthetic','model':m,'runtime_id':None,'context_tokens':512,'cache_dtype':'f16','mode':'resident_layers','admission':'FIT_ESTIMATE','devices':ds,'host':{'budget_bytes':10000,'layers':[],'tensors':[],'workspace_bytes':0,'reserve_bytes':1000,'other_bytes':0}}

def gguf(typ=0,dim=4,off=0,truncate=0,extra=False):
    q=lambda x:struct.pack('<Q',x); i=lambda x:struct.pack('<I',x)
    s=lambda x:q(len(x))+x.encode()
    entries=[('general.architecture',8,s('llama')),('llama.block_count',4,i(2)),('llama.embedding_length',4,i(4)),('llama.attention.head_count',4,i(2)),('llama.attention.head_count_kv',4,i(1))]
    body=b'GGUF'+i(3)+q(2 if extra else 1)+q(len(entries))+b''.join(s(k)+i(t)+v for k,t,v in entries)
    body+=s('blk.0.weight')+i(1)+q(dim)+i(typ)+q(off)
    if extra: body+=s('blk.1.weight')+i(1)+q(dim)+i(typ)+q(off)
    body+=b'\x00'*(-len(body)%32)+b'\x00'*16
    return body[:-truncate] if truncate else body

class Tests(unittest.TestCase):
    def test_inventory_alias_redacts(self):
        t=L.parse_inventory(raw(),SALT,'synthetic'); self.assertEqual(len(t['devices']),2)
        self.assertEqual(t['host']['numa_nodes'],2); self.assertEqual(t['host']['memory_available_bytes'],65536*1024)
        self.assertNotIn(UUID,json.dumps(t)); self.assertNotIn('0000:99:01.0',json.dumps(t)); self.assertTrue(all(d['ordinal'] is None for d in t['devices']))
        self.assertTrue(all(d['board_id'].startswith('unknown-board-') for d in t['devices']))
    def test_inventory_order_stable(self):
        r=raw(); t=L.parse_inventory(r,SALT); r['gpu_ids']=ok(UUID2+'\n'+UUID+'\n'); self.assertEqual(t,L.parse_inventory(r,SALT))
    def test_inventory_missing(self):
        t=L.parse_inventory({},SALT); self.assertEqual(t['devices'],[]); self.assertIsNone(t['host']['memory_total_bytes'])
    def test_inventory_duplicate(self):
        r=raw(); r['gpu_ids']=ok(UUID+'\n'+UUID+'\n'); self.assertRaises(ValueError,L.parse_inventory,r,SALT)
    def test_inventory_no_approval(self): self.assertRaises(ValueError,L.inventory,'unused',False)
    def test_inventory_memory_impossible(self):
        r=raw(); r['memory.free']=ok(UUID+', 9999\n'); t=L.parse_inventory(r,SALT); self.assertTrue(any(d['memory_free_bytes'] is None for d in t['devices']))
    def test_bounded_success(self):
        r=L.bounded([sys.executable,'-c','print("synthetic")'],2); self.assertEqual(r['state'],'ok'); self.assertEqual(r['stdout'],'synthetic\n')
    def test_bounded_failure(self): self.assertEqual(L.bounded([sys.executable,'-c','raise SystemExit(7)'],2)['exit'],7)
    def test_bounded_timeout(self): self.assertEqual(L.bounded([sys.executable,'-c','import time;time.sleep(5)'],1)['state'],'timeout')
    def test_bounded_cap(self): self.assertEqual(L.bounded([sys.executable,'-c','print("x"*10000)'],2,100)['state'],'output_limit')
    def test_bounded_missing(self): self.assertEqual(L.bounded(['/nonexistent-k80-lab-tool'],1)['state'],'unavailable')
    def test_plan(self):
        t=topology(); p=plan(t); r=L.validate_plan(t,p,p['model'],None,512,'f16'); self.assertEqual(r['status'],'FIT_ESTIMATE'); self.assertEqual(r['scope'],'synthetic')
    def test_plan_adversarial(self):
        for mutation in ('budget','overlap','gap','host','identity','context','scope','device','link','mode','bool','admission'):
            with self.subTest(mutation=mutation):
                t=topology(); p=plan(t); model=copy.deepcopy(p['model'])
                if mutation=='budget': p['devices'][0]['budget_bytes']=1
                if mutation=='overlap': p['devices'][1]['layers'][0]['start']=0
                if mutation=='gap': p['devices'].pop()
                if mutation=='host': p['host']['reserve_bytes']=10001
                if mutation=='identity': p['model']['id']='wrong'
                if mutation=='context': p['context_tokens']=1024
                if mutation=='scope': p['scope']='observed'
                if mutation=='device': p['devices'][1]['id']=p['devices'][0]['id']
                if mutation=='link': t['links'][0]['upstream_id']=t['links'][0]['id']
                if mutation=='mode': p['mode']='cpu_only'
                if mutation=='bool': p['devices'][0]['memory']['weights_bytes']=True
                if mutation=='admission': p['admission']='NO_FIT'
                self.assertRaises(ValueError,L.validate_plan,t,p,model,None,512,'f16')
    def test_gguf_good(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'tiny.gguf'; f.write_bytes(gguf()); r=L.inspect_gguf(f)
            self.assertEqual(r['tensor_bytes'],16); self.assertEqual(L.dense_kv_floor(r['metadata'],512,'f16'),4096)
    def test_gguf_bad(self):
        for data in (b'NOPE',gguf(truncate=1),gguf(off=1),gguf(extra=True),gguf(typ=2,dim=4)):
            with self.subTest(data=len(data)),tempfile.TemporaryDirectory() as d:
                f=Path(d)/'bad.gguf'; f.write_bytes(data); self.assertRaises(ValueError,L.inspect_gguf,f)
    def test_gguf_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'unknown.gguf'; f.write_bytes(gguf(typ=999)); self.assertEqual(L.inspect_gguf(f)['accounting'],'BLOCKED')
    def manifest(self,d):
        files=[('tiny.gguf','decoder',gguf()),('tokenizer.json','tokenizer',b'fictional tokenizer'),('template.txt','template',b'fictional template'),('LICENSE','license',b'fictional license')]
        m={'id':'fixture','status':'VERIFIED_ARTIFACTS','revision':'a'*40,'source':'fictional','license':'fixture only','quantization':'F32','architecture':'llama','graph_requirements':'fixture','decoder_layers':2,'artifacts':[]}
        for name,role,data in files:
            (Path(d)/name).write_bytes(data); h=hashlib.sha256(data).hexdigest(); m['artifacts'].append({'name':name,'role':role,'bytes':len(data),'sha256':h})
            if role!='decoder': m[role+'_sha256']=h
        return m
    def test_verify_and_acquire(self):
        with tempfile.TemporaryDirectory() as d:
            m=self.manifest(d); self.assertEqual(L.verify_artifacts(m,d)['verified'][0]['tensor_bytes'],16)
            self.assertEqual(L.acquisition(m,1)['status'],'NO_FIT'); self.assertEqual(L.acquisition(m,4*L.GIB)['status'],'FIT_ESTIMATE')
            (Path(d)/'tiny.gguf').write_bytes(b'changed'); self.assertRaises(ValueError,L.verify_artifacts,m,d)
    def test_manifest_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            m=self.manifest(d); m['artifacts'][0]['name']='../bad'; self.assertRaises(ValueError,L.manifest_check,m)
    def test_launch_synthetic_refused(self):
        with tempfile.TemporaryDirectory() as d:
            m=self.manifest(d); t=topology(); p=plan(t); self.assertRaises(ValueError,A.recipe,t,p,m,{}, {},d,sys.executable,'test',{})
    def test_launch_no_approval(self):
        with patch.object(A,'bounded') as mock:
            self.assertRaises(ValueError,A.run_one,{'argv':['fake']},{'recipe_sha256':'wrong','stage':'single-gpu','owner_approved':False},'unused'); mock.assert_not_called()
    def test_launch_recipe_bound(self):
        with tempfile.TemporaryDirectory() as d:
            m=self.manifest(d); t=topology(); t['scope']='observed'; p=plan(t); p['scope']='observed'; p['model']=L.manifest_check(m); p['runtime_id']='fixture-build'; p['mode']='cpu_only'; p['devices']=[]; p['host']['layers']=[{'start':0,'end':2}]; p['host']['tensors']=[{'name':'fixture','bytes':8208,'dtype':'mixed'}]
            rt={'local_only':True,'status':'PASS','source_commit':'b'*40,'binary_sha256':L.filehash(sys.executable),'build_id':'fixture-build','verified_roles':{k:v[0] for k,v in A.ROLES.items()},'verified_placement_flags':['-ngl']}
            f={'plan_sha256':L.digest(p),'topology_sha256':L.digest(t),'manifest_sha256':L.digest(m),'runtime_id':rt['build_id'],'runtime_receipt_sha256':L.digest(rt),'status':'PASS','graph_budget_reviewed':True,'placement_options':[{'flag':'-ngl','value':'0'}],'device_order':[]}
            limits={'context':512,'cache':'f16','tokens':16,'seconds':10,'seed':42}
            r=A.recipe(t,p,m,rt,f,d,sys.executable,'fixture',limits); self.assertEqual(r['status'],'HOLD'); self.assertEqual(r['max_tokens'],16)
            f['plan_sha256']='wrong'; self.assertRaises(ValueError,A.recipe,t,p,m,rt,f,d,sys.executable,'fixture',limits)
    def test_stage_device_count_refusal(self):
        r={'device_count':6,'mode':'resident_layers'}
        a={'recipe_sha256':L.digest(r),'stage':'single-gpu','owner_approved':True}
        with patch.object(A,'bounded') as mock:
            self.assertRaises(ValueError,A.run_one,r,a,'unused'); mock.assert_not_called()
    def test_matrix_finite(self):
        r=L.matrix(); self.assertEqual(len(r),36); self.assertTrue(all(x['status']=='NOT RUN' and x['max_generated_tokens']==32 for x in r))
    def test_unmatched_receipt(self):
        r={'source_commit':'x','build_id':'b','model_id':'m','match_id':'q','run_id':'1','status':'NOT RUN','metrics':[]}; s={**r,'match_id':'z'}; self.assertRaises(ValueError,L.compare_receipts,[r,s])
    def test_duplicate_json(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'dup.json'; f.write_text('{"a":1,"a":2}'); self.assertRaises(ValueError,L.read_json,f)

if __name__=='__main__': unittest.main(verbosity=2)
