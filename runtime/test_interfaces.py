import copy
import unittest
import placement
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'compatibility'))
from build import native_functions


def fixture(count=2):
    devices=[{'id':str(i),'board_id':str(i//2),'ordinal':i,'compute_capability':'3.7','memory_total_bytes':120,'memory_free_bytes':100,'ecc':'unknown','link_ids':[]} for i in range(count)]
    top={'schema_version':1,'topology_id':'synthetic','scope':'synthetic','devices':devices,'links':[],'peer_access':[],'host':{'memory_total_bytes':120,'memory_available_bytes':100}}
    plan={'schema_version':1,'topology_id':'synthetic','scope':'synthetic','plan_id':'p','runtime_id':None,'model':{'id':'fixture','revision':None,'shard_sha256':[],'decoder_layers':2*count},'admission':'FIT_ESTIMATE','cache_dtype':'f16','context_tokens':512,'mode':'resident_layers','devices':[{'id':str(i),'budget_bytes':100,'layers':[{'start':2*i,'end':2*i+2}],'memory':{k:99 if k=='weights_bytes' else 0 for k in placement.MEMORY_KEYS}} for i in range(count)],'host':{'budget_bytes':100,'layers':[],'tensors':[],'workspace_bytes':0,'reserve_bytes':0,'other_bytes':0}}
    return top,plan


class Interfaces(unittest.TestCase):
    def setUp(self): self.top,self.plan=fixture()
    def test_order(self):
        self.plan['devices'].reverse(); r=placement.propose(self.top,self.plan); self.assertEqual(r['ordered_aliases'],['0','1']); self.assertEqual(r['status'],'BLOCKED'); self.assertEqual(r['decoder_assignment_modelled'],['0','0','1','1']); self.assertEqual(r['output_assignment_modelled'],'1'); self.assertIn('2,3',r['argv_candidate']); self.assertEqual(r['argv_candidate'][1],'5')
    def test_one_to_six(self):
        for count in range(1,7):
            with self.subTest(count=count):
                top,plan=fixture(count); r=placement.propose(top,plan); self.assertEqual(r['decoder_assignment_modelled'],[str(i) for i in range(count) for _ in range(2)]); self.assertEqual(r['argv_candidate'][1],str(2*count+1)); self.assertEqual(r['output_assignment_modelled'],str(count-1))
    def test_cpu_prefix(self):
        self.plan['mode']='mixed_cpu_gpu'; self.plan['host']['layers']=[{'start':0,'end':1}]; self.plan['devices'][0]['layers'][0]['start']=1; r=placement.propose(self.top,self.plan); self.assertEqual(r['decoder_assignment_modelled'],['host','0','1','1']); self.assertEqual(r['argv_candidate'][1],'4')
    def test_cpu_only(self):
        self.plan['mode']='cpu_only'; self.plan['host']['layers']=[{'start':0,'end':4}]; self.plan['devices']=[]; r=placement.propose(self.top,self.plan); self.assertEqual(r['decoder_assignment_modelled'],['host']*4); self.assertEqual(r['output_assignment_modelled'],'host'); self.assertEqual(r['argv_candidate'][1],'0')
    def test_overlap(self):
        self.plan['devices'][1]['layers'][0]['start']=1
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
    def test_capacity(self):
        self.plan['devices'][1]['memory']['weights_bytes']=101
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
    def test_unknown_budget(self):
        self.top['devices'][0]['memory_free_bytes']=None
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
    def test_missing_component(self):
        del self.plan['devices'][0]['memory']['reserve_bytes']
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
    def test_observed_identity(self):
        self.top['scope']=self.plan['scope']='observed'
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
    def test_mode_conflict(self):
        self.plan['mode']='cpu_only'
        with self.assertRaises(ValueError): placement.propose(self.top,self.plan)
    def test_digest(self):
        a=placement.propose(self.top,self.plan); b=placement.propose(self.top,copy.deepcopy(self.plan)); self.assertEqual(a['plan_canonical_sha256'],b['plan_canonical_sha256']); self.plan['context_tokens']=1024; self.assertNotEqual(a['plan_canonical_sha256'],placement.propose(self.top,self.plan)['plan_canonical_sha256'])
    def test_copy(self):
        x=bytes(range(101)); y=bytearray(101); r=placement.staged_copy(x,y,16); self.assertEqual(x,y); self.assertEqual(r['modelled_copy_count'],14); self.assertEqual(r['modelled_leg_bytes'],[101,101]); self.assertIsNone(r['observed_wire_bytes'])
    def test_copy_negative(self):
        with self.assertRaises(ValueError): placement.staged_copy(b'a',bytearray(1),0)
    def test_sass(self):
        self.assertEqual(native_functions('ELF file 1: a.sm_37.cubin','arch = sm_37\nFunction : test\n/*0000*/ MOV R1, R2; /* 0x00 */'),['test'])
    def test_ptx(self):
        with self.assertRaises(ValueError): native_functions('PTX file 1: a.sm_37.ptx','arch = sm_37\nFunction : test\n/*0000*/ MOV R1, R2; /* 0x00 */')
    def test_other_sass(self):
        with self.assertRaises(ValueError): native_functions('ELF file 1: a.sm_37.cubin','arch = sm_75\nFunction : test\n/*0000*/ MOV R1, R2; /* 0x00 */')
if __name__=='__main__': unittest.main()
