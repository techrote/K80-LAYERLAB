import copy
import unittest
import placement
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'compatibility'))
from build import native_functions

class Interfaces(unittest.TestCase):
    def setUp(self):
        self.top={'schema_version':1,'topology_id':'synthetic','scope':'synthetic','devices':[{'id':'a','compute_capability':'3.7','memory_free_bytes':100},{'id':'b','compute_capability':'3.7','memory_free_bytes':100}],'host':{'memory_available_bytes':100}}
        self.plan={'schema_version':1,'topology_id':'synthetic','scope':'synthetic','plan_id':'p','runtime_id':None,'model':{'decoder_layers':4},'admission':'FIT_ESTIMATE','cache_dtype':'f16','context_tokens':512,'mode':'resident_layers','devices':[{'id':'a','budget_bytes':100,'layers':[{'start':0,'end':2}],'memory':{'weights_bytes':99}},{'id':'b','budget_bytes':100,'layers':[{'start':2,'end':4}],'memory':{'weights_bytes':99}}],'host':{'budget_bytes':100,'layers':[],'tensors':[],'workspace_bytes':0,'reserve_bytes':0,'other_bytes':0}}
    def test_order(self):
        self.plan['devices'].reverse(); r=placement.propose(self.top,self.plan); self.assertEqual(r['ordered_aliases'],['a','b']); self.assertEqual(r['status'],'BLOCKED')
    def test_overlap(self):
        self.plan['devices'][1]['layers'][0]['start']=1
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
    def test_capacity(self):
        self.plan['devices'][1]['memory']['weights_bytes']=101
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
    def test_unknown_budget(self):
        self.top['devices'][0]['memory_free_bytes']=None
        with self.assertRaises(ValueError): placement.validate(self.top,self.plan)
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
