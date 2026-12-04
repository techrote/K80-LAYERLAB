import copy
import json
import os
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from layerlab import ROOT, read_json, validate_plan, GIB
from pointer_plan import plan_pointer
from replay import fixtures
from report import report

SCHEMAS=Path(os.environ.get('K80_CONTRACTS_DIR',str(ROOT/'contracts')))
try:
    import jsonschema
except ImportError:
    jsonschema=None

class ReplayTests(unittest.TestCase):
    def test_pointer(self):
        p=read_json(ROOT/'models'/'control-pointer.json'); self.assertEqual(plan_pointer(p,4*GIB)['required_bytes'],3264804384)
        self.assertEqual(plan_pointer(p,0)['status'],'NO_FIT'); p['revision']='main'; self.assertRaises(ValueError,plan_pointer,p,4*GIB)
    def test_sweep(self):
        for n,w,shared in ((1,16,False),(2,16,False),(1,1,False),(2,1,False),(4,1,True),(6,1,True)):
            with self.subTest(n=n,w=w,shared=shared):
                t,p,b=fixtures(n,w,shared); self.assertEqual(validate_plan(t,p,p['model'],None,512,'f16')['status'],'FIT_ESTIMATE'); self.assertEqual(b['status'],'NOT RUN')
    @unittest.skipUnless(jsonschema is not None and (SCHEMAS/'benchmark.schema.json').is_file(),'optional baseline schema and jsonschema required')
    def test_report(self):
        _,_,b=fixtures(2,1,False); b.update(source_commit='a'*40,build_id='fictional-build',status='PASS',reason='Synthetic report arithmetic fixture')
        b['metrics']=[{'name':'fixture_value','unit':'arbitrary','value':5,'kind':'observed','sample_count':1}]
        a={'match_id':'c'*64,'receipt':b}; c=copy.deepcopy(a); c['receipt']['run_id']='second'; c['receipt']['metrics'][0]['value']=9
        d=copy.deepcopy(a); d['receipt']['run_id']='failed'; d['receipt']['status']='FAIL'; d['receipt']['metrics'][0].update(value=None,kind='unavailable',sample_count=0)
        schema=read_json(SCHEMAS/'benchmark.schema.json'); r=report([a,c,d],schema)
        self.assertEqual(len(r['runs']),3); self.assertEqual(r['aggregates'][0]['run_samples'],2); self.assertEqual(r['aggregates'][0]['p95_of_run_values'],9)
        self.assertRaises(ValueError,report,[a,a],schema)
        c['match_id']='d'*64; self.assertRaises(ValueError,report,[a,c],schema)
        d['receipt']['metrics'][0]['value']=0; self.assertRaises(ValueError,report,[a,d],schema)
    @unittest.skipUnless(jsonschema is not None and (SCHEMAS/'topology.schema.json').is_file(),'optional baseline schema and jsonschema required')
    def test_schemas(self):
        for n in (1,2,4,6):
            for name,value in zip(('topology','placement','benchmark'),fixtures(n,1,n>=4)):
                jsonschema.Draft202012Validator(read_json(SCHEMAS/(name+'.schema.json'))).validate(value)
        from test_layerlab import raw,SALT
        from layerlab import parse_inventory
        jsonschema.Draft202012Validator(read_json(SCHEMAS/'topology.schema.json')).validate(parse_inventory(raw(),SALT,'synthetic'))

if __name__=='__main__': unittest.main()
