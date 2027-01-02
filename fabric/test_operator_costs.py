import copy,json,unittest
from pathlib import Path
from operator_costs import analyze
F=json.loads((Path(__file__).parent/'fixtures'/'observed-operator-costs-20270101.json').read_text(encoding='utf-8-sig'))
class CostTest(unittest.TestCase):
 def test_observed_hc(self):
  r=analyze(F);h=r['hc']
  self.assertEqual(h['warm_no_upload']['total_ms']['n'],70)
  self.assertIsNone(h['operator_break_even']['cpu_direct_ms'])
  self.assertEqual(h['long_mean_tps']['cpu'],5.73)
  self.assertAlmostEqual(h['long_mean_tps']['gpu'],6.285)
  self.assertFalse(h['long_mean_tps']['causal_attribution'])
  self.assertEqual(h['runs']['long-gpu-warm']['weight_upload_payload_bytes'],2263040)
  self.assertEqual(h['runs']['long-gpu-warm']['warm_weight_source_validation_read_floor_bytes'],30*2263040)
 def test_qkv_break_even(self):
  r=analyze(F)['qkv'];d=r['direct_operator']
  self.assertEqual(d['cpu_ms']['n'],11);self.assertEqual(d['gpu_warm_checked_ms']['n'],10)
  self.assertFalse(d['kernel_only_can_break_even'])
  self.assertGreater(d['kernel_only_zero_sync_floor_ms']['min'],d['cpu_ms']['max'])
  self.assertLess(d['optimistic_cpu_max_sync_budget_ms']['max'],0)
  self.assertGreater(d['snapshot_plus_oracle_ms']['min'],d['cpu_ms']['max'])
  self.assertEqual(r['runs']['gpu-warm']['weight_upload_payload_bytes'],26738688)
  self.assertEqual(r['runs']['gpu-warm']['activation_h2d_payload_bytes'],11*2176)
  self.assertEqual(r['runs']['gpu-warm']['result_d2h_payload_bytes'],11*49152)
 def test_static_compile_only(self):
  r=analyze(F)['packed_candidate'];self.assertEqual(r['checks'],12615)
  self.assertIn('timing unmeasured',r['status'])
 def reject(self,mutate):
  f=copy.deepcopy(F);mutate(f)
  with self.assertRaises(ValueError):analyze(f)
 def test_bad_pin(self):self.reject(lambda f:f['hc']['source'].update(blob='wrong'))
 def test_bad_rows(self):self.reject(lambda f:f['qkv']['runs']['gpu-warm'].update(row_checks=1))
 def test_bad_shapes(self):self.reject(lambda f:f['packed_candidate']['layouts']['qkv0'].update(rows=1))
 def test_bad_oracle(self):self.reject(lambda f:f['qkv']['runs']['gpu-warm']['calls'][1].__setitem__(12,1))
 def test_bad_profile(self):self.reject(lambda f:f['qkv']['runs']['gpu-warm']['profile_ms'].__setitem__(1,0.1))
 def test_bad_phase(self):self.reject(lambda f:f['hc']['runs']['gpu-warm']['calls'][1].__setitem__(7,99))
 def test_bad_transfer_flag(self):self.reject(lambda f:f['hc']['runs']['gpu-warm']['calls'][0].__setitem__(1,0))
 def test_bad_output_pair(self):self.reject(lambda f:f['hc']['runs']['long-gpu-warm'].update(output_sha256='wrong'))
 def test_bad_warm_count(self):self.reject(lambda f:f['hc']['runs']['reverse-gpu-warm'].update(warm_hits=31))
if __name__=='__main__':unittest.main()

