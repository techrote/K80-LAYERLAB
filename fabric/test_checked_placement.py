import copy,json,unittest
from pathlib import Path
from checked_placement import analyze,screen
F=json.loads((Path(__file__).parent/"fixtures"/"checked-placement-20270101-1641.json").read_text(encoding="utf-8"))
class TestPlacement(unittest.TestCase):
 def test_hc_direct(self):
  h=analyze(F)["hc"];self.assertEqual(h["cpu_direct_ms"]["min"],.187);self.assertEqual(h["cpu_direct_ms"]["max"],.250)
  self.assertEqual(h["row_checks"],2860);self.assertLess(h["single"]["remaining_if_existing_oracle_ms"],0)
  self.assertEqual(h["single"]["theoretical_min_independent_columns_at_zero_other_costs"],5)
  self.assertLess(h["whole_decode"]["observed_delta_pct"],0)
 def test_qkv_snapshot_alone(self):
  q=analyze(F)["qkv"];self.assertEqual(q["warm_snapshot_ms"]["min"],4.351)
  self.assertEqual(q["batches"][1]["optimistic_separate_cpu_cap_ms"],3.268)
  self.assertLess(q["batches"][1]["observed_snapshot_only_headroom_ms"],0)
  self.assertEqual(q["batches"][1]["maximum_snapshot_ms_before_other_costs"],1.28)
  self.assertAlmostEqual(q["batches"][1]["snapshot_reduction_required_pct"],70.58,places=1)
  self.assertEqual(q["batches"][1]["theoretical_min_independent_columns_at_zero_other_costs"],14)
 def test_single_selected_bound_not_full_model(self):
  r=analyze(F);self.assertLess(r["hc"]["single_selected_operator_zero_time_bound_pct_of_cpu_token_time"],.12)
  self.assertLess(r["qkv"]["single_selected_operator_zero_time_bound_pct_of_cpu_token_time"],.42)
 def test_boundary(self):
  self.assertEqual(screen(1,2,.5,4)["screen"],"cannot_break_even_with_measured_snapshot_and_oracle")
  self.assertEqual(screen(1,2,.5,5)["screen"],"not_ruled_out_by_this_arithmetic_only")
  self.assertEqual(screen(1,2,.5,4)["theoretical_min_independent_columns_at_zero_other_costs"],5)
  self.assertIsNone(screen(1,0,1,4)["theoretical_min_independent_columns_at_zero_other_costs"])
 def bad(self,fn):
  f=copy.deepcopy(F);fn(f)
  with self.assertRaises(ValueError):analyze(f)
 def test_pin(self):self.bad(lambda f:f["pins"]["hc"].update(blob="wrong"))
 def test_shape(self):self.bad(lambda f:f["hc"].update(shape=[8192,261]))
 def test_missing_call(self):self.bad(lambda f:f["hc"]["gpu"].pop())
 def test_oracle(self):self.bad(lambda f:f["hc"]["gpu"][1].update(mismatch=1))
 def test_oracle_count(self):self.bad(lambda f:f["qkv"]["gpu"][1].update(elements=1))
 def test_invalid_phase(self):self.bad(lambda f:f["hc"]["gpu"][1].update(snapshot_ms=99))
 def test_invalid_flags(self):self.bad(lambda f:f["qkv"]["gpu"][1].update(cold=1))
 def test_unmatched(self):self.bad(lambda f:f["hc"].update(output_sha256_gpu="wrong"))
 def test_batch_fabricated_timing(self):self.bad(lambda f:f["batch"].update(actual_gpu_timing=True))
 def test_batch_missing_oracle(self):self.bad(lambda f:f["batch"]["budgets"][1].update(mandatory_cpu_oracle_values=0))
 def test_batch_snapshot(self):self.bad(lambda f:f["batch"]["budgets"][1].update(weight_snapshot_bytes=0))
 def test_invalid_screen(self):
  for vals in ((1,0,0,0),(1,-1,0,2),(float("nan"),1,1,2),(1,1,1,True)):
   with self.subTest(vals=vals),self.assertRaises(ValueError):screen(*vals)
if __name__=="__main__":unittest.main()

