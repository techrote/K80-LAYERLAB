import copy,json,os,unittest
from pathlib import Path
from mixed_fusion_budget import *
class TestBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=Path(os.environ["K80_MIXED_RECEIPT"]).read_bytes()
        cls.source=json.loads(cls.raw)
    def test_actual(self):
        r=from_bytes(self.raw)
        self.assertFalse(r["dispatch_allowed"])
        self.assertEqual(r["default"],"CPU")
        for p in r["prompts"].values():
            b=p["replacement_budgets_ms"]
            self.assertEqual(len(p["paired"]),30)
            self.assertEqual(b["pair_current_100"]["positive"],0)
            self.assertEqual(b["triplet_current_100"]["positive"],0)
            self.assertEqual(b["triplet_sealed_conditional_100"]["positive"],30)
            self.assertLess(b["triplet_sealed_conditional_90"]["median"],b["triplet_sealed_conditional_100"]["median"])
        self.assertAlmostEqual(r["prompts"]["coding"]["replacement_budgets_ms"]["triplet_sealed_conditional_100"]["median"],.5555)
        self.assertAlmostEqual(r["prompts"]["visual_holdout"]["replacement_budgets_ms"]["triplet_sealed_conditional_100"]["median"],.59215)
    def test_exact_bytes_refusal(self):
        with self.assertRaises(ValueError):from_bytes(self.raw+b" ")
    def test_unmatched_ids(self):
        d=copy.deepcopy(self.source);d["coding"]["selected_layer38_gpu"][3]["ids"]="1,1,1,1,1,1,1,1"
        with self.assertRaises(ValueError):analyze(d)
    def mutate(self,old,new):
        d=copy.deepcopy(self.source);a=d["coding"]["actual_group_logs"]
        a[9]=a[9].replace(old,new)
        self.assertNotEqual(a[9],self.source["coding"]["actual_group_logs"][9])
        return d
    def test_stale_upload(self):
        with self.assertRaises(ValueError):analyze(self.mutate("upload=0","upload=1"))
    def test_bad_extent(self):
        with self.assertRaises(ValueError):analyze(self.mutate("activation=18720","activation=18721"))
    def test_nonfinite(self):
        with self.assertRaises(ValueError):analyze(self.mutate("context_ms=0.015","context_ms=nan"))
    def test_oracle_refusal(self):
        d=copy.deepcopy(self.source);a=d["coding"]["actual_group_logs"];a[10]=a[10].replace("mismatch=0","mismatch=1")
        with self.assertRaises(ValueError):analyze(d)
    def test_allocation(self):
        a=allocation_plan()
        self.assertEqual(a["current"]["aligned_256_bytes"],725755392)
        self.assertEqual(a["pair_shared_input"]["aligned_256_bytes"],725736448)
        self.assertEqual(a["future_device_pack"]["aligned_256_bytes"],725736192)
        self.assertEqual(a["future_device_pack"]["host_input_bytes"],2368)
        self.assertTrue(all(v["minimum_host_output_bytes"]==98304 for v in a.values()))
    def test_amortization(self):
        self.assertIsNone(amortize([.1,.2],.5,100)["warm_tokens_to_repay_observed_cold_delta"])
        self.assertEqual(amortize([.4,.4],.2,10)["warm_tokens_to_repay_observed_cold_delta"],50)

