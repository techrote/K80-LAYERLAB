import copy
import json
import unittest
from pathlib import Path
import hc_residency as hc

def fixture():
    return json.loads((Path(__file__).parent/"fixtures"/"hc-projection-plan.json").read_text())

class TestProjection(unittest.TestCase):
    def test_exact_packed_dimensions(self):
        self.assertEqual(hc.packed_bytes([8192,260],"Q8_0"),hc.WEIGHT_BYTES)
        self.assertEqual(hc.packed_bytes([8192,1],"Q8_0"),hc.PACKED_ACTIVATION_BYTES)
    def test_policy_comparison(self):
        f=fixture()
        a=hc.evaluate(f,"single-slot")
        b=hc.evaluate(f,"prospective-multi-slot")
        self.assertEqual(a["status"],"FIT_ESTIMATE")
        self.assertEqual(b["status"],"FIT_ESTIMATE")
        self.assertEqual(a["device"]["resident_weight_bytes"],hc.WEIGHT_BYTES)
        self.assertEqual(b["device"]["resident_weight_bytes"],hc.WEIGHT_BYTES*3)
        self.assertEqual(b["host"]["projection_snapshot_bytes"],hc.WEIGHT_BYTES*3)
        self.assertEqual(a["traffic_model"]["prefill"]["weight_upload_bytes"],hc.WEIGHT_BYTES*3)
        self.assertEqual(a["traffic_model"]["decode"]["weight_upload_bytes"],hc.WEIGHT_BYTES*6)
        self.assertEqual(b["traffic_model"]["decode"]["weight_upload_bytes"],0)
        self.assertEqual(b["traffic_model"]["decode"]["warm_host_weight_validation_floor_bytes"],hc.WEIGHT_BYTES*6)
        self.assertEqual(a["traffic_model"]["decode"]["packed_activation_h2d"],6*hc.PACKED_ACTIVATION_BYTES)
        self.assertEqual(b["traffic_model"]["decode"]["result_d2h"],6*hc.OUTPUT_BYTES)
        self.assertEqual(len(b["declared_decode_tokens"]),2)
        for token in b["declared_decode_tokens"]:
            self.assertEqual(token["planned_h2d"],3*hc.PACKED_ACTIVATION_BYTES)
            self.assertEqual(token["planned_d2h"],3*hc.OUTPUT_BYTES)
        self.assertEqual(len(b["other_operators_unqualified"]),2)
        self.assertIsNone(b["runtime_argv"])
    def test_capacity_is_not_nominal(self):
        f=fixture()
        a=hc.evaluate(f,"single-slot")
        f["device"]["usable_bytes"]=a["device"]["required_bytes"]
        self.assertEqual(hc.evaluate(f,"single-slot")["status"],"FIT_ESTIMATE")
        self.assertEqual(hc.evaluate(f,"prospective-multi-slot")["status"],"NO_FIT")
        f["device"]["usable_bytes"]=hc.NOMINAL+1
        with self.assertRaises(ValueError): hc.evaluate(f,"single-slot")
    def test_individual_allocation_limit(self):
        f=fixture()
        f["device"]["max_allocation_bytes"]=hc.WEIGHT_BYTES-1
        self.assertEqual(hc.evaluate(f,"single-slot")["status"],"NO_FIT")
    def test_host_backing_and_ple_counted(self):
        f=fixture()
        a=hc.evaluate(f,"single-slot")
        f["host"]["budget_bytes"]=a["host"]["required_bytes"]-1
        self.assertEqual(hc.evaluate(f,"single-slot")["status"],"NO_FIT")
        f["host"]["cpu_model_bytes"]=0
        with self.assertRaises(ValueError): hc.evaluate(f,"single-slot")
    def test_overlap_and_duplicate(self):
        f=fixture()
        f["tensors"][1]["offset"]=32
        with self.assertRaisesRegex(ValueError,"overlapping"): hc.evaluate(f,"single-slot")
        f=fixture()
        f["tensors"][1]["name"]=f["tensors"][0]["name"]
        with self.assertRaisesRegex(ValueError,"identity"): hc.evaluate(f,"single-slot")
    def test_unsupported_dtype_shape_or_byte_count(self):
        for key,value in (("dtype","Q6_K"),("dimensions",[8193,260]),("dimensions",[8192,261]),("bytes",2263041)):
            f=fixture();f["tensors"][0][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError): hc.evaluate(f,"single-slot")
    def test_invalid_shard_extents(self):
        for off in (1,32*2**20,-32):
            f=fixture();f["tensors"][0]["offset"]=off
            with self.subTest(off=off),self.assertRaises(ValueError): hc.evaluate(f,"single-slot")
    def test_order_and_abi_refused(self):
        for key,value in (("token",2),("activation","F16"),("result","F16"),("tensor","missing"),("repetitions",513)):
            f=fixture();f["calls"][3][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError): hc.evaluate(f,"single-slot")
    def test_warm_reuse_not_an_upload(self):
        f=fixture();f["calls"]=[{**f["calls"][3],"repetitions":4}]
        r=hc.evaluate(f,"single-slot")["traffic_model"]["decode"]
        self.assertEqual(r["weight_uploads"],1)
        self.assertEqual(r["warm_host_weight_validation_floor_bytes"],hc.WEIGHT_BYTES*3)
    def test_receipt_replay_and_refusal(self):
        line=lambda cold,upload,ms: f"K80_SINGLE executed weights=2263040 activation=8704 output=1040 cold={cold} upload={upload} total_ms={ms}\nK80_SINGLE operator={hc.PROVEN} activation=0 result=0 elements=260 max_abs=0 mismatch=0 bf16_crop_diff=0\n"
        d={"actual_graph":{"log":line(1,1,200)+line(0,0,1.2)+line(0,1,7.1)}}
        r=hc.replay_observed(d)
        self.assertEqual(r["matched_scalar_rows"],780)
        self.assertEqual(r["logged_payload"]["weight_h2d"],2*hc.WEIGHT_BYTES)
        self.assertEqual(r["warm_no_upload"]["count"],1)
        bad=copy.deepcopy(d)
        bad["actual_graph"]["log"]=bad["actual_graph"]["log"].replace("mismatch=0","mismatch=5")
        with self.assertRaises(ValueError): hc.replay_observed(bad)
        bad=copy.deepcopy(d)
        bad["actual_graph"]["log"]=bad["actual_graph"]["log"].replace("activation=8704","activation=8192")
        with self.assertRaises(ValueError): hc.replay_observed(bad)
    def test_prior_model_receipt_has_distinct_scope(self):
        packed="K80_SINGLE executed weights=2263040 activation=8704 output=1040"
        oracle=f"K80_SINGLE operator={hc.PROVEN} activation=0 result=0 elements=260 max_abs=7e-05 mismatch=0 bf16_crop_diff=0"
        tps=lambda n:f"common_perf_print:        eval time = 100 ms / 1 runs ({n} tokens per second)"
        d={"model":{"tensor":{"name":hc.PROVEN,"shape":[8192,260],"quant":8,"storage_span_bytes":2263040}},
           "cpu":{"exit":0,"selected_log":[tps(4.0)]},"gpu":{"exit":0,"selected_log":[packed,oracle,tps(2.0)]},
           "result":{"matched_stdout_sha256":"1"*64,"gpu_successful_calls":1,"scalar_cpu_comparisons":260,
                     "failed_comparisons":0,"max_abs_error":7e-5}}
        r=hc.replay_observed_model(d)
        self.assertEqual(r["activation_payload_bytes"],8704)
        self.assertEqual(r["prior_gpu_decode_tps"],2.0)
        self.assertNotIn("weight_h2d",r)
        bad=copy.deepcopy(d);bad["result"]["scalar_cpu_comparisons"]=261
        with self.assertRaises(ValueError): hc.replay_observed_model(bad)
if __name__=="__main__":
    unittest.main()

