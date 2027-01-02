import dataclasses
import math
import unittest

from hybrid_residency import (Device, GiB, LayerInventory, dispatch_window, load_shape,
                              plan_stages, reference_partials, stage_transfer, state_floor,
                              synthetic_inventory)


class HybridResidencyTests(unittest.TestCase):
    def setUp(self):
        self.flash=load_shape("flash-next")
        self.q4=load_shape("qwen4")

    def plan(self, shape, devices=2, budget=10*GiB, host=110*GiB, max_alloc=2*GiB,
             layers=None, priority=None, cuts=None):
        layers=synthetic_inventory(shape) if layers is None else layers
        ds=[Device("gpu"+str(i),budget,max_alloc,512*1024**2) for i in range(devices)]
        cuts=[i*shape.layers//devices for i in range(devices+1)] if cuts is None else cuts
        if priority is None:
            priority={(i,e):shape.expert_count-e for i in range(shape.layers) for e in range(shape.expert_count)}
        return plan_stages(shape,layers,ds,cuts,host,
                           28_800_000_000 if shape==self.flash else 11_520_000_000,
                           8*GiB,2*GiB,600_000_000,600_000_000,2048,1,priority)

    def test_profiles(self):
        self.assertEqual((self.flash.layers,self.flash.expert_count,self.flash.top_k,self.flash.hidden),(48,512,10,2560))
        self.assertEqual((self.q4.layers,self.q4.expert_count,self.q4.top_k,self.q4.hidden),(40,256,8,2048))
        self.assertEqual(sum(self.flash.sparse(i) for i in range(48)),12)
        self.assertEqual(sum(self.q4.sparse(i) for i in range(40)),10)
        for s in (self.flash,self.q4):
            self.assertEqual(s.ple_rows_per_token,16)

    def test_state_floors(self):
        self.assertEqual(state_floor(self.flash,0,2048,1),(0,3_268_608))
        self.assertEqual(state_floor(self.q4,0,2048,1),(0,2_195_456))
        self.assertEqual(state_floor(self.flash,3,2048,1),(6_291_456,0))
        self.assertEqual(state_floor(self.q4,3,5,2),(30_720,0))
        self.assertGreater(state_floor(self.flash,0,2048,2)[1],state_floor(self.flash,0,2048,1)[1])

    def test_qsa_indexer_allocates_both_slots_per_cell(self):
        # Independent source-shaped byte layout, not old logical pool count.
        for s in (self.flash,self.q4):
            for context in (1,3,4,5,1024,2048,200_000,262_144):
                for sequences in (1,2):
                    for index_bytes in (2,4):
                        expected = sequences*context*(2*s.kv_heads*s.head_dim*2+2*s.indexer_dim*index_bytes)
                        with self.subTest(s=s.publisher, context=context, sequences=sequences, index_bytes=index_bytes):
                            self.assertEqual(state_floor(s,3,context,sequences,index_bytes=index_bytes),(expected,0))
        self.assertEqual(sum(state_floor(self.q4,i,200_000,1)[0] for i in range(40)),6_144_000_000)
        self.assertEqual(sum(state_floor(self.q4,i,200_000,1,index_bytes=2)[0] for i in range(40)),5_120_000_000)

    def test_actual_shape_fixture_byte_counts(self):
        self.assertEqual(synthetic_inventory(self.flash)[0].expert_bytes[0],2_764_800)
        self.assertEqual(synthetic_inventory(self.q4)[0].expert_bytes[0],1_769_472)

    def test_all_devices_have_unique_exact_stage_and_budgets(self):
        for s in (self.flash,self.q4):
            for n in (1,2,4,6):
                with self.subTest(s=s.publisher,n=n):
                    p=self.plan(s,n)
                    self.assertEqual(p["status"],"FIT_ESTIMATE")
                    self.assertEqual(p["physical"],"NOT RUN")
                    covered=[]
                    hot=[]
                    for d in p["devices"]:
                        covered.extend(range(d["start"],d["end"]))
                        self.assertLessEqual(d["required_bytes"],d["budget_bytes"])
                        self.assertTrue(all(d["start"]<=i<d["end"] for i,e in d["hot"]))
                        hot.extend(tuple(x) for x in d["hot"])
                    self.assertEqual(covered,list(range(s.layers)))
                    self.assertEqual(len(hot),len(set(hot)))
                    self.assertEqual(p["host"]["expert_backing_bytes"],
                                     synthetic_inventory(s)[0].expert_bytes[0]*s.layers*s.expert_count)
                    self.assertEqual(p["weights_streamed_per_decode_token"],0)

    def test_refuse_aggregate_fit_when_device_partition_cannot_fit(self):
        p=self.plan(self.q4,2,budget=6*GiB,cuts=[0,39,40])
        self.assertEqual(p["status"],"NO_FIT")
        p=self.plan(self.flash,2,host=64*GiB)
        self.assertEqual(p["reason"],"host capacity")
        self.assertEqual(self.plan(self.q4,max_alloc=500_000_000)["status"],"NO_FIT")

    def test_no_duplicate_backing_for_hot_cache(self):
        p=self.plan(self.flash,2)
        cold=self.plan(self.flash,2,priority={})
        self.assertEqual(p["host"],cold["host"])
        self.assertEqual(sum(d["hot_expert_bytes"] for d in cold["devices"]),0)
        self.assertGreater(sum(d["hot_expert_bytes"] for d in p["devices"]),0)

    def test_mixed_dispatch_and_partial_numerical_parity(self):
        for s in (self.flash,self.q4):
            ids=list(range(s.top_k))
            p=self.plan(s,2,priority={(0,e):1 for e in ids[:3]})
            d=dispatch_window(s,p,0,[ids,list(reversed(ids))])
            self.assertEqual(d["tokens"][0]["gpu_experts"],ids[:3])
            self.assertEqual(d["tokens"][0]["cpu_experts"],ids[3:])
            self.assertEqual(d["tokens"][1]["gpu_experts"],list(reversed(ids[:3])))
            self.assertEqual(d["cpu_activation_logical_bytes"],2*s.hidden*4)
            self.assertEqual(d["cpu_partial_logical_bytes"],2*s.hidden*4)
            self.assertEqual(d["weight_logical_bytes"],0)
            self.assertIsNone(d["observed_wire_bytes"])
            weights=[(i+1)/55 for i in ids]
            out={i:[i+0.2,-i*0.75,1.0] for i in ids}
            _,_,mixed=reference_partials(d["tokens"][0],weights,out)
            expected=[math.fsum(weights[i]*out[i][j] for i in ids) for j in range(3)]
            for a,b in zip(mixed,expected):
                self.assertAlmostEqual(a,b,places=12)

    def test_all_hot_no_host_roundtrip(self):
        s=self.q4
        p=self.plan(s,2,priority={(0,e):1 for e in range(s.top_k)})
        r=dispatch_window(s,p,0,[list(range(s.top_k))])
        self.assertEqual(r["cpu_activation_logical_bytes"],0)
        self.assertEqual(r["cpu_partial_logical_bytes"],0)
        self.assertEqual(r["tokens"][0]["cpu_experts"],[])

    def test_all_cold_one_roundtrip_not_k_roundtrips(self):
        s=self.flash
        p=self.plan(s,2,priority={})
        r=dispatch_window(s,p,0,[list(range(s.top_k))])
        self.assertEqual(r["cpu_activation_logical_bytes"],s.hidden*4)
        self.assertEqual(r["cpu_partial_logical_bytes"],s.hidden*4)
        self.assertEqual(r["tokens"][0]["gpu_experts"],[])

    def test_four_streams_two_staged_legs(self):
        p=self.plan(self.flash,6)
        r=stage_transfer(self.flash,p,3)
        per=3*2560*4*4
        self.assertEqual(r["logical_bytes"],5*per)
        self.assertEqual(r["leg_payload_bytes"],10*per)
        self.assertEqual(r["edges"][0]["legs"][0]["destination"],"host")
        self.assertIsNone(r["observed_copy_count"])

    def test_strict_refusal(self):
        s=self.q4
        p=self.plan(s,2,priority={})
        with self.assertRaises(ValueError):
            self.plan(s,2,cuts=[0,20,39])
        with self.assertRaises(ValueError):
            self.plan(s,2,priority={(99,0):1})
        with self.assertRaises(ValueError):
            self.plan(s,2,priority={(0,0):-1})
        with self.assertRaises(ValueError):
            dispatch_window(s,p,0,[[0]*s.top_k])
        with self.assertRaises(ValueError):
            dispatch_window(s,p,0,[list(range(s.top_k-1))+[s.expert_count]])
        with self.assertRaises(ValueError):
            dispatch_window(s,{"status":"NO_FIT"},0,[list(range(s.top_k))])
        with self.assertRaises(ValueError):
            state_floor(s,0,s.max_context+1,1)
        with self.assertRaises(ValueError):
            state_floor(s,0,1,True)
        with self.assertRaises(ValueError):
            reference_partials({"original_order":[0,1],"gpu_experts":[0,1],"cpu_experts":[1]},
                               [0.4,0.6],{0:[1],1:[2]})

    def test_cross_family_and_tampered_stage_refuse(self):
        import copy
        p=self.plan(self.flash,2,priority={(0,1):1})
        with self.assertRaises(ValueError):
            dispatch_window(self.q4,p,0,[list(range(self.q4.top_k))])
        bad=copy.deepcopy(p)
        bad["devices"][0]["hot"].append([30,1])
        with self.assertRaises(ValueError):
            dispatch_window(self.flash,bad,0,[list(range(self.flash.top_k))])
        bad=copy.deepcopy(p)
        bad["devices"][1]["start"]-=1
        with self.assertRaises(ValueError):
            stage_transfer(self.flash,bad,1)
        bad=copy.deepcopy(p)
        bad["devices"][0]["required_bytes"]=bad["devices"][0]["budget_bytes"]+1
        with self.assertRaises(ValueError):
            stage_transfer(self.flash,bad,1)

    def test_oversized_one_expert_remains_host(self):
        s=self.q4
        layers=synthetic_inventory(s)
        l=layers[0]
        layers[0]=dataclasses.replace(l,expert_bytes=(3*GiB,)+l.expert_bytes[1:])
        p=self.plan(s,2,layers=layers,priority={(0,0):999,(0,1):1})
        self.assertEqual(p["status"],"FIT_ESTIMATE")
        self.assertEqual(p["devices"][0]["hot"],[[0,1]])


if __name__=="__main__":
    unittest.main(verbosity=2)
