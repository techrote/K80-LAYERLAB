import hashlib
import math
import random
import struct
import unittest
from dataclasses import replace

from cache_dispatch_oracle import ExpertCache, Identity, Token, digest


def packed(layer, expert, delta=0):
    # Deliberately layer-sensitive, exact FP32 binary fractions.
    vals = [(((layer * 11 + expert * 7 + p * 3 + delta) % 31) - 15) / 16
            for p in range(12)]
    return struct.pack("<12f", *vals)


def dense_reference(payload, x):
    # Independent explicit two-wide scalar equations (not oracle's loops).
    a,b,c,d,e,f,g,h,i,j,k,l = struct.unpack("<12f", payload)
    r = a*x[0]+b*x[1]
    s = c*x[0]+d*x[1]
    p = (r/(1+math.exp(-r)))*(e*x[0]+f*x[1])
    q = (s/(1+math.exp(-s)))*(g*x[0]+h*x[1])
    return i*p+j*q, k*p+l*q


def token(ids, x=(0.75,-0.25)):
    # No independent renormalization of device/CPU partials.
    return Token(x, tuple(ids), tuple((i+1)/36 for i in range(8)))


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.identity = Identity(digest(b"fixture model"), digest(b"fixture PLE table"),
                                 digest(b"fixture dense split layout"), 2, 2)
        self.payloads = {(l,e): packed(l,e) for l in (0,5) for e in range(256)}
        self.hashes = {k: digest(v) for k,v in self.payloads.items()}
        self.shared = packed(39,231)
        self.gate = (0.5,-0.75)
        self.shared_hashes = {l:digest(self.shared+struct.pack("<2f",*self.gate)) for l in (0,5)}
        self.cache = ExpertCache(self.identity,(0,5),16,self.hashes,self.shared_hashes)
        self.reads = []

    def read(self,k):
        self.reads.append(k)
        return self.payloads[k]

    def dispatch(self, l, ts, lim, read=None, identity=None, shared=None, gate=None):
        return self.cache.dispatch(identity or self.identity, l, tuple(ts), lim, read or self.read,
                                   shared_payload=self.shared if shared is None else shared,
                                   shared_gate=self.gate if gate is None else gate)

    def expected(self,l,t):
        sh = dense_reference(self.shared,t.hidden)
        sig = 1/(1+math.exp(-sum(a*b for a,b in zip(t.hidden,self.gate))))
        ref = [sig*v for v in sh]
        for e,w in zip(t.ids,t.weights):
            y = dense_reference(self.payloads[l,e], t.hidden)
            ref = [a+w*b for a,b in zip(ref,y)]
        return ref

    def check_output(self,l,ts,r):
        self.assertEqual(r["shared_evaluations"],len(ts))
        self.assertEqual(r["ple_upload_bytes"],0)
        self.assertIsNone(r["wire_bytes"])
        for t,y in zip(ts,r["outputs"]):
            for a,b in zip(y,self.expected(l,t)):
                self.assertAlmostEqual(a,b,places=12)

    def test_zero_upload_and_fractional_partition(self):
        a=token(range(8)); r=self.dispatch(0,[a],0)
        self.assertEqual((r["unique_hits"],r["unique_misses"]),(0,8))
        self.assertEqual((r["weight_upload_bytes"],r["host_input_bytes"],r["host_partial_bytes"]),(0,8,8))
        self.assertEqual(len(r["host_keys"]),8)
        self.check_output(0,[a],r)
        r=self.dispatch(0,[a],3*48+47)
        self.assertEqual(len(r["fills"]),3)
        self.assertEqual(r["weight_upload_bytes"],144)
        self.assertEqual(len(r["host_keys"]),5)
        self.check_output(0,[a],r)

    def test_union_reads_dedup_and_selected_order(self):
        a,b=token([7,0,1,2,3,4,5,6]),token([7,1,10,11,12,13,14,15],(-0.5,0.25))
        r=self.dispatch(0,[a,b],7*48)
        self.assertEqual((r["unique_misses"],len(self.reads),len(set(self.reads))),(14,14,14))
        self.assertEqual(r["fixture_backing_read_bytes"],14*48)
        self.assertEqual(r["weight_upload_bytes"],7*48)
        self.assertEqual(r["host_input_bytes"],16)
        self.assertEqual(r["host_partial_bytes"],16)
        self.assertEqual(r["ownership"][0],("device-slot",)*7+("host",))
        self.assertEqual(r["ownership"][1][:2],("device-slot",)*2)
        self.check_output(0,[a,b],r)

    def test_warm_hits_eviction_layer_identity(self):
        a,b=token(range(8)),token(range(8,16))
        self.dispatch(0,[a,b],16*48)
        self.reads.clear()
        r=self.dispatch(0,[a],0)
        self.assertEqual((r["unique_hits"],r["weight_upload_bytes"],len(self.reads)),(8,0,0))
        self.check_output(0,[a],r)
        r=self.dispatch(5,[a],8*48)
        self.assertEqual(r["unique_misses"],8)  # same IDs, other layer
        self.assertEqual(set(r["evictions"]),{(0,e) for e in b.ids})
        self.check_output(5,[a],r)
        c=token([0,1,2,3,4,5,6,254])
        r=self.dispatch(0,[c],48)
        self.assertEqual(r["unique_hits"],7)
        self.assertFalse(set(r["evictions"]) & {(0,e) for e in c.ids})
        self.check_output(0,[c],r)

    def test_fault_after_first_good_read_rolls_oracle_state_back(self):
        a=token(range(8))
        self.dispatch(0,[a],8*48)
        before=self.cache.snapshot()
        b=token(range(8,16))
        def corrupt(k):
            return self.payloads[k] if k[1]!=10 else b"X"*48
        with self.assertRaisesRegex(ValueError,"corrupt"):
            self.dispatch(0,[b],8*48,read=corrupt)
        self.assertEqual(self.cache.snapshot(),before)
        r=self.dispatch(0,[b],8*48)
        self.assertEqual(len(r["fills"]),8)
        self.check_output(0,[b],r)

    def test_model_ple_layout_mismatch_and_bad_route_fail_before_read(self):
        a=token(range(8)); before=self.cache.snapshot()
        for changed in (replace(self.identity,checkpoint=digest(b"other")),
                        replace(self.identity,ple=digest(b"other")),
                        replace(self.identity,layout=digest(b"other"))):
            with self.assertRaisesRegex(ValueError,"rebuild"):
                self.dispatch(0,[a],384,identity=changed)
        for bad in (token([0]*8),token([-1,1,2,3,4,5,6,7]),
                    token([0,1,2,3,4,5,6,256]),
                    replace(a,weights=(math.nan,)*8),replace(a,weights=(-1,)*8)):
            with self.assertRaises(ValueError):
                self.dispatch(0,[bad],384)
        with self.assertRaisesRegex(ValueError,"layer"):
            self.dispatch(1,[a],384)
        with self.assertRaisesRegex(ValueError,"shared"):
            self.dispatch(0,[a],384,shared=b"X"*48)
        with self.assertRaisesRegex(ValueError,"shared"):
            self.dispatch(0,[a],384,gate=(0.0,0.0))
        with self.assertRaisesRegex(ValueError,"upload"):
            self.dispatch(0,[a],-1)
        self.assertEqual(self.reads,[])
        self.assertEqual(self.cache.snapshot(),before)

    def test_distinct_selection_refused_without_read(self):
        with self.assertRaisesRegex(ValueError,"distinct"):
            self.dispatch(0,[token(range(8)),token(range(8,16)),token(range(16,24))],384)
        self.assertEqual(self.reads,[])
        self.assertEqual(self.cache.snapshot()[0],0)

    def test_nonfinite_payload_even_when_digest_matches(self):
        key=(0,0); self.payloads[key]=struct.pack("<12f",*(float("nan"),)*12)
        self.hashes[key]=digest(self.payloads[key])
        self.cache=ExpertCache(self.identity,(0,5),16,self.hashes,self.shared_hashes)
        before=self.cache.snapshot()
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            self.dispatch(0,[token(range(8))],384)
        self.assertEqual(self.cache.snapshot(),before)

    def test_multitoken_sequence_churn_matches_dense_exactly(self):
        rng=random.Random(82411); records=[]
        for turn in range(64):
            l=(0,5)[turn%2]
            ids=rng.sample(range(256),8)
            second=ids[:4]+rng.sample([e for e in range(256) if e not in ids],4)
            ts=[token(ids,(0.5,-0.75)),token(second,(-0.125,0.875))]
            cap=(0,1,4,8,12)[turn%5]*48
            r=self.dispatch(l,ts,cap)
            self.check_output(l,ts,r)
            self.assertEqual(r["unique_hits"]+r["unique_misses"],12)
            self.assertLessEqual(r["weight_upload_bytes"],cap)
            self.assertEqual(r["weight_upload_bytes"],48*len(r["fills"]))
            self.assertEqual(len(r["host_keys"])+len(r["fills"]),r["unique_misses"])
            self.assertFalse(set(r["evictions"]) & {(l,e) for t in ts for e in t.ids})
            records.append((r["unique_hits"],len(r["host_keys"]),r["weight_upload_bytes"]))
        print("CHURN 64 batches 128 tokens, aggregate unique hits/CPU-miss/weight bytes:",
              tuple(sum(row[i] for row in records) for i in range(3)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
