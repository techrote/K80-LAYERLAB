import unittest
from dataclasses import replace
from resident_backing import BankKey, DeviceKey, Residency, digest

class Transport:
    def __init__(self): self.uploads=[];self.drops=0;self.bad=False
    def upload(self,d,b):
        self.uploads.append((d,digest(b),len(b)))
        return (d,digest(b),len(b) if not self.bad else 1)
    def drop(self): self.drops+=1

class Test(unittest.TestCase):
    def setUp(self):
        self.b=bytes(range(64))
        self.k=BankKey("a"*64,"synthetic",1,"fixture",8,8,2,2,digest(self.b))
        self.d=DeviceKey("fixture",1,"b"*64)
        self.r=Residency(2048);self.tr=Transport()
    def admit(self): self.assertTrue(self.r.admit(self.k,self.d,self.b,self.tr))
    def start(self,rs=(0,1),a=b"\x02\x03\x04\x05"):
        return self.r.begin(self.k,self.d,self.b,rs,a)
    def oracle(self,b,r,a):
        return [sum(b[e*8+j*4+i]*a[q*2+i%2] for i in range(4))
                for q,e in enumerate(r) for j in range(2)]
    def test_warm_exact(self):
        self.admit()
        for rs in [(0,1),(1,0),(7,6),(3,5)]:
            t=self.start(rs);self.assertIsNotNone(t)
            ref=self.oracle(self.b,rs,t.activation)
            self.assertEqual(tuple(ref),self.r.finish(t,ref,self.oracle))
        self.assertEqual(len(self.tr.uploads),1)
        self.assertEqual(sum(e.get("oracle_values",0) for e in self.r.ledger),16)
        self.assertTrue(all(e["weight_upload_bytes"]==0 and e["selected_bytes_validated"]==0 for e in self.r.ledger if e["event"]=="begin"))
    def test_unproven_alias(self):
        self.admit()
        live=bytearray(self.b);readonly=memoryview(live).toreadonly()
        self.assertFalse(self.r.admit(self.k,self.d,readonly,self.tr));live[0]=99
        self.assertIsNone(self.start())
        self.assertFalse(self.r.admit(self.k,self.d,live,self.tr))
        self.assertFalse(self.r.admit(self.k,self.d,bytes(live),self.tr))
        self.admit()
        equal=bytes(bytearray(self.b));self.assertEqual(equal,self.b);self.assertIsNot(equal,self.b)
        self.assertIsNone(self.r.begin(self.k,self.d,equal,(0,1),b"1234"))
    def test_new_version_reload_context_module(self):
        for key,dev in [(replace(self.k,version=2),self.d),(replace(self.k,model_sha="d"*64),self.d),(self.k,replace(self.d,context_generation=2)),(self.k,replace(self.d,module_sha="c"*64))]:
            self.admit();t=self.start()
            self.assertIsNone(self.r.begin(key,dev,self.b,(0,1),b"1234"))
            self.assertIsNone(self.r.finish(t,[0]*4,self.oracle))
    def test_upload_refusals(self):
        self.assertFalse(self.r.admit(self.k,self.d,self.b,None))
        self.tr.bad=True
        self.assertFalse(self.r.admit(self.k,self.d,self.b,self.tr));self.assertEqual(self.tr.drops,1)
        self.assertIsNone(self.start())
        self.assertFalse(Residency(63).admit(self.k,self.d,self.b,self.tr))
    def test_invalid_route_and_activation(self):
        self.admit()
        for rs,a in [((),b""),((1,1),b"1234"),((8,),b"12"),((True,),b"12"),((1,),b"1234"),((1,),bytearray(b"12"))]:
            self.assertIsNone(self.start(rs,a))
        self.assertEqual(len(self.tr.uploads),1)
    def test_mismatch_stale_overlap(self):
        self.admit();t=self.start()
        self.assertIsNone(self.r.finish(t,[0]*4,self.oracle));self.assertIsNone(self.start())
        self.admit();t=self.start();self.assertIsNone(self.start())
        self.assertIsNone(self.r.finish(t,[0]*4,self.oracle))
        self.admit();t=self.start();self.r.fail(t);self.assertIsNone(self.start())
    def test_nonfinite_and_wrong_extent(self):
        for bad in ([float("nan")]*4,[float("inf")]*4,[1,2,3]):
            self.admit();self.assertIsNone(self.r.finish(self.start(),bad,self.oracle))
    def test_crop(self):
        k=replace(self.k,output_type="BF16")
        self.assertTrue(self.r.admit(k,self.d,self.b,self.tr))
        t=self.r.begin(k,self.d,self.b,(0,1),b"1234")
        ref=self.oracle(self.b,t.routes,t.activation)
        self.assertIsNone(self.r.finish(t,ref,self.oracle))
        self.assertTrue(self.r.admit(k,self.d,self.b,self.tr))
        t=self.r.begin(k,self.d,self.b,(0,1),b"1234")
        ref=self.oracle(self.b,t.routes,t.activation)
        self.assertIsNone(self.r.finish(t,[x-0.0001 for x in ref],self.oracle,int))
    def test_reentrant_revocation(self):
        self.admit();t=self.start();ref=self.oracle(self.b,t.routes,t.activation)
        def revoked(b,r,a): self.r.invalidate("reload");return ref
        self.assertIsNone(self.r.finish(t,ref,revoked))
    def test_reentrant_upload(self):
        def revoked(d,b): self.r.invalidate('reload during transfer'); return (d,digest(b),len(b))
        self.tr.upload=revoked
        self.assertFalse(self.r.admit(self.k,self.d,self.b,self.tr))
        self.assertIsNone(self.start())
    def test_log_bounded(self):
        self.admit()
        for _ in range(1100): self.start((),b"")
        self.assertEqual(len(self.r.ledger),1024)

if __name__=="__main__": unittest.main(verbosity=2)
