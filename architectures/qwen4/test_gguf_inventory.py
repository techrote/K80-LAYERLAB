import io
import struct
import unittest
from gguf_inventory import parse_header, combine_shards, summarize, Tensor

def u(fmt,*v): return struct.pack("<"+fmt,*v)
def st(v):
    b=v.encode(); return u("Q",len(b))+b
def meta(k,v):
    return st(k)+(u("I",8)+st(v) if isinstance(v,str) else u("II",4,v))
def fixture(names=("t0","t1"), offsets=(0,256), kind=14, shape=(256,), split=0, count=1):
    md={"general.architecture":"qwen4exp","split.no":split,
        "split.count":count,"split.tensors.count":2*count}
    result=b"GGUF"+u("IQQ",3,len(names),len(md))+b"".join(meta(k,v) for k,v in md.items())
    for n,off in zip(names,offsets):
        result+=st(n)+u("I",len(shape))+u("Q"*len(shape),*shape)+u("IQ",kind,off)
    return result

class ReadGuard(io.BytesIO):
    """Every read must remain inside metadata; no padding or tensor access."""
    def read(self,n=-1):
        if n<0 or self.tell()+n>len(self.getbuffer()): raise AssertionError("past header")
        return super().read(n)

class InventoryTests(unittest.TestCase):
    def test_exact_packed_row(self):
        b=fixture(); h=parse_header(ReadGuard(b),4096)
        self.assertEqual(h["header_read"],len(b))
        self.assertEqual(h["tensors"][0].nbytes,210)
        self.assertEqual(h["tensors"][0].dtype,"Q6_K")
        self.assertEqual(h["data_start"]%32,0)
    def test_reject_overlap(self):
        with self.assertRaisesRegex(ValueError,"overlap"):
            parse_header(io.BytesIO(fixture(offsets=(0,32))),4096)
    def test_reject_short_file(self):
        with self.assertRaisesRegex(ValueError,"out of range"):
            parse_header(io.BytesIO(fixture()),400)
    def test_reject_bad_blocks(self):
        with self.assertRaisesRegex(ValueError,"row block"):
            parse_header(io.BytesIO(fixture(shape=(128,))),4096)
    def test_reject_unknown_enum(self):
        with self.assertRaisesRegex(ValueError,"unimplemented"):
            parse_header(io.BytesIO(fixture(kind=999)),4096)
    def test_duplicate_tensor(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            parse_header(io.BytesIO(fixture(names=("t","t"))),4096)
    def test_truncation(self):
        with self.assertRaisesRegex(ValueError,"truncated"):
            parse_header(io.BytesIO(fixture()[:-1]),4096)
    def test_bounded(self):
        with self.assertRaisesRegex(ValueError,"bound"):
            parse_header(io.BytesIO(fixture()),4096,24)
    def test_split(self):
        a=parse_header(io.BytesIO(fixture(count=2)),4096)
        b=parse_header(io.BytesIO(fixture(names=("t2","t3"),split=1,count=2)),4096)
        self.assertEqual(len(combine_shards([b,a])),4)
        with self.assertRaisesRegex(ValueError,"incomplete"): combine_shards([a,a])
        with self.assertRaises(ValueError): combine_shards([a])
    def test_exact_expert_inventory(self):
        def t(n,d,s):return Tensor(n,d,"Q8_0",0,s)
        ts=[t("per_layer_token_embd.weight",(128,100),13600),t("token_embd.weight",(2048,100),100),t("output.weight",(2048,100),100),
            t("blk.0.ffn_gate_exps.weight",(2048,512,256),2560),
            t("blk.0.ffn_up_exps.weight",(2048,512,256),5120),
            t("blk.0.ffn_down_exps.weight",(512,2048,256),7680),
            t("blk.0.ssm_a",(32,),128),t("blk.1.nextn.enorm.weight",(32,),128)]
        result=summarize(ts,layers=1)
        self.assertEqual(result["layers"][0]["expert_bytes"],60)
        self.assertEqual(result["optional_mtp_tensor_bytes"],128)
        self.assertEqual(result["layers"][0]["dense_bytes"],128)
        with self.assertRaisesRegex(ValueError,"expert bank"): summarize(ts[:-3]+ts[-2:],layers=1)
if __name__=="__main__": unittest.main()
