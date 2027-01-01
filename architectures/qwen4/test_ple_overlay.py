import io
import struct
import unittest
from gguf_inventory import parse_header
from ple_overlay import NAME, validate_overlay, verify_hash_metadata

def pack(fmt,*values): return struct.pack("<"+fmt,*values)
def st(s):
    b=s.encode();return pack("Q",len(b))+b
def make_gguf(items, metadata=None):
    md={"general.architecture":"qwen4exp"}
    if metadata: md.update(metadata)
    h=b"GGUF"+pack("IQQ",3,len(items),len(md))
    for k,v in md.items():
        h+=st(k)+pack("I",8)+st(v) if isinstance(v,str) else st(k)+pack("II",4,v)
    offset=0; payload=b""
    for name,dims,kind,data in items:
        h+=st(name)+pack("I",len(dims))+pack("Q"*len(dims),*dims)+pack("IQ",kind,offset)
        payload+=data
        offset+=len(data)
        if len(items)>1 and name!=items[-1][0]:
            pad=(-offset)%32;offset+=pad;payload+=b"\0"*pad
    h+=b"\0"*((-len(h))%32)
    return h+payload

BASE=[(NAME,(32,2),8,b"\0"*68),("output.weight",(1,),0,pack("f",1.0))]
BF16=[(NAME,(32,2),30,pack("H",0x3f80)*64)]
def get(items, md=None):
    data=make_gguf(items,md)
    return parse_header(io.BytesIO(data),len(data))
class TestOverlay(unittest.TestCase):
    def check(self,base,overlay,kind="BF16"):
        return validate_overlay([base],overlay,kind,(32,2))
    def test_bf16_header_and_payload(self):
        b=make_gguf(BF16)
        h=parse_header(io.BytesIO(b),len(b)); start=h["data_start"]
        self.assertEqual(start%32,0)
        self.assertEqual(b[start:start+4],b"\x80\x3f\x80\x3f")
        self.assertEqual(h["tensors"][0].nbytes,128)
        r=self.check(get(BASE),h)
        self.assertEqual(r["effective_packed_tensor_bytes"],132)
        self.assertEqual(r["base_tensor_count"],2)
        self.assertEqual(r["payload_identity"],"NOT VERIFIED")
    def test_q8_control(self):
        self.assertEqual(self.check(get(BASE),get(BASE[:1]),"Q8_0")["effective_packed_tensor_bytes"],72)
    def test_wrong_name(self):
        with self.assertRaisesRegex(ValueError,"exactly"): self.check(get(BASE),get([("wrong",BF16[0][1],30,BF16[0][3])]))
    def test_wrong_dtype(self):
        with self.assertRaisesRegex(ValueError,"exactly"): self.check(get(BASE),get(BASE[:1]))
    def test_wrong_dims(self):
        with self.assertRaisesRegex(ValueError,"exactly"): self.check(get(BASE),get([(NAME,(64,1),30,BF16[0][3])]))
    def test_multiple(self):
        with self.assertRaisesRegex(ValueError,"exactly"): self.check(get(BASE),get(BF16+BASE[1:]))
    def test_trailing_payload(self):
        data=make_gguf(BF16)+b"!"
        h=parse_header(io.BytesIO(data),len(data))
        with self.assertRaisesRegex(ValueError,"trailing"): self.check(get(BASE),h)
    def test_wrong_architecture(self):
        with self.assertRaisesRegex(ValueError,"architecture"):self.check(get(BASE),get(BF16,{"general.architecture":"other"}))
    def test_numbered_overlay(self):
        with self.assertRaisesRegex(ValueError,"standalone"): self.check(get(BASE),get(BF16,{"split.count":1}))
    def test_no_ple(self):
        with self.assertRaisesRegex(ValueError,"embedded"): self.check(get(BASE[1:]),get(BF16))
    def test_hash_metadata_mismatch(self):
        keys={"qwen4exp.ple."+k for k in ("layers","ngram_size","heads_per_ngram","conv_kernel","eos_token_id","image_token_id","layer_multipliers","head_offsets","head_vocab_sizes")}
        keys.add("qwen4exp.embedding_length_per_layer_input")
        base=dict.fromkeys(keys,1)
        self.assertEqual(verify_hash_metadata(base,base.copy(),"BF16"),"exact match")
        mismatch=base.copy(); mismatch["qwen4exp.ple.head_offsets"]=2
        with self.assertRaisesRegex(ValueError,"mismatch"): verify_hash_metadata(base,mismatch,"BF16")
        with self.assertRaisesRegex(ValueError,"missing"): verify_hash_metadata({},{},"BF16")
        self.assertIn("backbone authoritative",verify_hash_metadata(base,{},"Q8_0"))
if __name__=="__main__": unittest.main()
