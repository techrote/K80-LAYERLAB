"""Run exact pinned sibling validator against exact Fabric fixtures; no launch."""
import copy
import hashlib
import importlib.util
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent
donor = pathlib.Path(sys.argv[1])
def blob(p):
    data = p.read_bytes()
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
assert blob(donor)=='23df9856a7425b7d2ac6b58276339d8d028fb57e', 'runtime donor changed'
tpath=root/'fixtures'/'6-shared.json'
ppath=root/'fixtures'/'placement-6-shared.json'
assert blob(tpath)=='b5ac49abfefba021da73c88775549ff50305734e'
assert blob(ppath)=='8e409641590cb7f84776f10ada1e3d20893c478e'
spec=importlib.util.spec_from_file_location('runtime_placement',donor)
placement=importlib.util.module_from_spec(spec)
spec.loader.exec_module(placement)
T=json.loads(tpath.read_text())
P=json.loads(ppath.read_text())
assert placement.validate(T,P)==[(0,7,'gpu0'),(7,14,'gpu1'),(14,20,'gpu2'),(20,27,'gpu3'),(27,34,'gpu4'),(34,40,'gpu5')]
assert placement.propose(T,P)['status']=='BLOCKED'
q=copy.deepcopy(P);q['devices'][1]['layers'][0]['start']=6
try: placement.validate(T,q); raise AssertionError('overlap accepted')
except ValueError: pass
q=copy.deepcopy(P);q['devices'][0]['memory']['weights_bytes']=10**12
try: placement.validate(T,q); raise AssertionError('overflow accepted')
except ValueError: pass
q=copy.deepcopy(P);q['host']['tensors'][0]['bytes']=10**12
try: placement.validate(T,q); raise AssertionError('host overflow accepted')
except ValueError: pass
print(json.dumps({'status':'PASS','assertions':5,'proposal':placement.propose(T,P)},indent=2))
