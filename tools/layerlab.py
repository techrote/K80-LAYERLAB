#!/usr/bin/env python3
"""Offline-first commissioning utilities. No network, installation or implicit workload."""
import argparse
import csv
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import shutil
import signal
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
MIB = 1 << 20
SHA = re.compile(r'[0-9a-f]{64}\Z')
REV = re.compile(r'[0-9a-f]{40}(?:[0-9a-f]{24})?\Z')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def integer(n, label, minimum=0, maximum=(1 << 63)-1):
    require(type(n) is int and minimum <= n <= maximum, label)
    return n


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def filehash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, 'duplicate JSON key')
            result[k] = v
        return result
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f, object_pairs_hook=unique, parse_constant=lambda x: require(False, 'nonfinite JSON'))


def private_write(path, obj):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def bounded(argv, seconds=10, cap=2*MIB):
    """Linux-only; no shell, bounded time and combined stdout/stderr, kill process group."""
    integer(seconds, 'timeout', 1, 600)
    integer(cap, 'output cap', 1, 16*MIB)
    start = time.monotonic()
    try:
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=True, env={**os.environ, 'LC_ALL':'C'})
    except OSError as e:
        return {'state': 'unavailable', 'exit': None, 'stdout': '', 'stderr': type(e).__name__, 'seconds': 0}
    buffers = {'stdout': bytearray(), 'stderr': bytearray()}
    state = 'ok'
    try:
        with selectors.DefaultSelector() as s:
            for name in buffers:
                s.register(getattr(p, name), selectors.EVENT_READ, name)
            while s.get_map():
                remaining = seconds - (time.monotonic()-start)
                if remaining <= 0:
                    state = 'timeout'; break
                events = s.select(remaining)
                for key, _ in events:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        s.unregister(key.fileobj); continue
                    room = cap-sum(map(len, buffers.values()))
                    buffers[key.data].extend(chunk[:room])
                    if len(chunk) > room:
                        state = 'output_limit'; break
                if state != 'ok': break
        if state == 'ok':
            try:
                p.wait(timeout=max(0, seconds-(time.monotonic()-start)))
            except subprocess.TimeoutExpired:
                state = 'timeout'
    finally:
        if state != 'ok' or p.poll() is None:
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        p.wait()
        p.stdout.close(); p.stderr.close()
    if state == 'ok' and p.returncode != 0: state = 'failed'
    return {'state': state, 'exit': p.returncode, 'seconds': time.monotonic()-start,
            **{k: v.decode('utf-8', 'replace') for k, v in buffers.items()}}


GPU_FIELDS = ('pci.bus_id', 'memory.total', 'memory.free', 'ecc.mode.current',
              'compute_cap', 'pcie.link.gen.current', 'pcie.link.width.current',
              'temperature.gpu', 'power.draw', 'clocks.current.graphics', 'clocks.current.memory',
              'clocks_throttle_reasons.active', 'ecc.errors.uncorrected.volatile.total', 'driver_version')


def number(value, multiplier=1, minimum=0):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{1,16}', value): return None
    n = int(value)*multiplier
    return n if minimum <= n < (1 << 63) else None


def parse_inventory(raw, salt, scope='observed'):
    """Never copy UUID, bus ID, hostname, raw telemetry, or nvidia-smi index into public topology."""
    require(scope in ('synthetic', 'observed'), 'scope')
    require(isinstance(salt, bytes) and len(salt) >= 32, 'private salt')
    def out(name):
        r = raw.get(name, {})
        return r.get('stdout', '') if r.get('state') == 'ok' else ''
    def alias(uuid): return 'gpu-'+hmac.new(salt, uuid.encode(), hashlib.sha256).hexdigest()[:20]
    ids = []
    for row in csv.reader(out('gpu_ids').splitlines()):
        if len(row) == 1 and re.fullmatch(r'GPU-[0-9a-fA-F-]{8,80}', row[0].strip()): ids.append(row[0].strip())
    require(len(ids) == len(set(ids)), 'duplicate UUID')
    fields = {}
    for field in GPU_FIELDS:
        values = {}
        for row in csv.reader(out(field).splitlines()):
            if len(row) == 2 and row[0].strip() in ids:
                key = row[0].strip()
                require(key not in values, 'duplicate GPU field row')
                values[key] = row[1].strip()
        fields[field] = values
    devices, links = [], []
    for uid in sorted(ids, key=alias):
        a = alias(uid)
        get = lambda field: fields[field].get(uid)
        gen = number(get('pcie.link.gen.current'), minimum=1)
        width = number(get('pcie.link.width.current'), minimum=1)
        # Endpoint observations only. Actual upstream switches and physical board grouping unknown.
        link = 'endpoint-'+a
        if gen is not None or width is not None:
            links.append({'id': link, 'upstream_id': None, 'generation': gen, 'width': width, 'scope': scope})
        total = number(get('memory.total'), MIB)
        free = number(get('memory.free'), MIB)
        if total is not None and free is not None and free > total: free = None
        cc = get('compute_cap')
        devices.append({'id': a, 'board_id': 'unknown-board-'+a, 'ordinal': None,
                        'compute_capability': cc if cc and re.fullmatch(r'[0-9]+\.[0-9]+', cc) else None,
                        'memory_total_bytes': total, 'memory_free_bytes': free,
                        'ecc': {'Enabled':'enabled','Disabled':'disabled'}.get(get('ecc.mode.current'), 'unknown'),
                        'link_ids': [link] if gen is not None or width is not None else [], 'numa_node': None})
    mem = dict(re.findall(r'^(MemTotal|MemAvailable):\s+(\d+) kB$', out('meminfo'), re.M))
    cpu = out('lscpu')
    flags = re.search(r'^Flags:\s*(.*)$', cpu, re.M)
    profile = ' '.join(x for x in ('sse4_2','avx','avx2','avx512f','fma') if flags and x in flags[1].split()) or None
    numa = re.search(r'^NUMA node\(s\):\s*(\d+)\s*$', cpu, re.M)
    host = {'memory_total_bytes': number(mem.get('MemTotal'), 1024), 'memory_available_bytes': number(mem.get('MemAvailable'), 1024),
            'numa_nodes': number(numa[1], minimum=1) if numa else None, 'cpu_profile': profile}
    if host['memory_total_bytes'] is not None and host['memory_available_bytes'] is not None and host['memory_available_bytes'] > host['memory_total_bytes']:
        host['memory_available_bytes'] = None
    topo = {'schema_version': 1, 'scope': scope, 'host': host, 'devices': devices, 'links': links, 'peer_access': []}
    topo['topology_id'] = digest(topo)
    return topo


def inventory(private_dir, approve=False):
    require(approve, 'explicit owner inventory approval required')
    base = Path(private_dir).resolve()
    require(not base.is_relative_to(ROOT), 'private data must be outside repository')
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(base.stat().st_mode & 0o077 == 0, 'private directory must be mode 0700')
    key = base/'alias-key.json'
    if not key.exists(): private_write(key, {'salt': secrets.token_hex(32)})
    require(key.stat().st_mode & 0o077 == 0, 'private alias key permissions')
    salt = bytes.fromhex(read_json(key)['salt'])
    raw = {}
    for name, argv in {'lscpu':['lscpu'], 'pci_tree':['lspci','-t'], 'pci_verbose':['lspci','-vv'],
                       'gpu_topo':['nvidia-smi','topo','-m'], 'toolkit':['nvcc','--version'],
                       'os':['uname','-srmo'], 'storage':['df','-B1'], 'gpu_ids':['nvidia-smi','--query-gpu=uuid','--format=csv,noheader,nounits'],
                       'kernel_errors':['dmesg','--level=err,warn']}.items():
        raw[name] = bounded(argv)
    for field in GPU_FIELDS:
        raw[field] = bounded(['nvidia-smi','--query-gpu=uuid,'+field,'--format=csv,noheader,nounits'])
    try: raw['meminfo'] = {'state':'ok','stdout':Path('/proc/meminfo').read_text()}
    except OSError: raw['meminfo'] = {'state':'unavailable','stdout':''}
    private_write(base/('inventory-'+str(time.time_ns())+'.json'), raw)
    topo = parse_inventory(raw, salt)
    return {'topology': topo, 'query_states': {k:v['state'] for k,v in raw.items()}, 'gate':'INCONCLUSIVE',
            'reason':'Read-only snapshot; board, CUDA ordinal, peer, upstream and safety not qualified. Review private diagnostics locally.'}


# GGUF v2/v3 little endian metadata and known GGML storage types; unknown tensor types block exact accounting.
SCALAR = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
QUANT = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),30:(1,2)}


def inspect_gguf(path):
    size = Path(path).stat().st_size
    with Path(path).open('rb') as f:
        def take(n):
            integer(n, 'read length', 0, 16*MIB)
            require(f.tell()+n <= size, 'truncated GGUF')
            b = f.read(n); require(len(b)==n,'short read'); return b
        def unpack(fmt): return struct.unpack('<'+fmt,take(struct.calcsize('<'+fmt)))[0]
        def skip(n):
            integer(n,'skip length',0,size); require(f.tell()+n<=size,'truncated GGUF'); f.seek(n,1)
        def string(keep):
            n = unpack('Q')
            if keep: return take(integer(n,'metadata string',0,65536)).decode('utf-8','strict')
            skip(n); return None
        def value(t, keep=False):
            if t in SCALAR: return unpack(SCALAR[t])
            if t == 8: return string(keep)
            if t == 9:
                inner,n = unpack('I'),unpack('Q')
                integer(n,'array count',0,2_000_000)
                require(inner in SCALAR or inner == 8,'unsupported array type')
                if inner in SCALAR: skip(n*struct.calcsize('<'+SCALAR[inner]))
                else:
                    for _ in range(n): string(False)
                return {'array_type':inner,'count':n}
            raise ValueError('unsupported metadata type')
        require(take(4)==b'GGUF','GGUF magic')
        version = unpack('I'); require(version in (2,3),'unsupported GGUF version')
        nt,nm = unpack('Q'),unpack('Q')
        integer(nt,'tensor count',1,100_000); integer(nm,'metadata count',0,100_000)
        meta, keys = {},set()
        for _ in range(nm):
            k,t = string(True),unpack('I'); require(k not in keys,'duplicate metadata key'); keys.add(k)
            keep = k in ('general.architecture','general.alignment','general.file_type','split.no','split.count','split.tensors.count') or k.endswith(('.block_count','.embedding_length','.attention.head_count','.attention.head_count_kv','.context_length'))
            v = value(t,keep)
            if keep: meta[k]=v
        align = integer(meta.get('general.alignment',32),'alignment',1,65536)
        require(align & (align-1)==0,'alignment not power of two')
        tensors,names = [],set()
        for _ in range(nt):
            name,nd = string(True),unpack('I'); require(name and name not in names,'duplicate/empty tensor name'); names.add(name)
            integer(nd,'rank',1,4); dims=[integer(unpack('Q'),'dimension',1) for _ in range(nd)]
            typ,off=unpack('I'),unpack('Q'); require(off%align==0,'unaligned tensor offset')
            length=None
            if typ in QUANT:
                block,unit=QUANT[typ]; require(dims[0]%block==0,'invalid quantized row')
                length=dims[0]//block*unit
                for d in dims[1:]: length*=d
                integer(length,'tensor length',1,size)
            tensors.append({'name':name,'shape':dims,'type':typ,'offset':off,'bytes':length})
        start=(f.tell()+align-1)//align*align; require(start<=size,'missing aligned data')
        ordered=sorted(tensors,key=lambda t:t['offset'])
        for i,t in enumerate(ordered):
            boundary=ordered[i+1]['offset'] if i+1<len(ordered) else size-start
            require(t['offset']<boundary<=size-start,'duplicate/out-of-file offset')
            if t['bytes'] is not None: require(t['offset']+t['bytes']<=boundary,'overlapping/truncated tensor')
    exact=all(t['bytes'] is not None for t in tensors)
    return {'version':version,'file_bytes':size,'data_start':start,'metadata':meta,'tensors':tensors,
            'tensor_bytes':sum(t['bytes'] for t in tensors) if exact else None,'accounting':'known_types' if exact else 'BLOCKED'}


def manifest_check(m):
    require(m['status']=='VERIFIED_ARTIFACTS' and REV.fullmatch(m['revision']) and m['id'],'unpinned manifest')
    for k in ('license_sha256','tokenizer_sha256','template_sha256'): require(SHA.fullmatch(m[k]),'missing '+k)
    require(all(isinstance(m[k],str) and m[k] for k in ('source','license','quantization','architecture','graph_requirements')),'missing model metadata')
    integer(m['decoder_layers'],'decoder layers',1,100_000)
    require(isinstance(m['artifacts'],list) and m['artifacts'],'empty artifacts')
    seen=set(); shards=[]
    for a in m['artifacts']:
        name=a['name']; require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,199}',name) and name not in seen,'unsafe/duplicate artifact name')
        seen.add(name); integer(a['bytes'],'artifact bytes',1); require(SHA.fullmatch(a['sha256']),'missing artifact hash')
        require(a['role'] in ('decoder','ple','tokenizer','template','license'),'unknown role')
        if a['role']=='decoder': shards.append(a['sha256'])
    require(shards and len(shards)==len(set(shards)),'missing/duplicate decoder shards')
    for role in ('tokenizer','template','license'):
        require(any(a['role']==role and a['sha256']==m[role+'_sha256'] for a in m['artifacts']),'missing '+role+' artifact')
    if m['architecture'].lower().startswith('qwen4'): require(any(a['role']=='ple' for a in m['artifacts']),'missing PLE artifact')
    return {'id':m['id'],'revision':m['revision'],'shard_sha256':shards,'decoder_layers':m['decoder_layers']}


def acquisition(m, free_bytes, reserve=2*GIB):
    manifest_check(m); integer(free_bytes,'disk free'); integer(reserve,'disk reserve')
    total=sum(a['bytes'] for a in m['artifacts']); required=total+reserve
    return {'status':'FIT_ESTIMATE' if required<=free_bytes else 'NO_FIT','required_bytes':required,'free_bytes':free_bytes,
            'artifacts':m['artifacts'],'action':'dry-run only; no download'}


def verify_artifacts(m, directory):
    model=manifest_check(m); result=[]
    for a in m['artifacts']:
        p=Path(directory)/a['name']; require(p.is_file() and not p.is_symlink(),'artifact absent or symlink')
        require(p.stat().st_size==a['bytes'] and filehash(p)==a['sha256'],'artifact byte identity mismatch')
        if a['role'] in ('decoder','ple'):
            info=inspect_gguf(p); require(info['accounting']=='known_types','unsupported tensor storage type')
            result.append({'name':a['name'],'sha256':a['sha256'],'tensor_bytes':info['tensor_bytes'],'metadata':info['metadata']})
    decoder_names={a['name'] for a in m['artifacts'] if a['role']=='decoder'}
    dec=[x for x in result if x['name'] in decoder_names]
    for x in dec:
        md=x['metadata']; arch=md.get('general.architecture')
        require(arch==m['architecture'] and md.get(arch+'.block_count')==m['decoder_layers'],'GGUF architecture/layer mismatch')
    if len(dec)>1:
        require(all(x['metadata'].get('split.count')==len(dec) for x in dec),'split count mismatch')
        require([x['metadata'].get('split.no') for x in dec]==list(range(len(dec))),'split order mismatch')
    return {'model':model,'verified':result,'manifest_sha256':digest(m)}


MEMORY=('weights_bytes','kv_bytes','recurrent_bytes','workspace_bytes','reserve_bytes','other_bytes')
MODES=('resident_layers','cpu_ple_gpu_layers','mixed_cpu_gpu','cpu_expert','expert_cache','cpu_only')


def validate_plan(t,p,model,runtime_id,context,cache):
    require(t['schema_version']==p['schema_version']==1 and t['topology_id']==p['topology_id'],'topology mismatch')
    require(t['scope']==p['scope'] and t['scope'] in ('synthetic','observed'),'scope mismatch')
    require(p['model']==model and p['runtime_id']==runtime_id and p['context_tokens']==context and p['cache_dtype']==cache,'model/runtime/context/cache mismatch')
    integer(context,'context',1,2048); require(p['mode'] in MODES and p['admission']=='FIT_ESTIMATE','not a fit estimate')
    if t['scope']=='observed': require(runtime_id and REV.fullmatch(model['revision'] or '') and model['shard_sha256'] and all(SHA.fullmatch(x) for x in model['shard_sha256']),'missing exact identities')
    devices={d['id']:d for d in t['devices']}; links={l['id']:l for l in t['links']}
    require(len(devices)==len(t['devices']) and len(links)==len(t['links']),'duplicate topology IDs')
    for d in devices.values(): require(all(x in links for x in d['link_ids']),'unknown link')
    for l in links.values(): require(l['upstream_id'] is None or l['upstream_id'] in links,'unknown upstream')
    for l in links.values():
        seen=set(); q=l['id']
        while q is not None:
            require(q not in seen,'cyclic link graph'); seen.add(q); q=links[q]['upstream_id']
    for edge in t['peer_access']: require(edge['from'] in devices and edge['to'] in devices and edge['from']!=edge['to'],'invalid peer edge')
    spans=[]; used=set(); totals={}
    layers=integer(model['decoder_layers'],'layer count',1,100_000)
    def cover(items):
        require(len(items)<=1,'noncontiguous owner interval')
        for s in items:
            a=integer(s['start'],'layer start',0,layers-1); b=integer(s['end'],'layer end',a+1,layers); spans.append((a,b))
    def budget(amount,cap,demand):
        require(integer(amount,'budget')<=integer(cap,'available memory') and demand<=amount,'allocation exceeds budget/free memory')
    for d in p['devices']:
        k=d['id']; require(k in devices and k not in used,'unknown/duplicate allocation'); used.add(k)
        require(set(d['memory'])==set(MEMORY),'memory components incomplete')
        demand=sum(integer(d['memory'][x],x) for x in MEMORY)
        budget(d['budget_bytes'],devices[k]['memory_free_bytes'],demand); totals[k]=demand; cover(d['layers'])
    h=p['host']; names=[x['name'] for x in h['tensors']]; require(len(names)==len(set(names)),'duplicate host tensor')
    demand=sum(integer(x['bytes'],'host tensor') for x in h['tensors'])+sum(integer(h[x],x) for x in ('workspace_bytes','reserve_bytes','other_bytes'))
    budget(h['budget_bytes'],t['host']['memory_available_bytes'],demand); totals['host']=demand; cover(h['layers'])
    cursor=0
    for a,b in sorted(spans): require(a==cursor,'gap or overlap in layers'); cursor=b
    require(cursor==layers,'incomplete layer cover')
    if p['mode']=='cpu_only': require(not p['devices'],'CPU-only has GPU allocations')
    if p['mode'] in ('resident_layers','cpu_ple_gpu_layers'): require(not h['layers'],'resident mode has CPU decoder layers')
    if p['mode']=='cpu_ple_gpu_layers': require(h['tensors'],'missing host PLE allocation')
    return {'status':'FIT_ESTIMATE','scope':p['scope'],'plan_sha256':digest(p),'topology_sha256':digest(t),'required_bytes':totals,
            'reason':'Arithmetic/identity validation only; allocation, tensor residency and runtime observation not proven.'}


def environment():
    import sys
    return {'scope':'local executable discovery only','python':list(sys.version_info[:3]),
            'linux':sys.platform.startswith('linux'), 'tools':{x:bool(shutil.which(x)) for x in ('lscpu','lspci','nvidia-smi','nvcc','dmesg')},
            'reason':'Availability is not driver, device, runtime or architecture compatibility.'}


def dense_kv_floor(metadata, context, cache):
    # Only ordinary attention with equal K/V head dimensions; reject hybrid/unknown models.
    arch=metadata.get('general.architecture')
    require(arch in ('llama','qwen2','qwen3') and cache=='f16','graph-specific KV witness required')
    def field(k): return integer(metadata[arch+'.'+k],k,1,100_000)
    heads=field('attention.head_count'); kv=field('attention.head_count_kv'); emb=field('embedding_length')
    require(emb%heads==0 and heads%kv==0,'invalid GQA geometry')
    return integer(context,'context',1,2048)*kv*(emb//heads)*4


def matrix():
    return [{'devices':n,'link':link,'context':c,'mode':mode,'repetitions':2,'max_seconds':120,'max_generated_tokens':32,'seed':42,'status':'NOT RUN'}
            for n,link in ((1,'native'),(2,'native'),(1,'x1'),(2,'x1'),(4,'x1/shared'),(6,'x1/shared'))
            for c in (512,1024,2048) for mode in ('resident_layers','cpu_ple_gpu_layers')]


def compare_receipts(rows):
    """Only combine exact matched inputs; report unavailable metrics rather than substitute zeros."""
    require(rows,'no receipts'); keys=('source_commit','build_id','model_id','match_id')
    baseline=tuple(rows[0][k] for k in keys); require(all(baseline),'missing match identity')
    require(all(tuple(r[k] for k in keys)==baseline for r in rows),'unmatched inputs')
    return [{'run_id':r['run_id'],'status':r['status'],'metrics':r['metrics']} for r in rows]


def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('inventory'); i.add_argument('private_dir'); i.add_argument('--approve-inventory',action='store_true')
    g=sub.add_parser('gguf'); g.add_argument('file')
    a=sub.add_parser('acquire-plan'); a.add_argument('manifest'); a.add_argument('directory')
    v=sub.add_parser('verify'); v.add_argument('manifest'); v.add_argument('directory')
    p=sub.add_parser('validate-plan'); p.add_argument('topology'); p.add_argument('plan'); p.add_argument('manifest'); p.add_argument('runtime_id'); p.add_argument('context',type=int); p.add_argument('cache')
    sub.add_parser('matrix'); sub.add_parser('registry'); sub.add_parser('environment')
    n=ap.parse_args()
    try:
        if n.cmd=='inventory': result=inventory(n.private_dir,n.approve_inventory)
        elif n.cmd=='gguf': result=inspect_gguf(n.file)
        elif n.cmd=='acquire-plan': result=acquisition(read_json(n.manifest),shutil.disk_usage(n.directory).free)
        elif n.cmd=='verify': result=verify_artifacts(read_json(n.manifest),n.directory)
        elif n.cmd=='validate-plan': result=validate_plan(read_json(n.topology),read_json(n.plan),manifest_check(read_json(n.manifest)),n.runtime_id,n.context,n.cache)
        elif n.cmd=='matrix': result=matrix()
        elif n.cmd=='environment': result=environment()
        else: result=read_json(ROOT/'models'/'registry.json')
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,OSError,struct.error) as e:
        ap.exit(2,'BLOCKED: '+str(e)+'\n')


if __name__=='__main__': main()
