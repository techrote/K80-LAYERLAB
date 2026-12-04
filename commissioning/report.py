"""Aggregate only matched benchmark-v1 receipts; never synthesize absent metrics."""
import argparse
import collections
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from layerlab import ROOT, read_json, require, SHA


def report(rows, schema):
    from jsonschema import Draft202012Validator
    validator=Draft202012Validator(schema)
    require(rows,'no receipts'); keys=('source_commit','build_id','model_id','stage','scope')
    first=rows[0]; match=first['match_id']; require(SHA.fullmatch(match),'missing matched-case hash')
    identity=tuple(first['receipt'][k] for k in keys); require(all(identity),'missing exact identities')
    runs=set(); result=[]; metrics=collections.defaultdict(list)
    for row in rows:
        r=row['receipt']; validator.validate(r)
        require(row['match_id']==match and tuple(r[k] for k in keys)==identity,'mixed match/stage/scope')
        require(r['run_id'] not in runs,'duplicate run'); runs.add(r['run_id'])
        result.append({'run_id':r['run_id'],'status':r['status'],'plan_id':r['plan_id'],'topology_id':r['topology_id'],'metrics':r['metrics']})
        for m in r['metrics']:
            if m['kind']=='unavailable': require(m['value'] is None and m['sample_count']==0,'fabricated unavailable metric')
            else: require(m['value'] is not None and math.isfinite(m['value']) and m['sample_count']>0,'invalid metric sample')
            if r['status']=='PASS' and m['kind']=='observed':
                metrics[(r['plan_id'],r['topology_id'],m['name'],m['unit'],m.get('device_id'))].append(m['value'])
    aggregates=[]
    for key,values in metrics.items():
        values.sort(); q=lambda p:values[max(0,math.ceil(len(values)*p)-1)]
        aggregates.append(dict(zip(('plan_id','topology_id','name','unit','device_id'),key)) | {'run_samples':len(values),'p50_of_run_values':q(.5),'p95_of_run_values':q(.95)})
    return {'match_id':match,'identity':dict(zip(keys,identity)),'runs':result,'aggregates':aggregates,
            'note':'Quantiles across run-level observations, not inter-token sample quantiles; failed and unavailable rows retained.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('receipts',nargs='+'); ap.add_argument('--schema',default=ROOT/'contracts'/'benchmark.schema.json'); a=ap.parse_args()
    try: print(json.dumps(report([read_json(x) for x in a.receipts],read_json(a.schema)),indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,OSError) as e: ap.exit(2,'BLOCKED: '+str(e)+'\n')

if __name__=='__main__': main()
