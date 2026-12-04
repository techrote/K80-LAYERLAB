"""Dry-run the single authenticated publisher pointer; never downloads weights."""
import argparse
import json
from pathlib import Path
import re
import shutil
from layerlab import ROOT, REV, SHA, GIB, integer, read_json, require, filehash, inspect_gguf


def plan_pointer(pointer, free, reserve=2*GIB):
    require(pointer['schema_version']==1 and pointer['status']=='PUBLISHER_POINTER_VERIFIED','unverified pointer')
    require(REV.fullmatch(pointer['revision']),'unpinned revision')
    a=pointer['artifact']; require(SHA.fullmatch(a['sha256']),'invalid pointer hash')
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,199}',a['name']),'unsafe artifact name')
    size=integer(a['bytes'],'bytes',1); integer(free,'free bytes'); integer(reserve,'reserve bytes')
    return {'status':'FIT_ESTIMATE' if free>=size+reserve else 'NO_FIT','scope':'disk only',
            'required_bytes':size+reserve,'free_bytes':free,'artifact':a,'revision':pointer['revision'],
            'runtime_support':'BLOCKED','action':'no download; owner choice required'}


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('directory'); ap.add_argument('--verify-existing',action='store_true'); args=ap.parse_args()
    try:
        p=read_json(ROOT/'models'/'control-pointer.json'); result=plan_pointer(p,shutil.disk_usage(args.directory).free)
        if args.verify_existing:
            a=p['artifact']; f=Path(args.directory)/a['name']; require(f.is_file() and not f.is_symlink(),'local artifact missing')
            require(f.stat().st_size==a['bytes'] and filehash(f)==a['sha256'],'local bytes mismatch')
            result['local_bytes_verified']=True; result['gguf']=inspect_gguf(f)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,OSError) as e: ap.exit(2,'BLOCKED: '+str(e)+'\n')

if __name__=='__main__': main()
