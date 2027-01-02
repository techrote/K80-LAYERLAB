"""Validate the retained paired #5 original and #6 actual CPU allocation trace."""
import json,re,sys
from pathlib import Path

def fields(s): return dict(re.findall(r'(\w+)=([^ ]+)',s))
def one(lines,prefix):
    found=[fields(x) for x in lines if x.startswith(prefix)]; assert len(found)==1,prefix; return found[0]
def check(path):
    lines=Path(path).read_text(encoding='utf-8').splitlines()
    assert 'exit=0' in lines and sum(x.startswith('load_backend: loaded CPU backend ') for x in lines)==1
    assert not any(x.startswith(('K80_SLOT38 refusal=','K80_FULL_GRAPH38 refusal=')) for x in lines)
    a=one(lines,'K80_SLOT38 allocation '); end=one(lines,'K80_SLOT38 end ')
    graph=one(lines,'K80_FULL_GRAPH38 original '); post=one(lines,'K80_FULL_GRAPH38 post ')
    assert a['graph_nodes']==graph['graph_nodes']=='5419' and a['first']==graph['first']=='5221' and a['last']==graph['last']=='5240'
    assert a['labels']==graph['labels']=='26' and a['edges']==graph['edges']=='45'
    assert a['splits']=='1' and a['inputs']=='0' and a['current_slot']==a['next_slot']=='0' and a['n_copies']=='1'
    assert a['direct']=='45' and a['mapped']==a['unknown']=='0' and end['rows']=='45' and end['allocation_only']==end['no_values_read']=='1'
    assert a['immutable_owner']==end['immutable_owner']=='UNKNOWN' and a['publish_allowed']==end['publish_allowed']=='0'
    assert post['paired']=='1' and post['n_copies']=='1' and post['changed']==post['new_edges']==post['changed_metadata']=='0'
    pre=lines.index('CPU_WITNESS begin step=1 tokens=1 position=5 phase=decode_singleton'); finish=lines.index('CPU_WITNESS end step=1 rc=0')
    ords=[next(i for i,x in enumerate(lines) if x.startswith(p)) for p in ('K80_FULL_GRAPH38 original ','K80_FULL_GRAPH38 original_end ','K80_SLOT38 allocation ','K80_SLOT38 end ','K80_FULL_GRAPH38 post ','K80_FULL_GRAPH38 post_end ')]
    assert pre<ords[0]<ords[1]<ords[2]<ords[3]<ords[4]<ords[5]<finish
    prior=[fields(x) for x in lines if x.startswith('K80_FULL_GRAPH38 consumer ')]; rows=[fields(x) for x in lines if x.startswith('K80_SLOT38 edge ')]
    def key(x):return tuple(int(x[k]) for k in ['node','slot','label'])
    assert len(prior)==len(rows)==45 and len({key(x) for x in rows})==45 and [key(x) for x in rows]==[key(x) for x in prior]
    for x in rows:
        assert x['kind']=='DIRECT_REFERENCE' and x['consumer_split']==x['consumer_backend']==x['source_backend']=='0'
        assert all(x[k]=='-1' for k in ('copy_split','copy_input','copy_required','copy_split_local'))
        assert x['host']=='1' and x['immutable_owner']=='UNKNOWN'
    weights=[x for x in rows if x['usage']=='1']; compute=[x for x in rows if x['usage']=='2']
    assert len(weights)==3 and [key(x) for x in weights]==[(5221,0,20),(5222,0,23),(5224,0,24)] and all(x['same_buffer_at_allocation']=='1' for x in weights)
    assert len(compute)==42 and all(x['same_buffer_at_allocation']=='0' for x in compute)
    ids=[key(x) for x in rows if x['label']=='22'];assert ids==[(5214,1,22),(5221,2,22),(5222,2,22),(5224,2,22)]
    out=[key(x) for x in rows if x['label']=='19'];assert out==[(5248,0,19)]
    output=[x for x in lines if x.startswith('step=')]
    assert output==['step=0 tokens=5 position=0 next_id=11751 vocab=248320 finite=248320 logits_fnv64=8b550c084c5c5be0','step=1 tokens=1 position=5 next_id=13 vocab=248320 finite=248320 logits_fnv64=55db6852a352a408','step=2 tokens=1 position=6 next_id=561 vocab=248320 finite=248320 logits_fnv64=2459187f3a1bd756']
    return {'allocation':a,'post':post,'same_snapshot_edge_keys':45,'weight_edges':weights,'compute_buffer_edges':42,'router_consumers':ids,'final_consumer':out,'matched_previous_output':output,'actual_copy_mapping_exercised':False,'allocation_slot':0,'authoritative_copy_destination':None,'immutable_owner':'UNKNOWN','publish_allowed':False}
if __name__=='__main__': print(json.dumps(check(sys.argv[1]),indent=2))
