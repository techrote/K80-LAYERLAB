"""Validate one retained, filtered CPU-only full graph witness; never execute inference."""
import json, re, sys
from collections import Counter
from pathlib import Path

def fields(line):
    return dict(re.findall(r'(\w+)=([^ ]+)', line))

def analyze(path):
    text=Path(path).read_text(encoding='utf-8')
    blocks={}
    for match in re.finditer(r'^=== (OFF|ON) ===\n(.*?)(?=^=== |\Z)',text,re.MULTILINE|re.DOTALL):
        blocks[match[1]]=match[2].splitlines()
    if set(blocks)!={'OFF','ON'}: raise ValueError('missing paired controls')
    obs={k:[fields(x) for x in v if x.startswith('step=')] for k,v in blocks.items()}
    assert obs['OFF']==obs['ON'] and len(obs['ON'])==3
    assert [int(x['tokens']) for x in obs['ON']]==[5,1,1]
    assert all(x['vocab']==x['finite']=='248320' for x in obs['ON'])
    assert all('exit=0' in v and sum(x.startswith('load_backend: loaded CPU backend') for x in v)==1 for v in blocks.values())
    assert not any(x.startswith('K80_FULL_GRAPH38 ') for x in blocks['OFF'])
    rows=blocks['ON']; start=next(i for i,x in enumerate(rows) if x.startswith('K80_FULL_GRAPH38 original ')); finish=next(i for i,x in enumerate(rows) if x.startswith('K80_FULL_GRAPH38 post_end '))
    assert rows[start-1]=='CPU_WITNESS begin step=1 tokens=1 position=5 phase=decode_singleton'
    assert rows[finish+1]=='CPU_WITNESS end step=1 rc=0'
    graph=fields(rows[start]); post=next(fields(x) for x in rows if x.startswith('K80_FULL_GRAPH38 post '))
    assert graph['seq']==post['seq']=='1' and post['paired']=='1'
    assert graph['graph_nodes']=='5419' and graph['labels']=='26' and graph['edges']=='45'
    assert graph['external_intermediate']==graph['intermediate_outputs']=='0'
    assert post['n_copies']=='1' and post['changed']==post['new_edges']==post['changed_metadata']=='0'
    assert post['authoritative_copy_slot_unknown']=='1' and post['publish_allowed']=='0'
    assert sum(x.startswith('K80_FULL_GRAPH38 original ') for x in rows)==1
    assert sum(x.startswith('K80_FULL_GRAPH38 original_end ') for x in rows)==1
    tensors={int(v['label']):v for v in (fields(x) for x in rows if x.startswith('K80_FULL_GRAPH38 tensor '))}
    edges=[fields(x) for x in rows if x.startswith('K80_FULL_GRAPH38 consumer ')]
    assert len(tensors)==26 and len(edges)==45 and len({(e['label'],e['node'],e['slot']) for e in edges})==45
    anchor=[next(v for v in tensors.values() if v['node']==graph[a]) for a in ('gate','up','down','out')]
    assert [v['op'] for v in anchor]==['29','29','29','2'] and all(v['type']=='0' for v in anchor)
    assert len({v['ref2'] for v in anchor[:3]})==1
    router=tensors[int(anchor[0]['ref2'])]; assert router['type']=='26' and router['ne']=='8,1,1,1'
    router_edges=[e for e in edges if e['label']==router['label']]
    assert len(router_edges)==4 and any(e['node']=='5214' and e['slot']=='1' for e in router_edges)
    weights=[fields(x) for x in rows if x.startswith('K80_FULL_GRAPH38 anchor_weight ')]
    assert len(weights)==3 and [x['type'] for x in weights]==['14','14','8'] and all(x['present']==x['host_buffer']=='1' and x['post_original']==x['label'] for x in weights)
    span=[v for v in tensors.values() if int(graph['first'])<=int(v['node'])<=int(graph['last'])]
    assert len(span)==20 and all(x['type']=='0' for x in span)
    assert Counter(x['op'] for x in span)=={'29':3,'98':1,'6':1,'36':8,'2':7}
    assert [int(x['view_offs']) for x in span if x['op']=='36']==[8192*i for i in range(8)]
    final_edges=[e for e in edges if e['label']==anchor[3]['label']]
    assert final_edges==[{'label':anchor[3]['label'],'node':'5248','slot':'0'}]
    return {'matched_output':obs['ON'],'fresh_singleton_position':5,'original':graph,'post':post,'all_span_activations':'F32','span_ops':dict(Counter(x['op'] for x in span)),'router_label':router,'router_consumers':router_edges,'weight_references':weights,'final_output_consumers':final_edges,'scheduler_copy_slot':'UNKNOWN','model_owner':'UNKNOWN','publish_allowed':False}

if __name__=='__main__':
    print(json.dumps(analyze(sys.argv[1]),indent=2))