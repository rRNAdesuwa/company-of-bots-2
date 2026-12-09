"""Use bounded reads, cached acquisition features, and existing exact vocabulary."""
from pathlib import Path

def build():
    root=Path(__file__).parent;out=root/'train_information_v3.py';assert not out.exists()
    s=(root/'train_information_v2.py').read_text(encoding='utf8')
    s=s.replace('from collections import Counter,defaultdict','from collections import Counter,defaultdict,OrderedDict')
    s=s.replace('from .information_training_io_v1 import Inputs','from .information_training_io_v2 import Inputs\nfrom .information_feature_cache_v1 import relevance_loss_encoded')
    s=s.replace("def progress(**p):write_json(output/'PROGRESS.json',dict(p,pid=os.getpid(),started=started,updated=time.time(),data_retained=True))", "def progress(**p):\n        value=dict(p,pid=os.getpid(),started=started,updated=time.time(),data_retained=True)\n        write_json(output/'PROGRESS.json',value);print(json.dumps(value),flush=True)")
    a=s.index('    seen=set()');b=s.index("    device='cpu'",a)
    s=s[:a]+'''    # The existing vocabulary was already fitted on this identical training
    # split, provider and curriculum. Reusing its strings does not load weights.
    old_manifest=json.loads((W/'combat_rebuild/query_run_005/training/MANIFEST.json').read_bytes())
    for name in ('query_input_v2.py','query_curriculum_v4.py','policy_query_v3.py','policy_query_v2.py'):
        path=Path(__file__).with_name(name);assert sha(path)==old_manifest['source_pins'][str(path)]
    progress(phase='verified_vocabulary_reused_without_network_weights')
'''+s[b:]
    s=s.replace('frame_cache_limit=4','frame_cache_limit=1,query_feature_cache_limit=256')
    a=s.index('    def qexample():');b=s.index('    try:',a)
    s=s[:a]+'''    query_cache=OrderedDict()
    def qexample():
        kind=rng.choice(kinds);game,index=rng.choice(query_groups[kind]);labels=frames[(game,index)]
        relevant=sorted({needed_request(r['decision']) for r in labels},key=lambda r:(r.kind,r.target))
        initial=None
        if kind=='catalogue':
            choices=[needed_request(r['decision']) for r in labels if r['decision'].get('argument_symbol')]
            if choices:initial=rng.choice(choices)
        elif relevant and rng.random()<.5:initial=rng.choice(relevant)
        key=(game,index,initial)
        if key not in query_cache:
            q=QuerySession(c.catalogue);q.advance(inputs.frame(dict(game=game,index=index)),episode=game)
            if initial is not None and initial in q.requests():q.answer(initial)
            obs=q.observation();query_cache[key]=(selector.tensors(obs),relevant_requests(labels,obs))
            while len(query_cache)>256:query_cache.popitem(last=False)
        query_cache.move_to_end(key)
        for r in labels:used.add((r['game'],r['ordinal']))
        return query_cache[key]
    def note_grads():
        for family,model in [('information',selector),('combat',combat)]:
            for name,p in model.named_parameters():
                if p.grad is not None and bool(p.grad.abs().sum()):gradients[family][name]+=1
'''+s[b:]
    s=s.replace('q,labels=qexample();total,counts=selector.relevance_loss(q.observation(),labels)',
                'features,positive=qexample();total,counts=relevance_loss_encoded(selector,features,positive)')
    s=s.replace('q,labels=qexample();qt,counts=selector.relevance_loss(q.observation(),labels)',
                'features,positive=qexample();qt,counts=relevance_loss_encoded(selector,features,positive)')
    with out.open('x',encoding='utf8',newline='\n') as f:f.write(s)
    return out

if __name__=='__main__':print(build())
