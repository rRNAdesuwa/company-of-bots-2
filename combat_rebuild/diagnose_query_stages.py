"""Bounded training/holdout diagnosis; never a deployment or battle result."""
import json,random,time
from collections import Counter,defaultdict
import torch
from .compact import W,sha,write_json
from .train import Data,group
from .train_query_v3 import Inputs
from .query_curriculum_v3 import trajectory
from .policy_query_v2 import EncoderContract,CombatPolicy,Vocabulary
from .learning_query import choose_query,predict

@torch.no_grad()
def run():
    torch.set_num_threads(2)
    root=W/'combat_rebuild/query_run_003/training'
    result=json.loads((root/'RESULT.json').read_bytes())
    assert sha(result['checkpoint']['path'])==result['checkpoint']['sha256']
    state=torch.load(result['checkpoint']['path'],map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    m=CombatPolicy(c,state['width']);m.load_state_dict(state['model']);m.eval()
    manifest=json.loads((root/'MANIFEST.json').read_bytes())
    data=Data([g['compact'] for g in manifest['games']],c);inp=Inputs(data,'cpu')
    holdout=set(manifest['holdout_games']);buckets=defaultdict(list)
    for r in data.labels:buckets[('holdout' if r['game'] in holdout else 'train',group(r['decision']))].append(r)
    rng=random.Random(2026101911);out=defaultdict(lambda:defaultdict(Counter))
    for (split,g),rows in sorted(buckets.items()):
        for row in rng.sample(rows,min(3,len(rows))):
            for obs,request in trajectory(row,inp.frame(row),c.catalogue):
                x,px=inp.encode(row,obs);chosen,_=choose_query(m,x)
                expected=request.kind if request else 'ACT';got=chosen.kind if chosen else 'ACT'
                count=out[split][expected];count['n']+=1;count['predicted:'+got]+=1
                count['kind_correct']+=int(got==expected);count['exact']+=int(chosen==request)
                if request is None:
                    guess,_=predict(m,x,px,owner=data.readers[row['game']].start['binding']['observer'])
                    d=row['decision'];count['combat_n']+=1
                    count['opcode_correct']+=int(guess is not None and guess['opcode']==d['opcode'])
                    count['actor_opcode_correct']+=int(guess is not None and guess['opcode']==d['opcode'] and guess['actor_id']==d['actor_id'])
    report=dict(at=time.time(),checkpoint_sha256=result['checkpoint']['sha256'],diagnostic_sampling='up to three per opcode/argument group in train and held-out game',
                teacher_forced_query_history=True,not_battle_evaluation=True,stages={s:dict(v) for s,v in out.items()})
    write_json(W/'combat_rebuild/QUERY_STAGE_DIAGNOSIS.json',report);print(json.dumps(report))

if __name__=='__main__':run()
