"""Separate conditional head learning from autonomous query/actor performance."""
import argparse,json,random
from collections import Counter,defaultdict
from pathlib import Path
import torch
from .compact import sha,write_json
from .train import Data,group
from .information_training_io_v2 import Inputs
from .information_selector_v6 import InformationSelector
from .policy_information_v4 import EncoderContract,CombatPolicy,Vocabulary,encode_inputs
from .query_curriculum_v4 import trajectory
from .learning_query_v2 import predict,pointer_index
from .actions import DECODER

def run(root):
    torch.set_num_threads(1);root=Path(root)
    cp=json.loads((root/'LATEST_CHECKPOINT.json').read_bytes())
    assert sha(cp['path'])==cp['sha256']
    state=torch.load(cp['path'],map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    selector=InformationSelector(state['symbols'],state['blueprints']);selector.load_state_dict(state['information'])
    combat=CombatPolicy(c,64);combat.load_state_dict(state['combat']);selector.eval();combat.eval()
    manifest=json.loads((root/'MANIFEST.json').read_bytes())
    data=Data([g['compact'] for g in manifest['games']],c);inputs=Inputs(data,'cpu');groups=defaultdict(list)
    for row in data.labels:
        if row['game'] in manifest['holdout_games']:groups[group(row['decision'])].append(row)
    chosen=[r for rows in groups.values() for r in random.Random(2026102001).sample(rows,min(3,len(rows)))]
    counts=defaultdict(Counter);examples=[]
    with torch.no_grad():
        for row in chosen:
            real=row['decision'];obs=trajectory(row,inputs.frame(row),c.catalogue)[-1][0]
            x,px=encode_inputs(c,selector,obs,data.terrain[row['game']])
            actor=pointer_index(x,DECODER.actor_kind_for_opcode(real['opcode']),real['actor_id'])
            d,_=predict(combat,x,px,owner=data.readers[row['game']].start['binding']['observer'],actor_index_override=actor)
            k=group(real);v=counts[k];v['n']+=1
            if d is not None:
                v['opcode_correct']+=int(d['opcode']==real['opcode'])
                v['opcode_argument_correct']+=int(d['opcode']==real['opcode'] and d.get('argument_symbol')==real.get('argument_symbol'))
                if real.get('argument_symbol') and len(examples)<30:examples.append(dict(expected=real,prediction=d))
    result=dict(checkpoint=cp,rows=len(chosen),conditional_head_diagnostic=True,autonomous_performance=False,
        actor_and_query_curriculum_supplied_for_diagnosis=True,per_action_group=dict(counts),examples=examples,
        interpretation='This isolates whether action/argument heads learned anything; it cannot qualify a free-running model or a game.',
        auditor_sha256=sha(__file__))
    write_json(root/f"ACTION_HEAD_DIAGNOSTIC_{state['combat_steps']:06d}.json",result)
    print(json.dumps(dict(rows=len(chosen),per_action_group=dict(counts))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();run(a.root)
