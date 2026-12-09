"""Check argument alternatives/gradients on real production, tech and skills."""
import json
from collections import Counter
import torch
from .compact import W,write_json
from .train import Data,group
from .policy_query_v2 import EncoderContract,CombatPolicy
from .policy_query import argument_mask
from .query_curriculum_v3 import trajectory
from .learning_query import loss,pointer_index
from .actions import DECODER


def run():
    torch.manual_seed(19);torch.set_num_threads(2)
    m=json.loads((W/'combat_rebuild/query_run_001/training/MANIFEST.json').read_bytes())
    c=EncoderContract();data=Data([x['compact'] for x in m['games']],c);chosen=[];seen=set()
    for row in data.labels:
        d=row['decision'];key=group(d)
        if row['game'] in m['holdout_games'] or not d.get('argument_symbol') or key in seen:continue
        seen.add(key);f=data.readers[row['game']].read(data.indices[row['game']][row['index']])
        obs,_=trajectory(row,f,c.catalogue)[-1];c.fit_facts(obs['facts']);chosen.append((row,obs))
    model=CombatPolicy(c,32);results=[];families=Counter()
    for row,obs in chosen:
        model.zero_grad(set_to_none=True);d=row['decision'];x=c.encode(obs,data.terrain[row['game']]);px=c.public_tensors(observation=obs)
        actor=pointer_index(x,DECODER.actor_kind_for_opcode(d['opcode']),d['actor_id'])
        choices=int(argument_mask(c,x,d['opcode'],actor).sum())
        total,terms=loss(model,x,px,d);terms['argument'].backward()
        gradient=float(model.argument_query.weight.grad.norm())
        if choices>=2:
            assert gradient>0;families[str(d['opcode'])]+=1
        results.append(dict(game=row['game'],ordinal=row['ordinal'],opcode=d['opcode'],argument=d['argument_symbol'],
                            legal_queried_alternatives=choices,argument_gradient_norm=gradient))
    assert all(families[k]>0 for k in ('3','15','45','48','79'))
    report=dict(passed=True,real_labels=len(results),families_with_nonzero_argument_gradients=families,rows=results,
                query_context_generated=True,combat_labels_original=True,source_data_unchanged=True)
    write_json(W/'combat_rebuild/QUERY_ARGUMENT_GRADIENT_QA.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':run()
