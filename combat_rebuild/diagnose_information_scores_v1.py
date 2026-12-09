"""Read-only held-out score audit of the saved independent query network."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import torch
from .compact import W, write_json
from .train import Data, group
from .information_training_io_v2 import Inputs
from .information_selector_v1 import InformationSelector, needed_request
from .policy_information_v1 import EncoderContract, Vocabulary
from .query_input_v2 import QuerySession

def run():
    torch.set_num_threads(1)
    root=W/'combat_rebuild/information_run_004'
    state=torch.load(root/'progress_selector_000600_000000.pt',map_location='cpu',weights_only=False)
    contract=EncoderContract()
    contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
    manifest=json.loads((root/'MANIFEST.json').read_bytes())
    data=Data([g['compact'] for g in manifest['games']],contract)
    inputs=Inputs(data,'cpu')
    selector=InformationSelector(state['symbols'],state['blueprints']).eval()
    selector.load_state_dict(state['information'])
    frames=defaultdict(list)
    for row in data.labels:
        if row['game'] in manifest['holdout_games']:frames[(row['game'],row['index'])].append(row)
    selected=[]
    # All held-out frames that contain a production, skill, or technology command.
    # Bound the diagnostic count; this is a diagnostic, not the full validation.
    families=Counter()
    for key,rows in frames.items():
        kinds={needed_request(r['decision']).kind for r in rows}-{'unit_details'}
        if kinds and any(families[k]<15 for k in kinds):
            selected.append((key,rows))
            families.update(kinds)
    records=[]
    with torch.no_grad():
        for (game,index),rows in selected:
            q=QuerySession(contract.catalogue);q.advance(inputs.frame(dict(game=game,index=index)),episode=game)
            t=selector.tensors(q.observation());s=selector.scores(t);order=s.argsort(descending=True).tolist()
            rank={i:n+1 for n,i in enumerate(order)}
            required={needed_request(r['decision']) for r in rows}
            records.append(dict(game=game,index=index,
                top=[dict(request=t['requests'][i].__dict__,score=float(s[i])) for i in order[:8]],
                required=[dict(request=r.__dict__,rank=rank[i],score=float(s[i]))
                          for i,r in enumerate(t['requests']) if r in required]))
    output=dict(frames=len(records),selection='diagnostic frames with menu-dependent actions; not full holdout',
        records=records)
    write_json(root/'QUERY_SCORE_DIAGNOSTIC.json',output)
    ranks=defaultdict(list)
    for record in records:
        for r in record['required']:ranks[r['request']['kind']].append(r['rank'])
    print(json.dumps(dict(frames=len(records),ranks={k:dict(n=len(v),minimum=min(v),median=sorted(v)[len(v)//2],top3=sum(x<=3 for x in v)) for k,v in ranks.items()})))

if __name__=='__main__':run()
