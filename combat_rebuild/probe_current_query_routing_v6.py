"""Counterfactual routing audit: same checkpoint, only current-read semantics."""
import json,time
from collections import defaultdict
import torch
from .compact import W,write_json,sha
from .information_selector_v6 import InformationSelector,current_features
from .information_training_io_v2 import Inputs
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary
from .train import Data,group
from .train_information_v4 import evaluate

def run():
    torch.set_num_threads(1)
    root=W/'combat_rebuild/information_current_routing_v6';root.mkdir(exist_ok=False)
    old=W/'combat_rebuild/information_selector_temporal_v4';r=json.loads((old/'RESULT.json').read_bytes())
    state=torch.load(r['source_checkpoint'],map_location='cpu',weights_only=False)
    query=torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    selector=InformationSelector(state['symbols'],state['blueprints']);selector.load_state_dict(query['information'])
    combat=CombatPolicy(c,64);combat.load_state_dict(state['combat'])
    manifest=json.loads((W/'combat_rebuild/information_run_005/MANIFEST.json').read_bytes())
    data=Data([g['compact'] for g in manifest['games']],c);inputs=Inputs(data,'cpu');vg=defaultdict(list)
    import random
    for row in data.labels:
        if row['game'] in manifest['holdout_games']:vg[group(row['decision'])].append(row)
    quick=[row for rows in vg.values() for row in random.Random(2026102001).sample(rows,min(3,len(rows)))]
    def progress(**v):
        v['updated']=time.time();write_json(root/'PROGRESS.json',v);print(json.dumps(v),flush=True)
    cold=evaluate(selector,combat,inputs,quick,progress,query_only=True)
    sequential=evaluate(selector,combat,inputs,quick,progress,sequential=True,query_only=True)
    features=torch.load(old/'TRAIN_ONLY_FEATURES.pt',map_location='cpu',weights_only=False);new={};i=0
    for family,items in features['cases'].items():
        new[family]=[]
        for t,p,f in items:
            history=features['origins'][i]['history'];i+=1
            new[family].append((current_features(t,history),p,f))
    features['cases']=new;torch.save(features,root/'TRAIN_ONLY_FEATURES.pt')
    path=root/'selector.pt';torch.save(query,path)
    write_json(root/'RESULT.json',dict(completed=True,checkpoint=str(path),sha256=sha(path),source_checkpoint=r['source_checkpoint'],
        source_sha256=r['source_sha256'],same_parameter_tensors_as_v4=True,optimizer_steps=0,holdout_not_used_for_gradient=True,
        cold=cold,sequential=sequential,full_historical_observation_unchanged=True,diagnostic_only=True,combat_trained=False))
    progress(phase='completed')
if __name__=='__main__':run()
