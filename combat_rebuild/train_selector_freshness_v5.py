"""Reuse verified train-only features with exact freshness transformation."""
import json,random,time
from collections import Counter,defaultdict
import torch
from .compact import W,write_json,sha
from .information_selector_v5 import InformationSelector,convert_features
from .information_training_io_v2 import Inputs
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary
from .train import Data,group
from .train_information_v4 import evaluate

def run():
    torch.set_num_threads(2);rng=random.Random(202610207)
    old=W/'combat_rebuild/information_selector_temporal_v4';root=W/'combat_rebuild/information_selector_freshness_v5';root.mkdir(exist_ok=False)
    result=json.loads((old/'RESULT.json').read_bytes());parent=result['source_checkpoint']
    source=torch.load(parent,map_location='cpu',weights_only=False)
    q=torch.load(result['checkpoint'],map_location='cpu',weights_only=False)
    assert sha(parent)==result['source_sha256'] and sha(result['checkpoint'])==result['sha256']
    c=EncoderContract();c.fields=Vocabulary(source['fields']);c.categories=Vocabulary(source['categories'])
    selector=InformationSelector(source['symbols'],source['blueprints']);selector.load_state_dict(q['information'])
    torch.manual_seed(202610207)
    for module in (selector.kind_history,selector.kind_choice,selector.memory):
        for child in module.modules():
            if hasattr(child,'reset_parameters'):child.reset_parameters()
    combat=CombatPolicy(c,64);combat.load_state_dict(source['combat'])
    f=torch.load(old/'TRAIN_ONLY_FEATURES.pt',map_location='cpu',weights_only=False)
    cases={};index=0
    for family,items in f['cases'].items():
        cases[family]=[]
        for t,p,focus in items:
            origin=f['origins'][index];index+=1;assert origin['family']==family
            cases[family].append((convert_features(t,origin['history']),p,focus))
    assert index==len(f['origins'])
    torch.save(dict(cases=cases,origins=f['origins'],source_sha256=f['source_sha256']),root/'TRAIN_ONLY_FEATURES.pt')
    manifest=json.loads((W/'combat_rebuild/information_run_005/MANIFEST.json').read_bytes())
    assert all(o['game'] not in manifest['holdout_games'] for o in f['origins'])
    data=Data([g['compact'] for g in manifest['games']],c);inputs=Inputs(data,'cpu');vg=defaultdict(list)
    for r in data.labels:
        if r['game'] in manifest['holdout_games']:vg[group(r['decision'])].append(r)
    quick=[r for rows in vg.values() for r in random.Random(2026102001).sample(rows,min(3,len(rows)))]
    def progress(**v):
        v['updated']=time.time();write_json(root/'PROGRESS.json',v);print(json.dumps(v),flush=True)
    opt=torch.optim.AdamW(selector.parameters(),lr=4e-4);families=sorted(cases)
    for step in range(1,6001):
        opt.zero_grad();value=0.
        for _ in range(4):
            t,p,focus=rng.choice(cases[rng.choice(families)])
            loss,_=selector.relevance_loss_encoded(t,p,focus);(loss/4).backward();value+=float(loss.detach())/4
        torch.nn.utils.clip_grad_norm_(selector.parameters(),2.);opt.step()
        if step%500==0:progress(phase='bounded_freshness_selector_training',step=step,total=6000,loss=value)
        if step in (2000,6000):
            path=root/f'selector_{step:06d}.pt'
            torch.save(dict(information=selector.state_dict(),optimizer=opt.state_dict(),source_checkpoint=parent,source_sha256=sha(parent)),path)
            cold=evaluate(selector,combat,inputs,quick,progress,query_only=True)
            sequential=evaluate(selector,combat,inputs,quick,progress,sequential=True,query_only=True)
            write_json(root/f'DIAGNOSTIC_{step:06d}.json',dict(cold=cold,sequential=sequential))
    write_json(root/'RESULT.json',dict(completed=True,checkpoint=str(path),sha256=sha(path),cold=cold,sequential=sequential,
        source_checkpoint=parent,source_sha256=sha(parent),holdout_not_used_for_gradient=True,combat_trained=False,
        actual_observation_timestamps_unchanged=True,feature_states=index,steps=6000,diagnostic_only=True))
    progress(phase='completed')

if __name__=='__main__':run()
