"""Bounded selector repair experiment on train games; separate held-out frames."""
import json,random,time
from collections import defaultdict,Counter
from pathlib import Path
import torch
from .compact import W,write_json,sha
from .train import Data,group
from .information_training_io_v2 import Inputs
from .information_selector_v3 import InformationSelector,needed_request,relevant_requests
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary
from .query_input_v2 import QuerySession
from .train_information_v4 import evaluate

def run():
    torch.set_num_threads(1);rng=random.Random(202610204);root=W/'combat_rebuild/information_selector_probe_v3'
    root.mkdir(exist_ok=False)
    previous=W/'combat_rebuild/information_run_005'
    path=previous/'progress_selector_000400_000000.pt'
    state=torch.load(path,map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    selector=InformationSelector(state['symbols'],state['blueprints']);selector.load_state_dict(state['information'])
    combat=CombatPolicy(c,64);combat.load_state_dict(state['combat'])
    manifest=json.loads((previous/'MANIFEST.json').read_bytes());data=Data([g['compact'] for g in manifest['games']],c);inputs=Inputs(data,'cpu')
    frames=defaultdict(list);groups=defaultdict(set);validation=defaultdict(list)
    for r in data.labels:
        if r['game'] in manifest['holdout_games']:validation[group(r['decision'])].append(r);continue
        key=r['game'],r['index'];frames[key].append(r)
        q=needed_request(r['decision']);groups[q.kind if q else 'basic'].add(key)
    quick=[r for rows in validation.values() for r in random.Random(2026102001).sample(rows,min(3,len(rows)))]
    def progress(**value):
        value.update(updated=time.time());write_json(root/'PROGRESS.json',value);print(json.dumps(value),flush=True)
    cases=[]
    for family,keys in sorted(groups.items()):
        for game,index in rng.sample(sorted(keys),min(80,len(keys))):
            labels=frames[(game,index)];q=QuerySession(c.catalogue);q.advance(inputs.frame(dict(game=game,index=index)),episode=game)
            for stage in range(2):
                obs=q.observation();positive=relevant_requests(labels,obs)
                cases.append((selector.tensors(obs),positive))
                eligible=sorted(positive,key=lambda r:(r.kind,r.target))
                if not eligible:break
                request=rng.choice(eligible)
                if request in q.requests():q.answer(request)
        progress(phase='prepare_detached_train_features',family=family,cases=len(cases))
    optimizer=torch.optim.AdamW(selector.parameters(),lr=8e-4)
    for step in range(1,401):
        optimizer.zero_grad();value=0.
        for _ in range(4):
            t,p=rng.choice(cases);loss,_=selector.relevance_loss_encoded(t,p);(loss/4).backward();value+=float(loss.detach())/4
        torch.nn.utils.clip_grad_norm_(selector.parameters(),2.);optimizer.step()
        if step%50==0:progress(phase='selector_repair',step=step,loss=value)
    cold=evaluate(selector,combat,inputs,quick,progress,query_only=True)
    sequential=evaluate(selector,combat,inputs,quick,progress,sequential=True,query_only=True)
    pathout=root/'selector.pt';torch.save(dict(information=selector.state_dict(),optimizer=optimizer.state_dict(),source_checkpoint=str(path),source_sha256=sha(path)),pathout)
    write_json(root/'RESULT.json',dict(completed=True,checkpoint=str(pathout),sha256=sha(pathout),
        train_feature_states=len(cases),steps=400,cold=cold,sequential=sequential,
        source_checkpoint=str(path),source_sha256=sha(path),diagnostic_only=True,combat_trained=False))
    progress(phase='completed')

if __name__=='__main__':run()
