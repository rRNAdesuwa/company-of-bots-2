"""Train-only detached features, including genuine earlier-frame query memory."""
import json,random,time
from collections import defaultdict,Counter
import torch
from .compact import W,write_json,sha
from .train import Data,group
from .information_training_io_v2 import Inputs
from .information_selector_v4 import InformationSelector,needed_request,relevant_requests
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary
from .query_input_v2 import QuerySession
from .train_information_v4 import evaluate

def run():
    torch.set_num_threads(2);rng=random.Random(202610205)
    root=W/'combat_rebuild/information_selector_temporal_v4';root.mkdir(exist_ok=False)
    previous=W/'combat_rebuild/information_run_005'
    path=previous/'progress_combat_000400_000300.pt'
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
        if r['decision'].get('argument_symbol'):groups['catalogue'].add(key)
    quick=[r for rows in validation.values() for r in random.Random(2026102001).sample(rows,min(3,len(rows)))]
    def progress(**value):
        value.update(updated=time.time());write_json(root/'PROGRESS.json',value);print(json.dumps(value),flush=True)
    cases=defaultdict(list);origins=[];memory_examples=0
    for family,keys in sorted(groups.items()):
        for game,index in rng.sample(sorted(keys),min(140,len(keys))):
            labels=frames[(game,index)];q=QuerySession(c.catalogue)
            if index>0 and rng.random()<.6:
                prior=inputs.frame(dict(game=game,index=index-1));q.advance(prior,episode=game)
                prior_labels=frames.get((game,index-1),[])
                choices=sorted(relevant_requests(prior_labels,q.observation()),key=lambda r:(r.kind,r.target))
                if not choices:choices=[r for r in q.requests() if r.kind!='catalogue']
                for request in rng.sample(choices,min(3,len(choices))):
                    if request in q.requests():q.answer(request)
                memory_examples+=1
            q.advance(inputs.frame(dict(game=game,index=index)),episode=game);q.begin_decision()
            if family=='catalogue':
                menu=[req for r in labels if r['decision'].get('argument_symbol') and (req:=needed_request(r['decision'])) is not None]
                if menu and menu[0] in q.requests():q.answer(menu[0])
            for stage in range(3):
                obs=q.observation();positive=relevant_requests(labels,obs)
                cases[family].append((selector.tensors(obs),positive,family))
                origins.append(dict(game=game,index=index,completed_tick=q.frame['completed_tick'],family=family,
                    history=[dict(h) for h in obs['query_history']]))
                history={(h['kind'],h['target']) for h in obs['query_history'] if h['age_ticks']==0}
                choices=sorted([r for r in positive if (r.kind,r.target) not in history],key=lambda r:(r.kind,r.target))
                if not choices or q.used>=q.max_queries:break
                request=rng.choice(choices)
                if request in q.requests():q.answer(request)
        progress(phase='prepare_temporal_features',family=family,states=sum(map(len,cases.values())))
    torch.save(dict(cases=dict(cases),origins=origins,source_checkpoint=str(path),source_sha256=sha(path)),
               root/'TRAIN_ONLY_FEATURES.pt')
    optimizer=torch.optim.AdamW(selector.parameters(),lr=5e-4);families=sorted(cases)
    for step in range(1,4001):
        optimizer.zero_grad();value=0.
        for _ in range(4):
            t,p,f=rng.choice(cases[rng.choice(families)])
            loss,_=selector.relevance_loss_encoded(t,p,f);(loss/4).backward();value+=float(loss.detach())/4
        torch.nn.utils.clip_grad_norm_(selector.parameters(),2.);optimizer.step()
        if step%250==0:progress(phase='temporal_balanced_query_training',step=step,loss=value)
        if step in (1000,4000):
            pathout=root/f'selector_{step:06d}.pt'
            torch.save(dict(information=selector.state_dict(),optimizer=optimizer.state_dict(),source_checkpoint=str(path),source_sha256=sha(path)),pathout)
            cold=evaluate(selector,combat,inputs,quick,progress,query_only=True)
            sequential=evaluate(selector,combat,inputs,quick,progress,sequential=True,query_only=True)
            write_json(root/f'DIAGNOSTIC_{step:06d}.json',dict(cold=cold,sequential=sequential))
    write_json(root/'RESULT.json',dict(completed=True,checkpoint=str(pathout),sha256=sha(pathout),
        train_feature_states=sum(map(len,cases.values())),true_prior_frame_examples=memory_examples,steps=4000,
        cold=cold,sequential=sequential,source_checkpoint=str(path),source_sha256=sha(path),
        diagnostic_only=True,combat_trained=False,holdout_not_used_for_gradient=True))
    progress(phase='completed')

if __name__=='__main__':run()
