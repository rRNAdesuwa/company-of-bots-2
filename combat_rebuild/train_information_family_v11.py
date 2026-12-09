"""Mixed-game family-balanced joint supervision, with independent queries."""
import argparse,json,random,time,os
from collections import defaultdict,Counter
from pathlib import Path
import torch
from .compact import W,write_json,sha
from .train import Data,group
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_information_v5 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA,encode_inputs,verify_parameter_separation
from .train_information_v4 import acquire,exposed_label
from .evaluate_information_v8 import evaluate
from .actions import DECODER
from .query_input_v3 import QuerySession
from .query_curriculum_v5 import trajectory
from .learning_supervision_v5 import loss
from .information_selector_v7 import needed_request, relevant_requests
from .action_family_sampling_v1 import strata, batch
from .alignment import RELATION
from . import evaluate_information_v8 as evaluation
from .learning_query_v4 import predict as current_predict
evaluation.encode_inputs=encode_inputs
evaluation.predict=current_predict

def run(output,steps=600):
    torch.set_num_threads(2);rng=random.Random(202610206);torch.manual_seed(202610206)
    selector_root=W/'combat_rebuild/information_current_routing_v6'
    previous=W/'combat_rebuild/information_run_008'
    prior=json.loads((previous/'RESULT.json').read_bytes())
    assert prior['completed'] and prior['from_scratch_initialization_in_lineage'] and not prior['old_prereset_weights_loaded']
    parent=Path(prior['checkpoint']['path']);assert sha(parent)==prior['checkpoint']['sha256']
    source=torch.load(parent,map_location='cpu',weights_only=False)
    assert source['from_scratch_initialization_in_lineage'] and source['combat_steps']==600
    query=source
    original=json.loads((previous/'MANIFEST.json').read_bytes())
    assert all(sha(p)==v for p,v in original['source_pins'].items())
    c=EncoderContract();c.fields=Vocabulary(source['fields']);c.categories=Vocabulary(source['categories'])
    data=Data([g['compact'] for g in original['games']],c);inputs=Inputs(data,'cpu')
    selector=InformationSelector(source['symbols'],source['blueprints'])
    combat=CombatPolicy(c,source['width'])
    selector.load_state_dict(query['information']);combat.load_state_dict(source['combat'])
    selector.configure_sampling(temperature=1.,seed=20261020)
    for name,value in source['information'].items():
        if name.startswith('content_se.'):assert torch.equal(value,query['information'][name])
    verify_parameter_separation(selector,combat)
    co=torch.optim.AdamW(combat.parameters(),lr=5e-4,weight_decay=1e-5);co.load_state_dict(source['combat_optimizer'])
    so=torch.optim.AdamW(selector.parameters(),lr=3e-4);so.load_state_dict(query['information_optimizer'])
    for g in so.param_groups:g['lr']=1e-4
    for g in co.param_groups:g['lr']=2e-4
    features=torch.load(selector_root/'TRAIN_ONLY_FEATURES.pt',map_location='cpu',weights_only=False)
    assert features['source_sha256']==__import__('json').loads((W/'combat_rebuild/information_run_006/MANIFEST.json').read_bytes())['current_rebuild_resume']['sha256']
    assert all(o['game'] not in original['holdout_games'] for o in features['origins'])
    train=[r for r in data.labels if r['game'] not in original['holdout_games']]
    valid=[r for r in data.labels if r['game'] in original['holdout_games']]
    vg=defaultdict(list)
    for row in valid:vg[group(row['decision'])].append(row)
    opcode_counts=Counter(r['decision']['opcode'] for r in train)
    family_rows=strata(train);family_attempted=Counter();family_admitted=Counter();current_denied=Counter()
    batch_size=4
    parameter_auxiliary=Counter()
    quick=[r for rows in vg.values() for r in random.Random(2026102001).sample(rows,min(3,len(rows)))]
    root=Path(output);root.mkdir(exist_ok=False);started=time.time()
    manifest=dict(schema=SCHEMA,from_scratch=False,from_scratch_initialization_in_lineage=True,
        current_rebuild_resume=dict(combat_checkpoint=str(parent),sha256=sha(parent),
            selector_checkpoint=str(parent),selector_sha256=sha(parent)),
        old_prereset_weights_loaded=[],games=data.manifest,train_games=original['train_games'],holdout_games=original['holdout_games'],
        train_rows=len(train),validation_rows=len(valid),query_budget=3,query_memory=8,independent_models=True,
        all_parameters_trainable=True,
        query_policy=dict(temperature=1.,seed=20261020,menu_memory_identity='original_actor',past_frame_memory=True),
        validation='Whole heldout game, fully autonomous queries/actor/opcode/argument/target. No teacher supplied.',
        source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},catalogue_sha256=source['catalogue_sha256'])
    manifest['opcode_counts']=dict(opcode_counts)
    manifest['decision_family_weights']={name:1/len(family_rows) for name in family_rows}
    manifest['parameter_auxiliary_weight']=0.
    manifest['training']='Four real commands per step, rotating equal action-family strata and uniformly sampled training games within each opcode. Full joint actor/action/parameter loss; half real-query curriculum and half autonomous acquisition. No runtime action forcing.'
    manifest['family_counts']={name:sum(len(v) for v in ops.values()) for name,ops in family_rows.items()}
    manifest['family_batch_size']=batch_size
    manifest['query_relevance_auxiliary']='Generated necessary-information labels from each sampled training command; never expert query demonstrations or inference input.'
    manifest['development_holdout_reused']=True
    manifest['joint_supervision']='Current queried availability and typed target pointers match inference; capture uses public point identity even when an entity alias coexists.'
    manifest['real_gradient_preflight_sha256']=sha(W/'combat_rebuild/FAMILY_TRAINING_V11_PREFLIGHT.json')
    manifest['attack_opcodes']=[43,47]
    write_json(root/'MANIFEST.json',manifest)
    def progress(**v):
        v.update(pid=os.getpid(),started=started,updated=time.time(),data_retained=True)
        write_json(root/'PROGRESS.json',v);print(json.dumps(v),flush=True)
    temporal_contexts=Counter()
    initial={f:{n:p.detach().clone() for n,p in m.named_parameters()} for f,m in [('information',selector),('combat',combat)]}
    gradients={'information':Counter(),'combat':Counter()};used=set(map(tuple,source['combat_used']));attempted=Counter();admitted=Counter();skips=Counter();contexts=Counter();heads=Counter();step=0
    def save(name,partial=True):
        path=root/name;temporary=path.with_suffix('.tmp')
        state=dict(schema=SCHEMA,information=selector.state_dict(),combat=combat.state_dict(),
            information_optimizer=so.state_dict(),combat_optimizer=co.state_dict(),fields=c.fields.values,categories=c.categories.values,
            symbols=c.symbols,blueprints=selector.blueprints,width=64,selector_width=32,partial=partial,
            from_scratch=False,from_scratch_initialization_in_lineage=True,current_rebuild_resume=manifest['current_rebuild_resume'],
            catalogue_sha256=manifest['catalogue_sha256'],manifest_sha256=sha(root/'MANIFEST.json'),combat_steps=step,
            combat_used=sorted(used),parameter_gradient_steps=gradients)
        torch.save(state,temporary);loaded=torch.load(temporary,map_location='cpu',weights_only=False)
        assert all(torch.equal(v,loaded[f][n]) for f,m in [('information',selector),('combat',combat)] for n,v in m.state_dict().items())
        temporary.replace(path);receipt=dict(path=str(path),sha256=sha(path),reloaded_exact=True,partial=partial,combat_steps=step)
        write_json(root/'LATEST_CHECKPOINT.json',receipt);return receipt
    try:
        for step in range(1,steps+1):
            if (root/'STOP').exists():raise RuntimeError('explicit stop')
            so.zero_grad(set_to_none=True);co.zero_grad(set_to_none=True);value=0.
            for _ in range(2):
                family=rng.choice(sorted(features['cases']));t,p,f=rng.choice(features['cases'][family])
                qloss,_=selector.relevance_loss_encoded(t,p,f);(qloss/2).backward()
            for action_family,row in batch(family_rows,step,batch_size,rng):
                key=group(row['decision']);family_attempted[action_family]+=1
                frame=inputs.frame(row)
                base_query=QuerySession(c.catalogue);base_query.advance(frame,episode=row['game'])
                base_observation=base_query.observation();request=needed_request(row['decision'])
                direct_query_loss,_=selector.relevance_loss_encoded(selector.tensors(base_observation),relevant_requests([row],base_observation),None if request is None else request.kind)
                (.25*direct_query_loss/batch_size).backward()
                attempted[key]+=1
                previous=None
                if row['index']>0:
                    previous=inputs.frame(dict(game=row['game'],index=row['index']-1))
                    assert previous['completed_tick']<=frame['completed_tick']
                    temporal_contexts['real_prior_frame']+=1
                if rng.random()<.5:
                    obs=trajectory(row,frame,c.catalogue,previous=previous)[-1][0];contexts['generated_legal_query_curriculum']+=1
                else:
                    q=QuerySession(c.catalogue)
                    if previous is not None:
                        q.advance(previous,episode=row['game']);acquire(selector,q)
                    q.advance(frame,episode=row['game']);q.begin_decision();acquire(selector,q)
                    obs=q.observation();contexts['autonomous_queries']+=1
                x,px=encode_inputs(c,selector,obs,data.terrain[row['game']])
                if not exposed_label(c,x,row['decision']):skips[key]+=1;continue
                decision=row['decision'];actor_kind=DECODER.actor_kind_for_opcode(decision['opcode'])
                actor_subject=f"{actor_kind}:{decision['actor_id']}"
                state=x['_current_option_states'].get((actor_subject,RELATION.get(decision['opcode']),decision.get('argument_symbol')),{})
                if state.get('available') is False:current_denied[key]+=1;continue
                total,terms=loss(combat,x,px,decision);assert torch.isfinite(total);(total/batch_size).backward()
                value+=float(total.detach())/batch_size;admitted[key]+=1;family_admitted[action_family]+=1;heads.update(terms.keys());used.add((row['game'],row['ordinal']))
            for f,m in [('information',selector),('combat',combat)]:
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                for n,p in m.named_parameters():
                    if p.grad is not None and bool(p.grad.abs().sum()):gradients[f][n]+=1
            so.step();co.step()
            if step%100==0:save(f'checkpoint_{step:06d}.pt')
            if step==1 or step%50==0:progress(phase='all_action_and_temporal_query_training',step=step,total=steps,loss=value,
                contexts=contexts,admitted=sum(admitted.values()),excluded_by_missing_queries=sum(skips.values()),excluded_current_unavailable=sum(current_denied.values()),family_admitted=family_admitted)
            if step in (150,300,450):write_json(root/f'DIAGNOSTIC_{step:06d}.json',evaluate(selector,combat,inputs,quick,progress,sequential=True))
        cold=evaluate(selector,combat,inputs,valid,progress);sequential=evaluate(selector,combat,inputs,valid,progress,sequential=True)
        checkpoint=save('checkpoint.pt',partial=False)
        assert all(sha(p)==v for p,v in manifest['source_pins'].items())
        parameters={f:{n:dict(requires_grad=p.requires_grad,changed=not torch.equal(initial[f][n],p.detach()),nonzero_gradient_steps=gradients[f][n])
            for n,p in m.named_parameters()} for f,m in [('information',selector),('combat',combat)]}
        result=dict(completed=True,from_scratch=False,from_scratch_initialization_in_lineage=True,
            current_rebuild_resume=manifest['current_rebuild_resume'],old_prereset_weights_loaded=[],
            independent_models=True,combat_steps=steps,checkpoint=checkpoint,parameters=parameters,
            attempted_action_groups=attempted,admitted_action_groups=admitted,missing_query_action_groups=skips,
            query_context_sources=contexts,head_supervision=heads,parameter_auxiliary_groups=parameter_auxiliary,temporal_contexts=temporal_contexts,family_attempted=family_attempted,family_admitted=family_admitted,excluded_current_unavailable=current_denied,validation=dict(cold=cold,sequential=sequential),
            short_test_eligible=sequential['offline_short_test_eligible'],data_retained=True,combat_ability_proved=False,finished=time.time())
        write_json(root/'RESULT.json',result);progress(phase='completed',short_test_eligible=result['short_test_eligible'])
    finally:
        save('final_or_interrupted.pt')
        write_json(root/'ACTUALLY_USED_COMMANDS.json',dict(combat=sorted(used),data_retained=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=600)
    a=p.parse_args();run(a.output,a.steps)
