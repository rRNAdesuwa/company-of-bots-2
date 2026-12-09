"""Continue only the new scratch lineage, with repaired temporal query policy."""
import argparse,json,random,time,os
from collections import defaultdict,Counter
from pathlib import Path
import torch
from .compact import W,write_json,sha
from .train import Data,group
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_information_v4 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA,encode_inputs,verify_parameter_separation
from .train_information_v4 import acquire,exposed_label
from .evaluate_information_v8 import evaluate
from .actions import ARGUMENTS
from .query_input_v3 import QuerySession
from .query_curriculum_v5 import trajectory
from .learning_query_v2 import loss,masked_ce,pointer_index
from .policy import actor_mask
from .actions import OPS,DECODER
from .frame_loss_cache import FrameLossCache

def run(output,steps=0):
    torch.set_num_threads(2);rng=random.Random(202610206);torch.manual_seed(202610206)
    selector_root=W/'combat_rebuild/information_current_routing_v6'
    previous=W/'combat_rebuild/information_run_009'
    prior=json.loads((previous/'RESULT.json').read_bytes())
    assert prior['intentionally_stopped'] and not prior['completed']
    parent=Path(prior['prefix_checkpoint']['path']);assert sha(parent)==prior['prefix_checkpoint']['sha256']
    source=torch.load(parent,map_location='cpu',weights_only=False)
    assert source['from_scratch_initialization_in_lineage'] and source['combat_steps']==2800
    offset=source['combat_steps'];query=source
    original=json.loads((previous/'MANIFEST.json').read_bytes())
    assert source['manifest_sha256']==sha(previous/'MANIFEST.json')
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
    for g in so.param_groups:g['lr']=3e-4
    features=torch.load(selector_root/'TRAIN_ONLY_FEATURES.pt',map_location='cpu',weights_only=False)
    assert features['source_sha256']==__import__('json').loads((W/'combat_rebuild/information_run_006/MANIFEST.json').read_bytes())['current_rebuild_resume']['sha256']
    assert all(o['game'] not in original['holdout_games'] for o in features['origins'])
    train=[r for r in data.labels if r['game'] not in original['holdout_games']]
    valid=[r for r in data.labels if r['game'] in original['holdout_games']]
    groups=defaultdict(lambda:defaultdict(list));vg=defaultdict(list)
    for row in train:groups[row['decision']['opcode']][group(row['decision'])].append(row)
    for row in valid:vg[group(row['decision'])].append(row)
    opcode_counts=Counter(r['decision']['opcode'] for r in train)
    ops=sorted(groups);sampling_weights=[opcode_counts[op]**.5 for op in ops]
    argument_ops=[op for op in ops if op in ARGUMENTS]
    parameter_auxiliary=Counter()
    quick=[r for rows in vg.values() for r in random.Random(2026102001).sample(rows,min(3,len(rows)))]
    frame_groups=defaultdict(list)
    for row in train:frame_groups[(row['game'],row['index'])].append(row)
    game_order=sorted({key[0] for key in frame_groups});rng.shuffle(game_order)
    ordered=[key for game in game_order for key in sorted(frame_groups) if key[0]==game]
    if steps>0:ordered=ordered[:steps]
    steps=len(ordered)
    assert ordered==[tuple(key) for key in original["ordered_frames"]]
    prefix_command_count=sum(len(frame_groups[key]) for key in ordered[:offset])
    inverse_frequency_normalizer=sum(n**.5 for n in opcode_counts.values())/sum(opcode_counts.values())
    opcode_weights={op:1/(n**.5*inverse_frequency_normalizer) for op,n in opcode_counts.items()}
    root=Path(output);root.mkdir(exist_ok=False);started=time.time()
    manifest=dict(schema=SCHEMA,from_scratch=False,from_scratch_initialization_in_lineage=True,
        current_rebuild_resume=dict(combat_checkpoint=str(parent),sha256=sha(parent),
            selector_checkpoint=str(parent),selector_sha256=sha(parent)),
        old_prereset_weights_loaded=[],games=data.manifest,train_games=original['train_games'],holdout_games=original['holdout_games'],
        train_rows=len(train),validation_rows=len(valid),query_budget=3,query_memory=8,independent_models=True,
        all_parameters_trainable=True,training='Decision actor/opcode samples follow square-root empirical opcode frequencies; rare argument actions get a separate parameter-only auxiliary loss (weight0.25). Equal mixture of legal query curriculum and sampled autonomous queries, both with real earlier-frame history and stable acquired-menu actor identity. All modules remain trainable.',
        query_policy=dict(temperature=1.,seed=20261020,menu_memory_identity='original_actor',past_frame_memory=True),
        validation='Whole heldout game, fully autonomous queries/actor/opcode/argument/target. No teacher supplied.',
        source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},catalogue_sha256=source['catalogue_sha256'])
    manifest['opcode_counts']=dict(opcode_counts)
    manifest['decision_sampling_probabilities']={str(op):w/sum(sampling_weights) for op,w in zip(ops,sampling_weights)}
    manifest['parameter_auxiliary_weight']=.1
    manifest.pop('decision_sampling_probabilities',None)
    manifest['ordered_frames']=ordered
    manifest['complete_frame_pass']=len(ordered)==len(frame_groups)
    manifest['training']='One chronological pass per whole training game; all demonstrated commands in each frame; one differentiable encoder graph per information state; acquired-menu identity fixed; no training-game leakage into holdout.'
    manifest['attack_opcodes']=[43,47]
    manifest['resume_prefix_frames']=offset
    manifest['resume_prefix_commands']=prefix_command_count
    manifest['resumed_query_memory']='Empty at verified checkpoint boundary; no reconstructed or assumed past answers.'
    manifest['opcode_loss_weights']=opcode_weights
    manifest['training']='Continue all remaining chronological training frames from retained exact prefix checkpoint. Main full-action loss uses inverse-square-root opcode counts, normalized to mean weight one; no action branch frozen, removed or replaced. Rare parameter auxiliary retained.'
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
        sessions={}
        actor_only=Counter()
        for step,(game,index) in enumerate(ordered[offset:],offset+1):
            if (root/'STOP').exists():raise RuntimeError('explicit stop')
            so.zero_grad(set_to_none=True);co.zero_grad(set_to_none=True)
            for _ in range(2):
                family=rng.choice(sorted(features['cases']));t,p,f=rng.choice(features['cases'][family])
                qloss,_=selector.relevance_loss_encoded(t,p,f);(qloss/2).backward()
            frame=inputs.frame(dict(game=game,index=index))
            q=sessions.setdefault(game,QuerySession(c.catalogue))
            if q.frame is not None:
                assert q.frame['completed_tick']<=frame['completed_tick']
                temporal_contexts['real_prior_frame']+=1
            q.advance(frame,episode=game);q.begin_decision();acquire(selector,q)
            obs=q.observation();contexts['autonomous_temporal_queries']+=1
            x,px=encode_inputs(c,selector,obs,data.terrain[game])
            cache=FrameLossCache(combat,x,px)
            masks=torch.stack([actor_mask(x,op) for op in OPS])
            terms_list=[]
            labels=frame_groups[(game,index)]
            for row in labels:
                key=group(row['decision']);attempted[key]+=1
                if exposed_label(c,x,row['decision']):
                    total,terms=cache.loss(row['decision']);terms_list.append(opcode_weights[row['decision']['opcode']]*total)
                    admitted[key]+=1;heads.update(terms.keys());used.add((row['game'],row['ordinal']))
                else:
                    skips[key]+=1
                    # Actor supervision requires no undisclosed argument value.
                    actor=pointer_index(x,DECODER.actor_kind_for_opcode(row['decision']['opcode']),row['decision']['actor_id'])
                    if bool(masks.any(0)[actor]):
                        g,cs=cache.encoded
                        terms_list.append(opcode_weights[row['decision']['opcode']]*masked_ce(combat.actor_scores(g,cs),actor,masks.any(0)))
                        actor_only[key]+=1;heads['actor_only']+=1;used.add((row['game'],row['ordinal']))
            value=0.
            if terms_list:
                total=sum(terms_list)/len(terms_list);assert torch.isfinite(total)
                total.backward();value=float(total.detach())
            # Rare parameter supervision uses the same raw frame. Its query
            # curriculum is explicit; it never supplies the inference actor.
            auxiliary_groups=defaultdict(list)
            for row in labels:
                if row['decision']['opcode'] in ARGUMENTS:
                    auxiliary_groups[(DECODER.actor_kind_for_opcode(row['decision']['opcode']),row['decision']['actor_id'],row['decision']['opcode'])].append(row)
            for rows in auxiliary_groups.values():
                view=trajectory(rows[0],frame,c.catalogue)[-1][0]
                ax,ap=encode_inputs(c,selector,view,data.terrain[game]);aux_cache=FrameLossCache(combat,ax,ap)
                losses=[]
                for row in rows:
                    assert exposed_label(c,ax,row['decision'])
                    _,terms=aux_cache.loss(row['decision'])
                    losses.append(sum(v for name,v in terms.items() if name not in ('actor','opcode')))
                    parameter_auxiliary[group(row['decision'])]+=1
                    used.add((row['game'],row['ordinal']))
                    heads.update('parameter_auxiliary/'+n for n in terms if n not in ('actor','opcode'))
                (.1*sum(losses)/max(1,len(losses)*len(auxiliary_groups))).backward()
            for family,model in [('information',selector),('combat',combat)]:
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                for name,parameter in model.named_parameters():
                    if parameter.grad is not None and bool(parameter.grad.abs().sum()):gradients[family][name]+=1
            so.step();co.step()
            if step%200==0:save(f'checkpoint_{step:06d}.pt')
            if step%100==0:progress(phase='complete_chronological_frame_pass',step=step,total=steps,
                loss=value,seen_commands=prefix_command_count+sum(attempted.values()),admitted_suffix=sum(admitted.values()),
                actor_only=sum(actor_only.values()),excluded_by_missing_queries=sum(skips.values()),
                parameter_auxiliary=sum(parameter_auxiliary.values()))
            if step-offset in (500,1500):
                write_json(root/f'DIAGNOSTIC_{step:06d}.json',evaluate(selector,combat,inputs,quick,progress,sequential=True))
        cold=evaluate(selector,combat,inputs,valid,progress);sequential=evaluate(selector,combat,inputs,valid,progress,sequential=True)
        checkpoint=save('checkpoint.pt',partial=False)
        assert all(sha(p)==v for p,v in manifest['source_pins'].items())
        parameters={f:{n:dict(requires_grad=p.requires_grad,changed=not torch.equal(initial[f][n],p.detach()),nonzero_gradient_steps=gradients[f][n])
            for n,p in m.named_parameters()} for f,m in [('information',selector),('combat',combat)]}
        result=dict(completed=True,from_scratch=False,from_scratch_initialization_in_lineage=True,
            current_rebuild_resume=manifest['current_rebuild_resume'],old_prereset_weights_loaded=[],
            independent_models=True,combat_steps=steps,checkpoint=checkpoint,parameters=parameters,
            attempted_action_groups=attempted,admitted_action_groups=admitted,missing_query_action_groups=skips,
            query_context_sources=contexts,head_supervision=heads,actor_only_action_groups=actor_only,complete_frame_pass=manifest['complete_frame_pass'],seen_commands=prefix_command_count+sum(attempted.values()),resume_prefix_frames=offset,suffix_counts_only=True,parameter_auxiliary_groups=parameter_auxiliary,temporal_contexts=temporal_contexts,validation=dict(cold=cold,sequential=sequential),
            short_test_eligible=sequential['offline_short_test_eligible'],data_retained=True,combat_ability_proved=False,finished=time.time())
        write_json(root/'RESULT.json',result);progress(phase='completed',short_test_eligible=result['short_test_eligible'])
    finally:
        save('final_or_interrupted.pt')
        write_json(root/'ACTUALLY_USED_COMMANDS.json',dict(combat=sorted(used),data_retained=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=0)
    a=p.parse_args();run(a.output,a.steps)
