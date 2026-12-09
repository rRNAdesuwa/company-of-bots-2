"""Fresh sparse combat + independent query training on a frozen legal dataset."""
import argparse,json,random,time,os
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import torch
from .compact import W,write_json,sha
from .train import Data,core_gaps,coverage,group
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector,needed_request,relevant_requests
from .policy_moe_v1 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA,encode_inputs,verify_parameter_separation
from .sparse_experts_v1 import MoEConfig,clear_routing_losses,routing_loss,architecture_report,ObservationExperts
from .moe_sampling_v1 import FamilySampler
from .train_information_v4 import acquire,exposed_label
from .query_input_v3 import QuerySession
from .query_curriculum_v5 import trajectory
from .learning_supervision_v5 import loss
from .alignment import RELATION
from .actions import DECODER
from . import evaluate_information_v8 as evaluation
from .learning_query_v4 import predict


def run(inventory,output,steps=6000,device='cpu'):
    root=Path(output);root.mkdir(exist_ok=False);started=time.time()
    torch.set_num_threads(2);torch.manual_seed(20261026);rng=random.Random(20261026)
    def progress(**v):
        v.update(pid=os.getpid(),started=started,updated=time.time(),data_deleted=False)
        write_json(root/'PROGRESS.json',v);print(json.dumps(v),flush=True)
    audit=json.loads(Path(inventory).read_bytes());games=[g for g in audit['games'] if g['passed_current_loader_record_checks']]
    keys=sorted(g['whole_game_split_key'] for g in games);assert len(set(keys))==len(keys)>=10
    shuffled=keys.copy();rng.shuffle(shuffled)
    holdout={g['whole_game_split_key'] for g in games if g['existing_holdout']}
    holdout.update(shuffled[:max(1,len(keys)//10)])
    contract=EncoderContract()
    # Preserve a known feature dictionary only. No previous network or optimizer
    # tensor is ever assigned to either newly initialized model.
    old=W/'combat_rebuild/query_run_005/training/RESULT.json';vocabulary=json.loads(old.read_bytes())['checkpoint']
    assert sha(vocabulary['path'])==vocabulary['sha256']
    strings=torch.load(vocabulary['path'],map_location='cpu',weights_only=False)
    contract.fields=Vocabulary(strings['fields']);contract.categories=Vocabulary(strings['categories']);del strings
    progress(phase='loading_verified_game_labels',games=len(games))
    data=Data([g['compact'] for g in games],contract);inputs=Inputs(data,device)
    train=[r for r in data.labels if r['game'] not in holdout];valid=[r for r in data.labels if r['game'] in holdout]
    assert not core_gaps(train),core_gaps(train)
    sampler=FamilySampler(train);by_game=defaultdict(list)
    for row in train:by_game[row['game']].append(row)
    fit=[rows[0] for rows in by_game.values()]
    fit.extend(row for step in range(1,257) for _,row in sampler.batch(step,4,rng))
    fitted=set()
    for row in fit:
        key=(row['game'],row['index'])
        if key in fitted:continue
        contract.fit_facts(inputs.frame(row)['facts']);fitted.add(key)
        if len(fitted)%25==0:progress(phase='extending_vocabulary_from_training_only',frames=len(fitted),planned_max=len(fit))
    config=MoEConfig(experts=8,top_k=2,hidden=1024,layers=2,routing='observation')
    selector=InformationSelector(contract.symbols,sorted(contract.catalogue.data['entries']),content_width=128).to(device)
    combat=CombatPolicy(contract,128,moe=config).to(device)
    selector.configure_sampling(temperature=1.,seed=20261026)
    verify_parameter_separation(selector,combat)
    co=torch.optim.AdamW(combat.parameters(),lr=3e-4,weight_decay=1e-5)
    so=torch.optim.AdamW(selector.parameters(),lr=3e-4,weight_decay=1e-5)
    initial={f:{n:p.detach().cpu().clone() for n,p in m.named_parameters()} for f,m in [('information',selector),('combat',combat)]}
    manifest=dict(schema=SCHEMA,from_scratch=True,from_scratch_initialization_in_lineage=True,
        old_prereset_weights_loaded=[],old_weights_loaded=[],all_parameters_trainable=True,
        independent_models=True,games=data.manifest,train_games=sorted(set(keys)-holdout),holdout_games=sorted(holdout),
        train_rows=len(train),validation_rows=len(valid),train_coverage=coverage(train),core_coverage_gaps=[],
        architecture=architecture_report(combat),moe=asdict(config),width=128,selector_width=32,
        vocabulary_only_source=vocabulary,vocabulary_extension_training_frames=len(fitted),
        query_budget=3,query_memory=8,query_policy=dict(temperature=1.,seed=20261026),
        device=device,steps=steps,batch_size=4,inventory_sha256=sha(inventory),
        source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
        catalogue_sha256=sha(W/'combat_rebuild/PUBLIC_ARMY_CATALOGUE.json'))
    write_json(root/'MANIFEST.json',manifest)
    grads={'information':Counter(),'combat':Counter()};heads=Counter();admitted=Counter();skips=Counter();used=set();query_used=set();routing=Counter()
    def checkpoint(step,partial):
        path=root/('partial.pt' if partial else 'checkpoint.pt');tmp=path.with_suffix('.tmp')
        state=dict(schema=SCHEMA,information=selector.state_dict(),combat=combat.state_dict(),information_optimizer=so.state_dict(),combat_optimizer=co.state_dict(),
            fields=contract.fields.values,categories=contract.categories.values,symbols=contract.symbols,blueprints=selector.blueprints,
            width=128,selector_width=32,moe=asdict(config),from_scratch=True,from_scratch_initialization_in_lineage=True,
            partial=partial,combat_steps=step,catalogue_sha256=manifest['catalogue_sha256'],manifest_sha256=sha(root/'MANIFEST.json'),combat_used=sorted(used),query_used=sorted(query_used))
        torch.save(state,tmp);loaded=torch.load(tmp,map_location=device,weights_only=False)
        assert all(torch.equal(v,loaded[f][n]) for f,m in [('information',selector),('combat',combat)] for n,v in m.state_dict().items())
        tmp.replace(path);r=dict(path=str(path),sha256=sha(path),reloaded_exact=True,partial=partial,combat_steps=step)
        write_json(root/'LATEST_CHECKPOINT.json',r);return r
    step=0
    try:
        for step in range(1,steps+1):
            if (root/'STOP').exists():raise RuntimeError('explicit training stop')
            so.zero_grad(set_to_none=True);co.zero_grad(set_to_none=True);total_value=0.
            for family,row in sampler.batch(step,4,rng):
                frame=inputs.frame(row);q=QuerySession(contract.catalogue);q.advance(frame,episode=row['game'])
                base=q.observation();req=needed_request(row['decision'])
                qloss,_=selector.relevance_loss_encoded(selector.tensors(base),relevant_requests([row],base),req.kind if req else None)
                (qloss/4).backward();query_used.add((row['game'],row['ordinal']))
                curriculum=max(.2,.9-.7*step/max(1,steps*.7))
                if req is None:obs=base
                elif rng.random()<curriculum:obs=trajectory(row,frame,contract.catalogue)[-1][0]
                else:acquire(selector,q);obs=q.observation()
                x,px=encode_inputs(contract,selector,obs,data.terrain[row['game']],device)
                if not exposed_label(contract,x,row['decision']):skips[family]+=1;continue
                decision=row['decision'];kind=DECODER.actor_kind_for_opcode(decision['opcode'])
                status=x['_current_option_states'].get((f"{kind}:{decision['actor_id']}",RELATION.get(decision['opcode']),decision.get('argument_symbol')), {})
                if status.get('available') is False:skips[family+':currently_unavailable']+=1;continue
                clear_routing_losses(combat)
                task,terms=loss(combat,x,px,decision);aux=routing_loss(combat);joint=(task+aux)/4
                assert torch.isfinite(joint);joint.backward();total_value+=float(joint.detach())
                for index,module in enumerate(m for m in combat.modules() if isinstance(m,ObservationExperts)):
                    if module.last_counts is not None:
                        for expert,count in enumerate(module.last_counts.tolist()):routing[f'{index}:{expert}']+=count
                clear_routing_losses(combat);heads.update(terms.keys());admitted[family]+=1;used.add((row['game'],row['ordinal']))
            for f,m in [('information',selector),('combat',combat)]:
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
                for name,p in m.named_parameters():
                    if p.grad is not None and bool(p.grad.abs().sum()):grads[f][name]+=1
            so.step();co.step()
            if step%250==0:checkpoint(step,True)
            if step==1 or step%25==0:progress(phase='joint_moe_training',step=step,total=steps,loss=total_value,admitted=admitted,query_exclusions=skips,expert_assignments=routing)
        evaluation.encode_inputs=encode_inputs;evaluation.predict=predict
        by_family=defaultdict(list)
        for row in valid:by_family[group(row['decision'])].append(row)
        # Evaluation budget is explicit; game split remains untouched. Final
        # acceptance is ten actual games, never this subsample of imitation.
        validation=[r for rows in by_family.values() for r in rng.sample(rows,min(16,len(rows)))]
        metrics=evaluation.evaluate(selector,combat,inputs,validation,progress,sequential=True)
        saved=checkpoint(step,False)
        parameters={f:{n:dict(requires_grad=p.requires_grad,changed=not torch.equal(initial[f][n],p.detach().cpu()),nonzero_gradient_steps=grads[f][n]) for n,p in m.named_parameters()} for f,m in [('information',selector),('combat',combat)]}
        assert all(sha(p)==h for p,h in manifest['source_pins'].items())
        result=dict(completed=True,from_scratch=True,from_scratch_initialization_in_lineage=True,old_prereset_weights_loaded=[],
            independent_models=True,checkpoint=saved,steps=steps,parameters=parameters,head_terms=dict(heads),family_admitted=dict(admitted),
            used_training_games=sorted({g for g,_ in used|query_used}),used_action_samples=len(used),used_query_samples=len(query_used),
            expert_assignments=dict(routing),validation=metrics,validation_subsampled=True,validation_rows=len(validation),
            short_test_eligible=metrics['offline_short_test_eligible'],combat_ability_proved=False,data_deleted=False,finished=time.time())
        write_json(root/'RESULT.json',result);progress(phase='completed',checkpoint=saved,short_test_eligible=result['short_test_eligible'])
    except BaseException as error:
        write_json(root/'FAILURE.json',dict(at=time.time(),step=step,error=repr(error),data_deleted=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=6000);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    run(a.inventory,a.output,a.steps,a.device)
