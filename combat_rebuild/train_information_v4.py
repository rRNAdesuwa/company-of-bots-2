"""Scratch two-model learning with grouped real-command query relevance.

Independent optimizers; learned-query combat inputs, whole-game holdout, and
sequential query memory. No actor/action answer is provided at inference.
"""
import argparse,json,os,random,time
from pathlib import Path
from collections import Counter,defaultdict,OrderedDict
import numpy as np
import torch
from .compact import W,write_json,sha
from .train import Data,group,coverage,core_gaps
from .information_training_io_v2 import Inputs
from .query_input_v2 import QuerySession
from .query_curriculum_v4 import trajectory
from .information_selector_v2 import InformationSelector,needed_request,relevant_requests
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA,encode_inputs,verify_parameter_separation
from .learning_query_v2 import loss,predict,pointer_index
from .policy import actor_mask
from .policy_query_v3 import argument_mask
from .actions import DECODER

def acquire(selector,q):
    used=[]
    for _ in range(q.max_queries):
        request,trace=selector.choose(q.observation())
        if request is None:break
        answer=q.answer(request);used.append((request,answer,trace))
    return used

def exposed_label(contract,x,decision):
    op=decision['opcode'];actor=pointer_index(x,DECODER.actor_kind_for_opcode(op),decision['actor_id'])
    if not bool(actor_mask(x,op)[actor]):return False
    symbol=decision.get('argument_symbol')
    if symbol:
        mask=argument_mask(contract,x,op,actor)
        if mask is not None and not bool(mask[contract.symbol_index[symbol]]):return False
    return True

@torch.no_grad()
def evaluate(selector,combat,inputs,rows,progress,*,sequential=False,query_only=False):
    selector.eval();combat.eval();frames=defaultdict(list)
    for r in rows:frames[(r['game'],r['index'])].append(r)
    queries=Counter();repeat=0;needs=Counter();hits=Counter();available=Counter();totals=Counter()
    by_op=defaultdict(Counter);predictions=Counter();examples=[];sessions={}
    for n,((game,index),labels) in enumerate(sorted(frames.items())):
        row=dict(game=game,index=index)
        q=sessions.setdefault(game,QuerySession(inputs.data.contract.catalogue)) if sequential else QuerySession(inputs.data.contract.catalogue)
        q.advance(inputs.frame(row),episode=game);q.begin_decision()
        calls=acquire(selector,q)
        for request,response,_ in calls:
            queries[request.kind]+=1;repeat+=int(response['repeated_unchanged'])
        obs=q.observation();memory={(h['kind'],h['target']) for h in obs['query_history']}
        required={request for r in labels if (request:=needed_request(r['decision'])) is not None}
        for request in required:
            needs[request.kind]+=1;hits[request.kind]+=int((request.kind,request.target) in memory)
        if not query_only:
            x,px=encode_inputs(inputs.data.contract,selector,obs,inputs.data.terrain[game],inputs.device)
            d,_=predict(combat,x,px,owner=inputs.data.readers[game].start['binding']['observer'])
            if d is not None:predictions[str(d['opcode'])]+=1
            for r in labels:
                real=r['decision'];op=str(real['opcode']);c=by_op[op];c['n']+=1
                admitted=exposed_label(inputs.data.contract,x,real);c['exposed_argument_and_actor']+=int(admitted)
                available[str(real['opcode'])]+=int(admitted)
                if d is None:continue
                ok=d['opcode']==real['opcode'];c['opcode_correct']+=int(ok)
                ok=ok and d['actor_id']==real['actor_id'];c['actor_opcode_correct']+=int(ok)
                ok=ok and d.get('argument_symbol')==real.get('argument_symbol');c['argument_correct']+=int(ok)
                ok=ok and d['target_kind']==real['target_kind']
                if ok and real['target_kind']=='position':ok=np.linalg.norm(np.array(d['position'])[::2]-np.array(real['position'])[::2])<=12.
                elif ok and real['target_kind'] in ('entity','squad'):ok=d.get('target_id')==real.get('target_id')
                c['joint_correct']+=int(ok)
            if len(examples)<16:examples.append(dict(game=game,index=index,queries=[r.__dict__ for r,_,_ in calls],prediction=d))
        if n%50==0:progress(phase='query_only_validation' if query_only else 'independent_free_validation',frames=n,total=len(frames),sequential=sequential)
    macro=sum(c['opcode_correct']/c['n'] for c in by_op.values())/max(1,len(by_op))
    families={name:sum(by_op[str(o)]['argument_correct'] for o in ops) for name,ops in
              dict(production=[3],construction=[79],skills=[13,48],research=[15,45],attack=[43,47,52]).items()}
    dominance=max(predictions.values(),default=0)/max(1,len(frames))
    result=dict(rows=len(rows),unique_frames=len(frames),sequential_memory=sequential,query_only=query_only,
        query_counts=queries,repeated_unchanged_responses=repeat,required_query_pairs=needs,queried_required_pairs=hits,
        required_pair_recall={k:hits[k]/v for k,v in needs.items()},per_opcode=dict(by_op),predicted_opcodes_per_frame=predictions,
        macro_opcode_recall=macro,correct_actor_argument_families=families,max_single_opcode_fraction=dominance,
        offline_short_test_eligible=bool(not query_only and macro>=.15 and dominance<.9 and all(families.values())),
        combat_ability_proved=False,examples=examples,expected_action_in_inference=False,
        limitation='Generated query-relevance recall is not expert-query accuracy; memory may contain aged values, not current availability.')
    selector.train();combat.train();return result

def run(output,selector_steps=1200,combat_steps=1200):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.time()
    seed=2026102001;rng=random.Random(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    def progress(**p):
        value=dict(p,pid=os.getpid(),started=started,updated=time.time(),data_retained=True)
        write_json(output/'PROGRESS.json',value);print(json.dumps(value),flush=True)
    old=json.loads((W/'combat_rebuild/query_run_005/training/MANIFEST.json').read_bytes())
    c=EncoderContract()
    # Strings copied from a saved vocabulary only. Neither model receives a
    # previous network tensor or optimizer state.
    prior=json.loads((W/'combat_rebuild/query_run_005/training/RESULT.json').read_bytes())
    assert sha(prior['checkpoint']['path'])==prior['checkpoint']['sha256']
    strings=torch.load(prior['checkpoint']['path'],map_location='cpu',weights_only=False)
    c.fields=Vocabulary(strings['fields']);c.categories=Vocabulary(strings['categories']);del strings
    data=Data([g['compact'] for g in old['games']],c);holdout=set(old['holdout_games']);inputs=Inputs(data,'cpu')
    train=[r for r in data.labels if r['game'] not in holdout];valid=[r for r in data.labels if r['game'] in holdout]
    assert not core_gaps(train),core_gaps(train)
    frames=defaultdict(list);query_groups=defaultdict(set);action_groups=defaultdict(lambda:defaultdict(list));vg=defaultdict(list)
    for r in train:
        key=(r['game'],r['index']);frames[key].append(r)
        request=needed_request(r['decision'])
        if request is not None:query_groups[request.kind].add(key)
        else:query_groups['basic_sufficient_auxiliary'].add(key)
        if r['decision'].get('argument_symbol'):query_groups['catalogue'].add(key)
        action_groups[r['decision']['opcode']][group(r['decision'])].append(r)
    for r in valid:vg[group(r['decision'])].append(r)
    # The existing vocabulary was already fitted on this identical training
    # split, provider and curriculum. Reusing its strings does not load weights.
    old_manifest=json.loads((W/'combat_rebuild/query_run_005/training/MANIFEST.json').read_bytes())
    for name in ('query_input_v2.py','query_curriculum_v4.py','policy_query_v3.py','policy_query_v2.py'):
        path=Path(__file__).with_name(name);assert sha(path)==old_manifest['source_pins'][str(path)]
    progress(phase='verified_vocabulary_reused_without_network_weights')
    device='cpu';inputs.device=device # Small models; bounded host usage instead of GPU reservation
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.25)
    selector=InformationSelector(c.symbols,sorted(c.catalogue.data['entries'])).to(device);combat=CombatPolicy(c,64).to(device)
    verify_parameter_separation(selector,combat)
    initial={family:{n:p.detach().cpu().clone() for n,p in model.named_parameters()} for family,model in [('information',selector),('combat',combat)]}
    so=torch.optim.AdamW(selector.parameters(),lr=8e-4,weight_decay=1e-5);co=torch.optim.AdamW(combat.parameters(),lr=5e-4,weight_decay=1e-5)
    manifest=dict(schema=SCHEMA,from_scratch=True,old_weights_loaded=[],train_entry=Path(__file__).name,
        games=data.manifest,train_games=old['train_games'],holdout_games=old['holdout_games'],train_rows=len(train),validation_rows=len(valid),
        train_coverage=coverage(train),seed=seed,query_budget=3,query_memory=8,independent_models=True,shared_parameters=False,
        information_training='Hierarchical kind then target; family-balanced generated query requirements. Basic move/stop are not automatically unit-detail targets. Not observed expert query intent.',
        combat_training='Legal generated-query curriculum bootstraps all heads, then scheduled handoff to autonomous queries. No teacher actor, opcode or argument supplied at free inference.',
        gate_training='Combat loss trains separate information SE head; query ranking is trained by relevance loss.',
        query_objective='hierarchical cross entropy; other compatible positives ignored rather than negative; learned STOP',all_parameters_trainable=True,frame_cache_limit=1,query_feature_cache_limit=256,device=device,
        source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},catalogue_sha256=sha(W/'combat_rebuild/PUBLIC_ARMY_CATALOGUE.json'))
    write_json(output/'MANIFEST.json',manifest)
    quick=[r for rs in vg.values() for r in random.Random(seed).sample(rs,min(3,len(rs)))]
    write_json(output/'BASELINE.json',evaluate(selector,combat,inputs,quick,progress,query_only=True))
    kinds=sorted(query_groups);query_groups={k:sorted(v) for k,v in query_groups.items()};used=set();combat_used=set();heads=Counter();gradients={'information':Counter(),'combat':Counter()}
    bootstrap_counts=Counter();query_examples=Counter();attempted=Counter();admitted=Counter();skipped=Counter();sstep=cstep=0
    def periodic_checkpoint(phase):
        name=f'progress_{phase}_{sstep:06d}_{cstep:06d}.pt';target=output/name
        temporary=target.with_suffix('.tmp')
        state=dict(schema=SCHEMA,information=selector.state_dict(),combat=combat.state_dict(),
            information_optimizer=so.state_dict(),combat_optimizer=co.state_dict(),
            selector_steps=sstep,combat_steps=cstep,fields=c.fields.values,categories=c.categories.values,
            symbols=c.symbols,blueprints=selector.blueprints,width=64,selector_width=32,
            manifest_sha256=sha(output/'MANIFEST.json'),from_scratch=True,old_weights_loaded=[],
            catalogue_sha256=manifest['catalogue_sha256'],partial=True,not_deployment_qualified=True,
            used=sorted(used),combat_used=sorted(combat_used),python_rng=rng.getstate(),torch_rng=torch.get_rng_state())
        torch.save(state,temporary);restored=torch.load(temporary,map_location='cpu',weights_only=False)
        assert all(torch.equal(v.detach().cpu(),restored[family][k]) for family,m in [('information',selector),('combat',combat)] for k,v in m.state_dict().items())
        temporary.replace(target)
        write_json(output/'LATEST_PARTIAL_CHECKPOINT.json',dict(path=str(target),sha256=sha(target),reloaded_exact=True,
            selector_steps=sstep,combat_steps=cstep,partial=True,not_deployment_qualified=True))

    query_cache=OrderedDict()
    def qexample():
        kind=rng.choice(kinds);game,index=rng.choice(query_groups[kind]);labels=frames[(game,index)]
        relevant=sorted({req for r in labels if (req:=needed_request(r['decision'])) is not None},key=lambda r:(r.kind,r.target))
        initial=[]
        if kind=='catalogue':
            choices=[req for r in labels if r['decision'].get('argument_symbol') and (req:=needed_request(r['decision'])) is not None]
            if choices:initial=[rng.choice(choices)]
        elif relevant:
            initial=rng.sample(relevant,rng.randrange(min(2,len(relevant))+1))
        key=(game,index,tuple(initial))
        if key not in query_cache:
            q=QuerySession(c.catalogue);q.advance(inputs.frame(dict(game=game,index=index)),episode=game)
            for request in initial:
                if request in q.requests():q.answer(request)
            obs=q.observation();query_cache[key]=(selector.tensors(obs),relevant_requests(labels,obs))
            while len(query_cache)>256:query_cache.popitem(last=False)
        query_cache.move_to_end(key)
        for r in labels:used.add((r['game'],r['ordinal']))
        return (*query_cache[key],kind)
    def note_grads():
        for family,model in [('information',selector),('combat',combat)]:
            for name,p in model.named_parameters():
                if p.grad is not None and bool(p.grad.abs().sum()):gradients[family][name]+=1
    try:
        for step in range(1,selector_steps+1):
            assert not (output/'STOP').exists(),'explicit stop';so.zero_grad(set_to_none=True)
            value=0.
            for _ in range(4):
                features,positive,focus=qexample();total,counts=selector.relevance_loss_encoded(features,positive,focus)
                assert torch.isfinite(total);(total/4).backward();value+=float(total.detach())/4;query_examples.update(counts)
            torch.nn.utils.clip_grad_norm_(selector.parameters(),2.);note_grads();so.step();sstep=step
            if step%100==0:periodic_checkpoint('selector')
            if step in (100,300):write_json(output/f'QUERY_EARLY_{step:06d}.json',evaluate(selector,combat,inputs,quick,progress,query_only=True))
            if step%25==0:progress(phase='independent_query_pretraining',step=step,total=selector_steps,loss=value)
        write_json(output/'QUERY_DIAGNOSTIC_COLD.json',evaluate(selector,combat,inputs,quick,progress,query_only=True))
        write_json(output/'QUERY_DIAGNOSTIC_SEQUENTIAL.json',evaluate(selector,combat,inputs,quick,progress,sequential=True,query_only=True))
        ops=sorted(action_groups)
        for step in range(1,combat_steps+1):
            assert not (output/'STOP').exists(),'explicit stop';so.zero_grad(set_to_none=True);co.zero_grad(set_to_none=True)
            value=0.
            features,positive,focus=qexample();qt,counts=selector.relevance_loss_encoded(features,positive,focus);qt.backward();query_examples.update(counts)
            for _ in range(2):
                op=rng.choice(ops);row=rng.choice(action_groups[op][rng.choice(sorted(action_groups[op]))]);d=row['decision'];key=group(d)
                attempted[key]+=1
                curriculum_probability=max(0.,min(1.,2.-step/(combat_steps*.25)))
                if rng.random()<curriculum_probability:
                    observation=trajectory(row,inputs.frame(row),c.catalogue)[-1][0]
                    bootstrap_counts['generated_legal_query_curriculum']+=1
                else:
                    q=QuerySession(c.catalogue);q.advance(inputs.frame(row),episode=row['game']);acquire(selector,q)
                    observation=q.observation();bootstrap_counts['autonomous_queries']+=1
                x,px=encode_inputs(c,selector,observation,data.terrain[row['game']],device)
                if not exposed_label(c,x,d):skipped[key]+=1;continue
                total,terms=loss(combat,x,px,d);assert torch.isfinite(total);(total/2).backward();value+=float(total.detach())/2
                admitted[key]+=1;heads.update(terms.keys());combat_used.add((row['game'],row['ordinal']))
            for model in (selector,combat):torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            note_grads();so.step();co.step();cstep=step
            if step%100==0:periodic_checkpoint('combat')
            if step%25==0:progress(phase='selected_input_combat_and_se_training',step=step,total=combat_steps,loss=value,
                                 attempted=sum(attempted.values()),admitted=sum(admitted.values()),excluded_by_missing_queries=sum(skipped.values()),query_context_sources=dict(bootstrap_counts))
            if step in (combat_steps//4,combat_steps//2):write_json(output/f'COMBAT_DIAGNOSTIC_{step:06d}.json',evaluate(selector,combat,inputs,quick,progress,sequential=True))
        cold=evaluate(selector,combat,inputs,valid,progress);sequential=evaluate(selector,combat,inputs,valid,progress,sequential=True)
        write_json(output/'VALIDATION_COLD.json',cold);write_json(output/'VALIDATION_SEQUENTIAL.json',sequential)
        checkpoint=output/'checkpoint.pt'
        state=dict(schema=SCHEMA,information=selector.state_dict(),combat=combat.state_dict(),information_optimizer=so.state_dict(),combat_optimizer=co.state_dict(),
                   fields=c.fields.values,categories=c.categories.values,symbols=c.symbols,blueprints=selector.blueprints,width=64,selector_width=32,
                   from_scratch=True,old_weights_loaded=[],manifest_sha256=sha(output/'MANIFEST.json'),catalogue_sha256=manifest['catalogue_sha256'])
        torch.save(state,checkpoint);saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert all(torch.equal(v.detach().cpu(),saved[family][k]) for family,m in [('information',selector),('combat',combat)] for k,v in m.state_dict().items())
        assert all(sha(p)==h for p,h in manifest['source_pins'].items())
        audit={family:{n:dict(requires_grad=p.requires_grad,changed=not torch.equal(initial[family][n],p.detach().cpu()),nonzero_gradient_steps=gradients[family][n]) for n,p in m.named_parameters()} for family,m in [('information',selector),('combat',combat)]}
        result=dict(completed=True,from_scratch=True,old_weights_loaded=[],independent_models=True,selector_steps=sstep,combat_steps=cstep,
                    checkpoint=dict(path=str(checkpoint),sha256=sha(checkpoint),reloaded_exact=True),parameters=audit,
                    attempted_action_groups=attempted,admitted_action_groups=admitted,missing_query_action_groups=skipped,
                    head_supervision={k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in heads.items()},query_positive_examples=query_examples,
                    validation=dict(cold=cold,sequential=sequential),short_test_eligible=sequential['offline_short_test_eligible'],
                    query_context_sources=dict(bootstrap_counts),data_retained=True,combat_ability_proved=False,finished=time.time())
        write_json(output/'RESULT.json',result);progress(phase='completed',short_test_eligible=result['short_test_eligible'])
    finally:
        if sstep or cstep:periodic_checkpoint('final_or_interrupted')
        write_json(output/'ACTUALLY_USED_COMMAND_ROLES.json',dict(query_auxiliary=sorted(used),combat=sorted(combat_used)))
        if cstep<combat_steps:write_json(output/'INTERRUPTED.json',dict(completed=False,selector_steps=sstep,combat_steps=cstep,data_retained=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--selector-steps',type=int,default=1200);p.add_argument('--combat-steps',type=int,default=1200)
    a=p.parse_args();run(a.output,a.selector_steps,a.combat_steps)
