"""Continue this corrected scratch lineage with explicit current numeric inputs.

The previous checkpoint supplies vocabulary strings only, never tensors or
optimizer state. A collapsed action distribution fails offline deployment.
No training artifact authorizes deletion of demonstrations.
"""
import argparse,json,os,random,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from .compact import W,write_json,sha
from .train import core_gaps,coverage,group
from .training_cache_v2 import CachedData as Data
from .policy_v4 import CombatPolicy,EncoderContract,Vocabulary,SCHEMA
from .learning_v3 import loss,predict,target_kind_mask,pointer_index
from .actions import OPS,DECODER


@torch.no_grad()
def evaluate(model,data,rows,public,device,progress,full):
    model.eval();by_op=defaultdict(Counter);by_group=defaultdict(Counter);predicted=Counter();position=[];scheduler=Counter()
    valid_actors=defaultdict(set)
    for r in data.labels:
        valid_actors[(r['game'],r['index'])].add((DECODER.actor_kind_for_opcode(r['decision']['opcode']),r['decision']['actor_id']))
    for n,row in enumerate(rows):
        expected=row['decision'];x=data.input(row,device)
        actor_index=pointer_index(x,DECODER.actor_kind_for_opcode(expected['opcode']),expected['actor_id'])
        guess,trace=predict(model,x,public,owner=data.readers[row['game']].start['binding']['observer'],actor_index_override=actor_index)
        scheduler['n']+=1
        if guess:
            scheduler['exact_demonstrated_actor']+=int(trace['scheduler_greedy_actor']==actor_index)
            scheduler['actor_with_actual_command_at_this_input']+=int(tuple(trace['scheduler_greedy_key']) in valid_actors[(row['game'],row['index'])])
        counts=Counter(n=1)
        if guess:
            predicted[str(guess['opcode'])]+=1
            ok=guess['opcode']==expected['opcode'];counts['opcode_correct']=int(ok)
            ok=ok and guess['actor_id']==expected['actor_id'];counts['actor_correct']=int(ok)
            ok=ok and guess.get('argument_symbol')==expected.get('argument_symbol');counts['argument_correct']=int(ok)
            ok=ok and guess['target_kind']==expected['target_kind']
            if ok and expected['target_kind']=='position':
                error=float(np.linalg.norm(np.asarray(guess['position'])[::2]-np.asarray(expected['position'])[::2]))
                position.append(error);ok=error<=12
            elif ok and expected['target_kind'] in ('entity','squad'):
                ok=guess.get('target_id')==expected.get('target_id')
            counts['action_target_correct_within_12m']=int(ok)
        by_op[str(expected['opcode'])].update(counts);by_group[group(expected)].update(counts)
        if n%100==0:progress(dict(phase='validation',completed=n,total=len(rows),full_holdout=full))
    macro=sum(c['opcode_correct']/c['n'] for c in by_op.values())/len(by_op)
    joint=sum(c['action_target_correct_within_12m']/c['n'] for c in by_op.values())/len(by_op)
    dominance=max(predicted.values(),default=0)/max(1,len(rows))
    families={'production':predicted['3'],'construction':predicted['79'],'skills':predicted['48']+predicted['13'],
              'research':predicted['15']+predicted['45'],
              'attack':sum(predicted[str(o)] for o in (43,47,52))}
    collapsed=dominance>.90 or len(predicted)<6
    result=dict(evaluation_scope='action conditional on demonstrated actor; scheduler scored separately',scheduler=dict(scheduler),per_opcode=dict(by_op),per_action_argument=dict(by_group),predicted_opcodes=predicted,
        conditional_macro_opcode_recall=macro,conditional_macro_joint_target_recall=joint,
        conditional_natural_opcode_accuracy=sum(c['opcode_correct'] for c in by_op.values())/max(1,len(rows)),
        max_single_opcode_fraction=dominance,action_collapsed=collapsed,predicted_capability_families=families,
        conditional_position_error_median=float(np.median(position)) if position else None,
        rows=len(rows),validation_all_rows=full,combat_ability_proved=False,
        offline_short_test_eligible=not collapsed and all(families.values()) and macro>=.15)
    model.train();return result


def train(output,steps=2000,batch_size=4):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.time();seed=2026101904
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    def progress(value):write_json(output/'PROGRESS.json',dict(value,pid=os.getpid(),started=started,updated=time.time(),delete_data=False))
    original=W/'combat_rebuild/rebuild_run_003/training';old_manifest=json.loads((original/'MANIFEST.json').read_bytes())
    old_result=json.loads((original/'RESULT.json').read_bytes());vocab_path=Path(old_result['checkpoint']['path'])
    assert sha(vocab_path)==old_result['checkpoint']['sha256']
    vocabulary=torch.load(vocab_path,map_location='cpu',weights_only=False)
    contract=EncoderContract();contract.fields=Vocabulary(vocabulary['fields']);contract.categories=Vocabulary(vocabulary['categories'])
    assert contract.symbols==vocabulary['symbols'];resumed=vocabulary;del vocabulary
    assert resumed['schema']=='combat_field_value_actor_conditional_full_action_v3' and resumed['from_scratch']
    assert sha(original/'MANIFEST.json')==resumed['manifest_sha256']
    for name in ('policy.py','policy_v2.py','policy_v3.py','learning_v3.py','catalogue.py','actions.py','bindings.py','alignment.py','train_v3.py'):
        p=Path(__file__).with_name(name);assert sha(p)==old_manifest['source_pins'][str(p)]
    data=Data([r['compact'] for r in old_manifest['games']],contract)
    holdout=set(old_manifest['holdout_games']);train_rows=[r for r in data.labels if r['game'] not in holdout]
    valid_rows=[r for r in data.labels if r['game'] in holdout];gaps=core_gaps(train_rows)
    assert not gaps,repr(gaps)
    # Assert authored ability target types against every real eligible label.
    for row in data.labels:
        d=row['decision'];m=target_kind_mask(contract,d['opcode'],d.get('argument_symbol'),'cpu')
        assert m[('none','position','entity','squad').index(d['target_kind'])],repr(d)
    manifest=dict(train_entry='train_v4.py',initialization='continue_current_corrected_scratch_lineage_with_explicit_numeric_channels',schema=SCHEMA,from_scratch=True,old_weights_loaded=[],all_parameters_trainable=True,
        current_lineage_source=dict(path=str(vocab_path),sha256=sha(vocab_path),step=resumed['step'],model_tensors_loaded_into_new_model=True,legacy_failed_weights_loaded=False),
        games=data.manifest,train_games=old_manifest['train_games'],holdout_games=sorted(holdout),
        train_rows=len(train_rows),validation_rows=len(valid_rows),train_coverage=coverage(train_rows),
        validation_coverage=coverage(valid_rows),core_coverage_gaps=gaps,seed=seed,batch_size=batch_size,
        sampler='75% uniform opcode then uniform argument; 25% natural label frequency',
        all_original_commands_retained=True,source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    write_json(output/'MANIFEST.json',manifest)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.38)
    model=CombatPolicy(contract,64).to(device);assert all(p.requires_grad for p in model.parameters())
    loaded=model.load_state_dict(resumed['model'],strict=False)
    assert not loaded.unexpected_keys
    assert all(n.startswith(('current_global.','current_actor.','global_output_norm.','actor_output_norm.')) for n in loaded.missing_keys)
    source_steps=resumed['step'];del resumed
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-5)
    public=contract.public_tensors(device);groups=defaultdict(lambda:defaultdict(list))
    for row in train_rows:groups[row['decision']['opcode']][group(row['decision'])].append(row)
    chooser=random.Random(seed);ops=sorted(groups);used={tuple(v) for v in json.loads((original/'ACTUALLY_USED_COMMANDS.json').read_bytes())};heads=Counter();gradients=Counter();losses=[]
    validation_groups=defaultdict(list)
    for row in valid_rows:validation_groups[group(row['decision'])].append(row)
    quick=[]
    for rows in validation_groups.values():quick.extend(random.Random(seed).sample(rows,min(6,len(rows))))
    baseline=evaluate(model,data,quick,public,device,progress,False);write_json(output/'BASELINE.json',baseline)
    candidates=[]
    for step in range(1,steps+1):
        assert not (output/'STOP').exists(),'explicit stop'
        optimizer.zero_grad(set_to_none=True);total_batch=0.
        # Reuse the trainable public encoding graph across one minibatch only.
        public_encoded=model.public(public)
        for k in range(batch_size):
            if chooser.random()<.25:row=chooser.choice(train_rows)
            else:
                op=chooser.choice(ops);key=chooser.choice(sorted(groups[op]));row=chooser.choice(groups[op][key])
            total,terms=loss(model,data.input(row,device),public,row['decision'],public_encoded)
            assert torch.isfinite(total);(total/batch_size).backward(retain_graph=k<batch_size-1)
            total_batch+=float(total.detach())/batch_size
            used.add((row['game'],row['ordinal']));heads.update(terms.keys())
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        for name,p in model.named_parameters():
            if p.grad is not None and bool(torch.count_nonzero(p.grad)):gradients[name]+=1
        optimizer.step();losses.append(total_batch)
        if step==steps*2//3:
            for pg in optimizer.param_groups:pg['lr']=2e-4
        if step%25==0:progress(dict(phase='scratch_joint_training',step=step,total_steps=steps,
            loss_mean_last_25=sum(losses[-25:])/len(losses[-25:]),actual_unique_commands=len(used),cache_hits=data.cache_hits,cache_misses=data.cache_misses,cache_MiB=data.cache_used/2**20))
        if step in {500,steps//2,steps}:
            metrics=evaluate(model,data,valid_rows if step==steps else quick,public,device,progress,step==steps)
            write_json(output/f'VALIDATION_{step:06d}.json',metrics)
            state=dict(schema=SCHEMA,model=model.state_dict(),width=64,fields=contract.fields.values,categories=contract.categories.values,
                symbols=contract.symbols,step=step,total_lineage_steps=source_steps+step,current_lineage_source=manifest['current_lineage_source'],from_scratch=True,old_weights_loaded=[],manifest_sha256=sha(output/'MANIFEST.json'),
                catalogue_sha256=sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json')),validation=metrics)
            state['optimizer']=optimizer.state_dict()
            checkpoint=output/f'checkpoint_{step:06d}.pt';torch.save(state,checkpoint)
            loaded=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert all(torch.equal(v.detach().cpu(),loaded['model'][k]) for k,v in model.state_dict().items());del loaded
            candidates.append(dict(path=str(checkpoint),sha256=sha(checkpoint),step=step,validation=metrics,reloaded_exact=True))
    write_json(output/'ACTUALLY_USED_COMMANDS.json',sorted(used))
    changes={n:dict(nonzero_gradient_steps=gradients[n],changed=not torch.equal(initial[n],p.detach().cpu()),requires_grad=p.requires_grad)
        for n,p in model.named_parameters()}
    final=candidates[-1]
    result=dict(completed=True,optimizer_steps=steps,total_lineage_steps=source_steps+steps,current_lineage_source=manifest['current_lineage_source'],from_scratch=True,old_weights_loaded=[],checkpoint=final,
        candidates=candidates,parameters=changes,head_supervision_current_segment=dict(heads),actual_unique_commands=len(used),
        used_manifest_sha256=sha(output/'ACTUALLY_USED_COMMANDS.json'),data_retained=True,finished=time.time(),
        combat_ability_proved=False,short_test_eligible=final['validation']['offline_short_test_eligible'])
    write_json(output/'RESULT.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch-size',type=int,default=4);a=p.parse_args();train(a.output,a.steps,a.batch_size)
