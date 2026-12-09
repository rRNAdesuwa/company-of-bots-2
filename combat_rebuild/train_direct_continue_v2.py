"""Continue the same freshly initialized direct MoE on late-converted games.

No imitation score selects/qualifies a model. This writes engineering and actual
training-coverage receipts only. Real matches are the ability evaluation.
"""
import argparse,io,json,os,random,time
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import torch
from .compact import W,write_json,sha,encode
from .direct_player_moe_v1 import EncoderContract,Vocabulary,player_view,SCHEMA
from .direct_training_execution_v2 import CombatPolicy,grouped_objective as fast_objective
from .direct_prefetch_v1 import OrderedPrefetch,move_tensors
from .train_direct_resume_v1 import tree_equal
from .train import Data,core_gaps
from .information_training_io_v2 import Inputs
from .action_family_sampling_v1 import family
from .learning_supervision_v5 import loss
from .learning_query_v4 import actor_mask,argument_mask
from .learning_query_v2 import pointer_index
from .actions import DECODER
from .sparse_experts_v1 import MoEConfig,routing_loss,clear_routing_losses,architecture_report


class EncodedPolicy:
    """Reuse one causal frame encoding for all its real command labels."""
    def __init__(self,model,encoded):self.model=model;self.encoded=encoded
    def __getattr__(self,name):return getattr(self.model,name)
    def encode(self,x):return self.encoded


def excluded_reason(contract,x,decision):
    actor=pointer_index(x,DECODER.actor_kind_for_opcode(decision['opcode']),decision['actor_id'])
    if not bool(actor_mask(x,decision['opcode'])[actor]):return 'current_actor_or_option_unavailable'
    if decision.get('argument_symbol'):
        mask=argument_mask(contract,x,decision['opcode'],actor)
        if mask is not None and not bool(mask[contract.symbol_index[decision['argument_symbol']]]):
            return 'current_argument_unavailable'
    return None


def grouped_objective(model,x,public_x,rows,weights=None):
    clear_routing_losses(model);encoded=model.encode(x);public=model.public(public_x)
    proxy=EncodedPolicy(model,encoded);objective=None;denominator=0.;terms=Counter()
    for row in rows:
        value,detail=loss(proxy,x,public_x,row['decision'],public=public)
        weight=1. if weights is None else weights[family(row['decision']['opcode'])]
        objective=value*weight if objective is None else objective+value*weight
        denominator+=weight;terms.update(detail.keys())
    if objective is None:raise ValueError('empty admitted training group')
    return objective/denominator+routing_loss(model),terms


def select_untrained_games(audit,covered):
    if audit.get('all_sealed_natural_sources_accounted_for') is not True:
        raise ValueError('final all-data continuation requires complete sealed-source accounting')
    games=[g for g in audit['games'] if g['passed_current_loader_record_checks']]
    keys=[g['whole_game_split_key'] for g in games]
    if len(set(keys))!=len(keys):raise ValueError('duplicate original replay in full inventory')
    if not set(covered).issubset(keys):raise ValueError('parent games missing from full inventory')
    return [g for g in games if g['whole_game_split_key'] not in covered]


def run(inventory,output,*,parent,device='cuda',max_frames=0):
    root=Path(output);root.mkdir(parents=True,exist_ok=False);started=time.time()
    torch.set_num_threads(2);torch.manual_seed(20261026);rng=random.Random(20261026)
    if device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
        torch.cuda.set_per_process_memory_fraction(.65)
    def progress(**value):
        write_json(root/'PROGRESS.json',dict(value,pid=os.getpid(),started=started,updated=time.time(),
            data_deleted=False,ability_evaluation='actual_matches_only'))
    audit=json.loads(Path(inventory).read_bytes())
    if audit.get('all_sealed_natural_sources_accounted_for') is not True:
        raise ValueError('final all-data continuation requires complete sealed-source accounting')
    parent=Path(parent);parent_manifest=json.loads((parent/'MANIFEST.json').read_bytes())
    parent_result=json.loads((parent/'RESULT.json').read_bytes())
    if not parent_result.get('completed') or not parent_result.get('all_registered_labels_accounted_for'):
        raise ValueError('parent registered-source pass is not complete')
    if sha(parent/'TRAINED_LABELS.jsonl')!=parent_result['training_ledger_sha256']:
        raise ValueError('parent actual training coverage ledger changed')
    prior=parent_result['checkpoint'];blob=Path(prior['path']).read_bytes()
    if __import__('hashlib').sha256(blob).hexdigest()!=prior['sha256'] or not prior['reloaded_exact']:
        raise ValueError('parent checkpoint digest/reload proof differs')
    parent_state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False);del blob
    if parent_state['schema']!=SCHEMA or parent_state['partial'] or not parent_state['from_scratch'] or parent_state['old_network_weights_loaded']:
        raise ValueError('only this reset-cycle completed direct model may continue')
    if parent_state['manifest_sha256']!=sha(parent/'MANIFEST.json'):raise ValueError('parent manifest differs')
    if parent_state['catalogue_sha256']!=sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json')):raise ValueError('public catalogue changed')
    for path,expected in parent_manifest['source_pins'].items():
        if sha(path)!=expected:raise ValueError('parent running source changed: '+path)
    covered=set(parent_manifest['train_games']);games=select_untrained_games(audit,covered)
    contract=EncoderContract();contract.fields=Vocabulary(parent_state['fields']);contract.categories=Vocabulary(parent_state['categories'])
    if contract.symbols!=parent_state['symbols']:raise ValueError('typed action vocabulary changed')
    parent_steps=parent_state['optimizer_steps'];parent_frames=parent_state['processed_frames'];parent_used=parent_state['used_action_labels']
    progress(phase='loading_all_verified_sources',games=len(games))
    data=Data([g['compact'] for g in games],contract);inputs=Inputs(data,device)
    # Earlier and new stages together retain the same action families; this is coverage, not a quality gate.
    frames=defaultdict(list)
    for row in data.labels:frames[(row['game'],row['index'])].append(row)
    game_order=sorted(data.readers);rng.shuffle(game_order)
    order=[key for game in game_order for key in sorted(k for k in frames if k[0]==game)]
    counts=Counter(family(r['decision']['opcode']) for r in data.labels)
    peak=max(counts.values(),default=1);weights={f:min(4.,(peak/n)**.5) for f,n in counts.items()}
    config=MoEConfig(**parent_state['moe'])
    model=CombatPolicy(contract,parent_state['width'],config).to(device)
    model.load_state_dict(parent_state['model'],strict=True)
    assert all(p.requires_grad for p in model.parameters())
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5)
    optimizer.load_state_dict(parent_state['optimizer']);del parent_state
    manifest=dict(schema=SCHEMA,from_scratch=True,old_network_weights_loaded=[],
        current_cycle_parent_checkpoint=prior,parent_manifest=str(parent/'MANIFEST.json'),parent_manifest_sha256=sha(parent/'MANIFEST.json'),
        parent_result_sha256=sha(parent/'RESULT.json'),parent_training_ledger_sha256=parent_result['training_ledger_sha256'],
        initialization='continuation_of_same_fresh_direct_reset_cycle_with_optimizer',all_parameters_trainable=True,independent_query_model=False,
        games=data.manifest,train_games=sorted(covered|set(game_order)),new_stage_games=game_order,holdout_games=[],original_holdout_included=True,
        unique_action_labels=len(data.labels),unique_input_frames=len(frames),family_counts=dict(counts),
        family_loss_weights=weights,epochs=1,each_admitted_label_used=True,max_frames=max_frames,
        width=128,moe=asdict(config),device=device,architecture=architecture_report(model),
        execution_engine='direct_training_execution_v2',ordered_cpu_prefetch_workers=4,inventory_sha256=sha(inventory),source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
        catalogue_sha256=sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json')),
        source_scope='late-converted sources complete all sealed corrected natural games together with verified parent coverage',
        performance_evaluation='real_model_matches_only',offline_score_gate=False)
    write_json(root/'MANIFEST.json',manifest)
    gradients=Counter();terms_seen=Counter();used=Counter();exclusions=Counter();expert_counts=Counter()
    processed=0;used_total=0;skipped_total=0;steps=parent_steps;last_loss=None
    def checkpoint(partial):
        path=root/('partial.pt' if partial else 'checkpoint.pt');tmp=path.with_suffix('.tmp')
        state=dict(schema=SCHEMA,model=model.state_dict(),optimizer=optimizer.state_dict(),
            fields=contract.fields.values,categories=contract.categories.values,symbols=contract.symbols,
            width=128,moe=asdict(config),from_scratch=True,old_network_weights_loaded=[],
            partial=partial,optimizer_steps=steps,processed_frames=parent_frames+processed,used_action_labels=parent_used+used_total,
            stage_processed_frames=processed,stage_used_action_labels=used_total,current_cycle_parent_checkpoint=prior,
            manifest_sha256=sha(root/'MANIFEST.json'),catalogue_sha256=manifest['catalogue_sha256'],torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all() if device=='cuda' else None,python_rng_state=random.getstate())
        with tmp.open('wb') as stream:torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
        loaded=torch.load(tmp,map_location='cpu',weights_only=False)
        assert tree_equal(model.state_dict(),loaded['model']) and tree_equal(optimizer.state_dict(),loaded['optimizer'])
        del loaded;tmp.replace(path)
        receipt=dict(path=str(path),sha256=sha(path),reloaded_exact=True,optimizer_reloaded_exact=True,partial=partial,
                     optimizer_steps=steps,processed_frames=parent_frames+processed,used_action_labels=parent_used+used_total,
                     stage_processed_frames=processed,stage_used_action_labels=used_total)
        write_json(root/'LATEST_CHECKPOINT.json',receipt);return receipt
    stopped=False
    compact_roots={g['game']:g['compact'] for g in data.manifest}
    tasks=((key[0],key[1],compact_roots[key[0]],data.indices[key[0]][key[1]],frames[key]) for key in order)
    try:
        with OrderedPrefetch(tasks,fields=contract.fields.values,categories=contract.categories.values,weights=weights,workers=4,capacity=8) as prepared,(root/'TRAINED_LABELS.jsonl').open('xb') as ledger:
            for packet in prepared:
                if (root/'STOP').exists():stopped=True;break
                key=tuple(packet['key'])
                if key!=order[processed]:raise ValueError('prefetch changed whole-data frame order')
                x=move_tensors(packet['x'],device);public=move_tensors(packet['public'],device);descriptors=move_tensors(packet['descriptors'],device)
                excluded=packet['excluded'];admitted=[v['row'] for v in descriptors];frame={'completed_tick':packet['completed_tick']}
                for item in excluded:exclusions[item['reason']]+=1
                if admitted:
                    optimizer.zero_grad(set_to_none=True)
                    objective,terms=fast_objective(model,x,public,descriptors)
                    if not torch.isfinite(objective):raise ValueError('nonfinite direct training loss')
                    objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                    gradient_values=[(name,p.grad.abs().sum()) for name,p in model.named_parameters() if p.grad is not None]
                    if gradient_values:
                        nonzero=torch.stack([value for _,value in gradient_values]).ne(0).cpu().tolist()
                        for (name,_),present in zip(gradient_values,nonzero):gradients[name]+=int(present)
                    for i,layer in enumerate(model.context.layers):
                        for e,n in enumerate(layer.moe.last_counts.tolist()):expert_counts[f'{i}:{e}']+=n
                    optimizer.step();clear_routing_losses(model);steps+=1;last_loss=float(objective.detach());terms_seen.update(terms)
                    for row in admitted:used[family(row['decision']['opcode'])]+=1
                processed+=1;used_total+=len(admitted);skipped_total+=len(excluded)
                ledger.write(encode(dict(game=key[0],index=key[1],completed_tick=frame['completed_tick'],
                    used_command_ordinals=[r['ordinal'] for r in admitted],excluded=excluded,optimizer_step=steps))+b'\n');ledger.flush()
                if processed==1 or processed%250==0:os.fsync(ledger.fileno());checkpoint(True)
                if processed==1 or processed%25==0:
                    progress(phase='exhaustive_direct_moe_training',processed_frames=processed,total_frames=len(order),
                        optimizer_steps=steps,used_action_labels=used_total,total_labels=len(data.labels),
                        excluded_action_labels=skipped_total,family_used=dict(used),last_loss=last_loss,
                        expert_assignments=dict(expert_counts),cuda_peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
                if max_frames and processed>=max_frames:break
            ledger.flush();os.fsync(ledger.fileno())
        complete_pass=processed==len(order);saved=checkpoint(not complete_pass)
        parameters={n:dict(requires_grad=p.requires_grad,nonzero_gradient_steps=gradients[n],
            changed=not torch.equal(initial[n],p.detach().cpu())) for n,p in model.named_parameters()}
        assert all(sha(p)==h for p,h in manifest['source_pins'].items())
        write_json(root/'RESULT.json',dict(completed=complete_pass,partial_engineering_run=not complete_pass and not stopped,stopped_by_user=stopped,
            from_scratch=True,checkpoint=saved,used_action_labels=used_total,excluded_labels=skipped_total,
            excluded_reasons=dict(exclusions),processed_frames=processed,source_action_labels=len(data.labels),
            all_registered_labels_accounted_for=used_total+skipped_total==len(data.labels),
            all_collected_data_training_complete=complete_pass and used_total+skipped_total==len(data.labels),
            late_converted_sources_not_yet_in_this_manifest=False,all_sealed_sources_inventory=str(inventory),
            inherited_training_coverage=prior,full_training_chain_parent=str(parent),
            total_trained_game_count=len(covered|set(game_order)),unsealed_records_excluded=audit['unsealed_natural_records'],
            family_used=dict(used),head_supervision=dict(terms_seen),parameters=parameters,
            data_deleted=False,combat_ability_proved=False,real_match_evaluation_required=True,
            training_ledger_sha256=sha(root/'TRAINED_LABELS.jsonl'),finished=time.time()))
        progress(phase='registered_source_pass_completed' if complete_pass else 'bounded_engineering_run_completed',
            checkpoint=saved,used_action_labels=used_total,all_collected_data_training_complete=complete_pass)
    except BaseException as error:
        write_json(root/'FAILURE.json',dict(error=repr(error),at=time.time(),processed_frames=processed,
            used_action_labels=used_total,data_deleted=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--output',required=True)
    p.add_argument('--parent',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--max-frames',type=int,default=0)
    a=p.parse_args();run(a.inventory,a.output,parent=a.parent,device=a.device,max_frames=a.max_frames)
