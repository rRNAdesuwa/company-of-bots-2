"""Resume the current direct MoE and AdamW at an audited input/ledger boundary."""
import argparse,hashlib,io,json,os,random,shutil,time
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import torch
from .compact import W,write_json,sha,encode
from .direct_player_moe_v1 import EncoderContract,Vocabulary,player_view,SCHEMA
from .direct_training_execution_v2 import CombatPolicy,grouped_objective as fast_objective
from .direct_prefetch_v1 import OrderedPrefetch,move_tensors
from .train import Data,core_gaps
from .information_training_io_v2 import Inputs
from .action_family_sampling_v1 import family
from .train_direct_moe_v1 import grouped_objective,excluded_reason
from .sparse_experts_v1 import MoEConfig,clear_routing_losses,architecture_report


def tree_equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(tree_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(tree_equal(x,y) for x,y in zip(a,b))
    return a==b


def ordered_frames(frames,game_order):
    by_game=defaultdict(list)
    for key in frames:by_game[key[0]].append(key)
    if set(by_game)!=set(game_order):raise ValueError('manifest game order differs from available training frames')
    return [key for game in game_order for key in sorted(by_game[game])]


def verify_prefix(path,order,frames,checkpoint):
    used=Counter();excluded=Counter();steps=0;count=0;used_total=0;skipped=0
    with Path(path).open('rb') as stream:
        for count,line in enumerate(stream,1):
            if count>checkpoint['processed_frames']:raise ValueError('uncheckpointed ledger suffix; cannot silently replay or discard')
            value=json.loads(line);key=tuple(order[count-1])
            if (value['game'],value['index'])!=key:raise ValueError('training prefix frame order changed')
            rows=frames[key];available=Counter(r['ordinal'] for r in rows)
            taken=value['used_command_ordinals'];missing=value['excluded']
            if Counter(taken)+Counter(v['ordinal'] for v in missing)!=available:raise ValueError('prefix actions not completely accounted for')
            if len(set(taken))!=len(taken):raise ValueError('duplicate used command in one prefix frame')
            selected=set(taken)
            used.update(family(r['decision']['opcode']) for r in rows if r['ordinal'] in selected)
            excluded.update(v['reason'] for v in missing);used_total+=len(taken);skipped+=len(missing)
            steps+=bool(taken)
            if value['optimizer_step']!=steps:raise ValueError('prefix optimizer step count changed')
    if count!=checkpoint['processed_frames'] or steps!=checkpoint['optimizer_steps'] or used_total!=checkpoint['used_action_labels']:
        raise ValueError('checkpoint and training ledger differ')
    return dict(processed_frames=count,optimizer_steps=steps,used_action_labels=used_total,excluded_action_labels=skipped,
                family_used=dict(used),excluded_reasons=dict(excluded),ledger_sha256=sha(path))


def run(inventory,output,*,parent,backup,device='cuda',max_new_frames=0):
    root=Path(output);root.mkdir(parents=True,exist_ok=False);started=time.time();parent=Path(parent);backup=Path(backup)
    torch.set_num_threads(2);torch.manual_seed(20261026)
    if device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.cuda.set_per_process_memory_fraction(.65)
    def progress(**value):write_json(root/'PROGRESS.json',dict(value,pid=os.getpid(),started=started,updated=time.time(),data_deleted=False,ability_evaluation='actual_matches_only'))
    processed=used_total=skipped_total=steps=0
    try:
        auth=json.loads((W/'combat_rebuild/train_cycle_20261026/RESUME_AUTHORIZATION_20261026.json').read_bytes())
        if not auth.get('user_resumed'):raise ValueError('user resume authorization missing')
        old=json.loads((parent/'MANIFEST.json').read_bytes());receipt=json.loads((backup/'RESUME_RECEIPT.json').read_bytes());prior=receipt['checkpoint']
        if not receipt['all_completed_optimizer_steps_saved'] or receipt['uncheckpointed_ledger_suffix_rows']!=0:raise ValueError('power-outage ledger was not fully saved')
        for record in receipt['copies']:
            for name in ('source','backup'):
                if sha(record[name])!=record['sha256']:raise ValueError('power-outage source or backup changed: '+record[name])
        for path,expected in old['source_pins'].items():
            if sha(path)!=expected:raise ValueError('original source changed: '+path)
        if sha(inventory)!=old['inventory_sha256']:raise ValueError('original immutable training inventory changed')
        blob=(backup/'checkpoint.pt').read_bytes()
        if hashlib.sha256(blob).hexdigest()!=prior['sha256']:raise ValueError('saved checkpoint digest differs')
        state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False);del blob
        if state['schema']!=SCHEMA or not state['from_scratch'] or state['old_network_weights_loaded'] or not state['partial']:raise ValueError('wrong current-cycle partial checkpoint')
        if state['manifest_sha256']!=sha(parent/'MANIFEST.json'):raise ValueError('saved manifest differs')
        if state['catalogue_sha256']!=sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json')):raise ValueError('catalogue changed')
        contract=EncoderContract();contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
        if contract.symbols!=state['symbols']:raise ValueError('typed actions changed')
        audit=json.loads(Path(inventory).read_bytes());games=[g for g in audit['games'] if g['passed_current_loader_record_checks']]
        progress(phase='loading_original_manifest_for_exact_resume',games=len(games),resume_frames=state['processed_frames'])
        data=Data([g['compact'] for g in games],contract);inputs=Inputs(data,device)
        if data.manifest!=old['games']:raise ValueError('original indexed training data hashes or order changed')
        if core_gaps(data.labels):raise ValueError('action demonstrations changed')
        frames=defaultdict(list)
        for row in data.labels:frames[(row['game'],row['index'])].append(row)
        game_order=old['train_games'];expected_order=sorted(data.readers);random.Random(20261026).shuffle(expected_order)
        if game_order!=expected_order:raise ValueError('original game shuffle changed')
        order=ordered_frames(frames,game_order)
        if len(order)!=old['unique_input_frames'] or len(data.labels)!=old['unique_action_labels']:raise ValueError('original source counts changed')
        prefix=verify_prefix(parent/'TRAINED_LABELS.jsonl',order,frames,state)
        config=MoEConfig(**state['moe']);model=CombatPolicy(contract,state['width'],config).to(device);model.load_state_dict(state['model'],strict=True)
        if not tree_equal(model.state_dict(),state['model']):raise ValueError('model restoration differs')
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5);optimizer.load_state_dict(state['optimizer'])
        if not tree_equal(optimizer.state_dict(),state['optimizer']):raise ValueError('AdamW restoration differs')
        assert all(p.requires_grad for p in model.parameters())
        initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
        prior_rng='torch_rng_state' in state
        if prior_rng:
            if state.get('python_rng_state') is not None:random.setstate(state['python_rng_state'])
            torch.set_rng_state(state['torch_rng_state'])
            if device=='cuda' and state.get('cuda_rng_state'):torch.cuda.set_rng_state_all(state['cuda_rng_state'])
        processed=prefix['processed_frames'];steps=prefix['optimizer_steps'];used_total=prefix['used_action_labels'];skipped_total=prefix['excluded_action_labels'];start_processed=processed
        used=Counter(prefix['family_used']);exclusions=Counter(prefix['excluded_reasons']);gradients=Counter();terms_seen=Counter();expert_counts=Counter();last_loss=None
        counts=Counter(family(r['decision']['opcode']) for r in data.labels);weights=old['family_loss_weights']
        if dict(counts)!=old['family_counts']:raise ValueError('action family counts changed')
        manifest=dict(old,initialization='resume_same_fresh_direct_model_and_AdamW_after_user_power_outage',
            parent_manifest=str(parent/'MANIFEST.json'),parent_manifest_sha256=sha(parent/'MANIFEST.json'),
            current_cycle_parent_checkpoint=prior,parent_training_ledger_sha256=prefix['ledger_sha256'],
            resumed_prefix=prefix,original_source_pins=old['source_pins'],source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
            device=device,max_new_frames=max_new_frames,prior_rng_state_available=prior_rng,
            rng_limitation='All saved RNG states restored; optimized arithmetic may differ within verified float tolerances.' if prior_rng else 'Legacy checkpoint lacks RNG; model/AdamW and prefix exact; no uninterrupted-trajectory claim.',
            parameter_change_reference='loaded_resume_checkpoint',gradient_counts_scope='current_resume_segment_only',execution_engine='direct_training_execution_v2',ordered_cpu_prefetch_workers=4)
        write_json(root/'MANIFEST.json',manifest)
        shutil.copyfile(parent/'TRAINED_LABELS.jsonl',root/'TRAINED_LABELS.jsonl')
        if sha(root/'TRAINED_LABELS.jsonl')!=prefix['ledger_sha256']:raise ValueError('copied original ledger prefix differs')
        write_json(root/'RESUME_READY.json',dict(model_loaded_exact=True,optimizer_loaded_exact=True,all_parameters_trainable=True,
            skipped_verified_prefix_frames=processed,skipped_verified_used_actions=used_total,optimizer_steps=steps,
            next_frame=dict(game=order[processed][0],index=order[processed][1]),prefix=prefix,
            original_manifest_sha256=sha(parent/'MANIFEST.json'),prior_checkpoint_sha256=prior['sha256'],
            no_original_files_modified=True,prior_rng_state_available=prior_rng,source_games=len(game_order),updated=time.time()))
        del state
        def checkpoint(partial):
            path=root/('partial.pt' if partial else 'checkpoint.pt');tmp=path.with_suffix('.tmp')
            saved=dict(schema=SCHEMA,model=model.state_dict(),optimizer=optimizer.state_dict(),fields=contract.fields.values,
                categories=contract.categories.values,symbols=contract.symbols,width=old['width'],moe=asdict(config),
                from_scratch=True,old_network_weights_loaded=[],partial=partial,optimizer_steps=steps,processed_frames=processed,
                used_action_labels=used_total,manifest_sha256=sha(root/'MANIFEST.json'),catalogue_sha256=manifest['catalogue_sha256'],
                torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all() if device=='cuda' else None,
                python_rng_state=random.getstate(),resume_source_checkpoint=prior)
            with tmp.open('wb') as stream:torch.save(saved,stream);stream.flush();os.fsync(stream.fileno())
            loaded=torch.load(tmp,map_location='cpu',weights_only=False)
            assert tree_equal(model.state_dict(),loaded['model']) and tree_equal(optimizer.state_dict(),loaded['optimizer'])
            del loaded;tmp.replace(path)
            cp=dict(path=str(path),sha256=sha(path),reloaded_exact=True,optimizer_reloaded_exact=True,partial=partial,
                    optimizer_steps=steps,processed_frames=processed,used_action_labels=used_total)
            write_json(root/'LATEST_CHECKPOINT.json',cp);return cp
        stopped=False
        compact_roots={g['game']:g['compact'] for g in data.manifest}
        tasks=((key[0],key[1],compact_roots[key[0]],data.indices[key[0]][key[1]],frames[key]) for key in order[start_processed:])
        with OrderedPrefetch(tasks,fields=contract.fields.values,categories=contract.categories.values,weights=weights,workers=4,capacity=8) as prepared,(root/'TRAINED_LABELS.jsonl').open('ab') as ledger:
            for packet in prepared:
                key=tuple(packet['key'])
                if (root/'STOP').exists():stopped=True;break
                if key!=order[processed]:raise ValueError('prefetch disagrees with saved training order')
                x=move_tensors(packet['x'],device);public=move_tensors(packet['public'],device)
                descriptors=move_tensors(packet['descriptors'],device);excluded=packet['excluded'];admitted=[v['row'] for v in descriptors]
                for item in excluded:exclusions[item['reason']]+=1
                frame={'completed_tick':packet['completed_tick']}
                if admitted:
                    optimizer.zero_grad(set_to_none=True);objective,terms=fast_objective(model,x,public,descriptors)
                    if not torch.isfinite(objective):raise ValueError('nonfinite resumed objective')
                    objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                    values=[(name,p.grad.abs().sum()) for name,p in model.named_parameters() if p.grad is not None]
                    if values:
                        for (name,_),present in zip(values,torch.stack([v for _,v in values]).ne(0).cpu().tolist()):gradients[name]+=int(present)
                    for i,layer in enumerate(model.context.layers):
                        for e,n in enumerate(layer.moe.last_counts.tolist()):expert_counts[f'{i}:{e}']+=n
                    optimizer.step();clear_routing_losses(model);steps+=1;last_loss=float(objective.detach());terms_seen.update(terms)
                    for row in admitted:used[family(row['decision']['opcode'])]+=1
                processed+=1;used_total+=len(admitted);skipped_total+=len(excluded)
                ledger.write(encode(dict(game=key[0],index=key[1],completed_tick=frame['completed_tick'],used_command_ordinals=[r['ordinal'] for r in admitted],excluded=excluded,optimizer_step=steps))+b'\n');ledger.flush()
                first=processed==start_processed+1
                if processed%250==0 or first:
                    os.fsync(ledger.fileno());cp=checkpoint(True)
                    if first:write_json(root/'FIRST_RESUMED_STEP.json',dict(frame=dict(game=key[0],index=key[1]),checkpoint=cp,prefix_frames_skipped=start_processed,used_action_labels=used_total,parent_used_action_labels=prior['used_action_labels'],new_optimizer_step=steps,created=time.time()))
                if first or processed%25==0:progress(phase='exhaustive_direct_moe_training_resumed',processed_frames=processed,total_frames=len(order),new_frames_this_segment=processed-start_processed,optimizer_steps=steps,used_action_labels=used_total,total_labels=len(data.labels),excluded_action_labels=skipped_total,family_used=dict(used),last_loss=last_loss)
                if max_new_frames and processed-start_processed>=max_new_frames:break
            ledger.flush();os.fsync(ledger.fileno())
        complete=processed==len(order);saved=checkpoint(not complete)
        assert all(sha(p)==h for p,h in manifest['source_pins'].items())
        parameters={n:dict(requires_grad=p.requires_grad,nonzero_gradient_steps_current_segment=gradients[n],changed_since_resume=not torch.equal(initial[n],p.detach().cpu())) for n,p in model.named_parameters()}
        result=dict(completed=complete,partial_engineering_run=not complete and not stopped,stopped_by_user=stopped,from_scratch=True,
            checkpoint=saved,used_action_labels=used_total,excluded_labels=skipped_total,excluded_reasons=dict(exclusions),processed_frames=processed,
            new_frames_this_segment=processed-start_processed,source_action_labels=len(data.labels),all_registered_labels_accounted_for=complete and used_total+skipped_total==len(data.labels),all_collected_data_training_complete=False,late_converted_sources_not_yet_in_this_manifest=True,
            family_used=dict(used),head_supervision_current_segment=dict(terms_seen),parameters=parameters,data_deleted=False,combat_ability_proved=False,real_match_evaluation_required=True,training_ledger_sha256=sha(root/'TRAINED_LABELS.jsonl'),finished=time.time())
        write_json(root/'RESULT.json',result);progress(phase='registered_source_pass_completed' if complete else 'user_stopped_checkpoint_saved' if stopped else 'bounded_engineering_run_completed',checkpoint=saved,used_action_labels=used_total,all_collected_data_training_complete=False)
    except BaseException as error:
        write_json(root/'FAILURE.json',dict(error=repr(error),at=time.time(),processed_frames=processed,used_action_labels=used_total,data_deleted=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--output',required=True);p.add_argument('--parent',required=True);p.add_argument('--backup',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--max-new-frames',type=int,default=0)
    a=p.parse_args();run(a.inventory,a.output,parent=a.parent,backup=a.backup,device=a.device,max_new_frames=a.max_new_frames)
