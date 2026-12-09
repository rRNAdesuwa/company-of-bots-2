"""Fresh direct MoE training, bounded per-game loading, verified durable updates.

Retains all sources. Every eligible unique command is either used or receives an
explicit current-information exclusion. Combat ability is evaluated in matches.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import time

import psutil
import torch
from .compact import encode, sha, write_json
from .direct_player_moe_v1 import EncoderContract, Vocabulary, SCHEMA
from .direct_training_execution_v2 import CombatPolicy, grouped_objective
from .direct_prefetch_v1 import OrderedPrefetch, move_tensors
from .sparse_experts_v1 import MoEConfig, architecture_report, clear_routing_losses
from .action_family_sampling_v1 import family
from .train_direct_resume_v1 import tree_equal


def required_coverage(audit):
    counts = Counter(audit['action_argument_counts'])
    ops = Counter({int(k):v for k,v in audit['opcode_counts'].items()})
    gaps = []
    if sum(counts['79:'+s] for s in ('ebps:1610','ebps:1622','ebps:1618','ebps:1620')) < 4:
        gaps.append('technology_buildings')
    if sum(counts['3:'+s] for s in ('sbps:141','sbps:134','sbps:170','sbps:112','sbps:116','sbps:176','sbps:182','sbps:178','sbps:172','sbps:184','sbps:180','sbps:159')) < 8:
        gaps.append('technology_unlocked_units')
    for key in ('48:abilities:294','48:abilities:291'):
        if counts[key] < 4:gaps.append(key)
    if counts['15:upgrade:2031776'] < 1:gaps.append('molotov_and_AT_grenade_package_research')
    if counts['48:abilities:314'] < 2:gaps.append('engineer_repair')
    if ops[15]+ops[45] < 4:gaps.append('research_or_equipment_upgrades')
    if ops[43]+ops[47]+ops[52] < 20:gaps.append('attack_and_retreat')
    return gaps


def game_tasks(game):
    """Load one game's small index/labels; never retain the full dataset in RAM."""
    root = Path(game['compact']);key = game['whole_game_split_key']
    for name, expected in game['training_pins'].items():
        if sha(root/name) != expected:raise ValueError('training source changed: '+str(root/name))
    index = [json.loads(line) for line in (root/'INDEX.jsonl').read_bytes().splitlines()]
    frames = defaultdict(list);seen = set()
    with (root/'LABELS.jsonl').open('rb') as stream:
        for line in stream:
            label = json.loads(line)
            if not label['eligible']:continue
            i = label['observation_index'];decision = label['decision']
            identity = (i, json.dumps(decision,ensure_ascii=False,sort_keys=True,separators=(',',':')))
            if identity in seen:continue
            seen.add(identity)
            if label['whole_game_split_key'] != key or label['reasons']:
                raise ValueError('label identity/admission changed')
            if not 0 < label['action_tick']-index[i]['completed_tick'] <= 128:
                raise ValueError('label no longer follows its genuine input')
            frames[i].append(dict(game=key,index=i,decision=decision,ordinal=label['command_ordinal']))
    if len(seen) != game['usable_unique_labels']:raise ValueError('unique label count changed')
    for i in sorted(frames):
        yield (key,i,str(root),index[i],frames[i])


def initialize_manifest(audit, inventory, vocab, vocabulary, device, memory_fraction, workers):
    games = [dict(g) for g in audit['games'] if g['passed_current_loader_record_checks']]
    if not games:raise ValueError('no audited training sources')
    if required_coverage(audit):raise ValueError('missing real action coverage: '+repr(required_coverage(audit)))
    counts = Counter()
    for op,n in audit['opcode_counts'].items():counts[family(int(op))] += n
    peak = max(counts.values());weights = {k:min(4.,(peak/n)**.5) for k,n in counts.items()}
    for g in games:
        root = Path(g['compact'])
        g['training_pins'] = {n:sha(root/n) for n in ('START.json','RESULT.json','INDEX.jsonl','LABELS.jsonl','ALIGNMENT.json','terrain.npz')}
        if g['training_pins']['INDEX.jsonl'] != g['index_sha256'] or g['training_pins']['LABELS.jsonl'] != g['label_sha256']:
            raise ValueError('audited file changed before registration')
    random.Random(20261101).shuffle(games)
    config = MoEConfig(experts=32,top_k=2,hidden=1024,layers=2)
    return dict(schema=SCHEMA,from_scratch=True,initialization='new_random_network_and_new_optimizer',
        old_network_weights_loaded=[],all_parameters_trainable=True,independent_query_model=False,
        vocabulary_metadata_only=str(vocabulary),vocabulary_sha256=sha(vocabulary),
        games=games,train_games=[g['whole_game_split_key'] for g in games],holdout_games=[],epochs=1,
        unique_action_labels=audit['unique_action_labels'],converted_games=len(games),
        pending_conversion_games=len(audit['pending']),failed_source_audits=audit['failed_audit'],
        all_collected_sources_ready=audit['all_collected_sources_ready'],
        family_counts=dict(counts),family_loss_weights=weights,required_action_coverage_gaps=[],
        width=128,moe=asdict(config),device=device,cuda_memory_fraction=memory_fraction,
        execution_engine='direct_training_execution_v2',ordered_cpu_prefetch_workers=workers,
        input_contract=audit['input_contract'],globally_complete_observations=audit['globally_complete_observations'],
        explicit_unknowns_preserved=True,all_frames_complete=False,
        inventory=str(inventory),inventory_sha256=sha(inventory),
        source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
        catalogue_sha256=sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json')),
        data_deleted=False,performance_evaluation='actual_model_matches_only',offline_score_gate=False)


def run(inventory, vocabulary, output, *, device='cuda', memory_fraction=.20, workers=3, max_frames=0):
    root = Path(output);root.mkdir(parents=True,exist_ok=False)
    started = time.time();process = psutil.Process()
    torch.set_num_threads(2);torch.manual_seed(20261101);random.seed(20261101)
    if device == 'cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    def progress(phase, **data):
        write_json(root/'PROGRESS.json',dict(phase=phase,pid=os.getpid(),create_time=process.create_time(),
            started=started,updated=time.time(),data_deleted=False,**data))
    progress('registering_audited_sources')
    audit = json.loads(Path(inventory).read_bytes());vocab = json.loads(Path(vocabulary).read_bytes())
    manifest = initialize_manifest(audit,inventory,vocab,vocabulary,device,memory_fraction,workers)
    contract = EncoderContract();contract.fields = Vocabulary(vocab['fields']);contract.categories = Vocabulary(vocab['categories'])
    if contract.symbols != vocab['symbols']:raise ValueError('public action symbols changed')
    config = MoEConfig(**manifest['moe']);model = CombatPolicy(contract,manifest['width'],config).to(device)
    if not all(p.requires_grad for p in model.parameters()):raise ValueError('frozen parameters forbidden')
    initial = {n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5)
    if {id(p) for group in optimizer.param_groups for p in group['params']} != {id(p) for p in model.parameters()}:
        raise ValueError('optimizer omits parameters')
    manifest['architecture'] = architecture_report(model)
    manifest['max_frames'] = max_frames
    write_json(root/'MANIFEST.json',manifest)
    steps=processed=used_total=excluded_total=completed_games=0
    gradients=Counter();heads=Counter();families=Counter();reasons=Counter();expert_counts=Counter();last_loss=None
    game_counts=Counter();game_used=Counter();current=None;stopped=False
    ledger_path=root/'TRAINED_LABELS.jsonl'

    def parameter_audit():
        return {n:dict(requires_grad=p.requires_grad,nonzero_gradient_steps=gradients[n],
            changed=not torch.equal(initial[n],p.detach().cpu())) for n,p in model.named_parameters()}

    def checkpoint(partial,ledger):
        ledger.flush();os.fsync(ledger.fileno())
        state=dict(schema=SCHEMA,model=model.state_dict(),optimizer=optimizer.state_dict(),
            width=manifest['width'],moe=manifest['moe'],fields=contract.fields.values,categories=contract.categories.values,
            symbols=contract.symbols,from_scratch=True,old_network_weights_loaded=[],partial=partial,
            optimizer_steps=steps,processed_frames=processed,used_action_labels=used_total,excluded_labels=excluded_total,
            manifest_sha256=sha(root/'MANIFEST.json'),catalogue_sha256=manifest['catalogue_sha256'],
            torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all() if device=='cuda' else None,
            python_rng_state=random.getstate(),ledger_bytes=ledger.tell(),head_supervision=dict(heads),
            family_used=dict(families),gradient_steps=dict(gradients),expert_assignments=dict(expert_counts))
        path=root/('partial.pt' if partial else 'checkpoint.pt');temp=path.with_suffix('.tmp')
        torch.save(state,temp)
        loaded=torch.load(temp,map_location='cpu',weights_only=False)
        if not tree_equal(model.state_dict(),loaded['model']) or not tree_equal(optimizer.state_dict(),loaded['optimizer']):
            raise ValueError('saved network or optimizer differs from actual running values')
        del loaded;temp.replace(path)
        receipt=dict(path=str(path),sha256=sha(path),reloaded_exact=True,optimizer_reloaded_exact=True,
            partial=partial,optimizer_steps=steps,processed_frames=processed,used_action_labels=used_total,
            ledger_bytes=ledger.tell(),saved_at=time.time())
        write_json(root/'LATEST_CHECKPOINT.json',receipt)
        write_json(root/'PARAMETER_UPDATE_AUDIT.json',dict(parameters=parameter_audit(),head_supervision=dict(heads),
            family_used=dict(families),optimizer_steps=steps,expert_assignments=dict(expert_counts),
            all_parameters_in_optimizer=True,old_network_weights_loaded=[],checkpoint=receipt))
        return receipt

    def update(phase='exhaustive_direct_moe_training',**extra):
        progress(phase,processed_frames=processed,optimizer_steps=steps,used_action_labels=used_total,
            excluded_action_labels=excluded_total,total_labels=manifest['unique_action_labels'],
            completed_games=completed_games,total_games=len(manifest['games']),current_game=current,
            family_used=dict(families),head_supervision=dict(heads),last_loss=last_loss,
            cuda_peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
            process_rss_bytes=process.memory_info().rss,**extra)

    def tasks():
        for game in manifest['games']:
            yield from game_tasks(game)

    weights=manifest['family_loss_weights'];expected={g['whole_game_split_key']:g['usable_unique_labels'] for g in manifest['games']}
    with ledger_path.open('xb') as ledger:
        try:
            update('preparing_first_real_input')
            with OrderedPrefetch(tasks(),fields=contract.fields.values,categories=contract.categories.values,
                                 weights=weights,workers=workers,capacity=workers*2) as prepared:
                for packet in prepared:
                    if (root/'STOP').exists():stopped=True;break
                    key,index=packet['key'];current=dict(game=key,index=index)
                    x=move_tensors(packet['x'],device);public=move_tensors(packet['public'],device)
                    descriptors=move_tensors(packet['descriptors'],device);excluded=packet['excluded']
                    admitted=[v['row'] for v in descriptors]
                    for row in excluded:reasons[row['reason']]+=1
                    if admitted:
                        optimizer.zero_grad(set_to_none=True)
                        objective,terms=grouped_objective(model,x,public,descriptors)
                        if not torch.isfinite(objective):raise ValueError('nonfinite objective')
                        objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                        values=[(n,p.grad.abs().sum()) for n,p in model.named_parameters() if p.grad is not None]
                        nonzero=torch.stack([v for _,v in values]).ne(0).cpu().tolist()
                        for (name,_),present in zip(values,nonzero):gradients[name]+=int(present)
                        for i,layer in enumerate(model.context.layers):
                            for e,n in enumerate(layer.moe.last_counts.tolist()):expert_counts[f'{i}:{e}']+=n
                        optimizer.step();clear_routing_losses(model);steps+=1;heads.update(terms)
                        last_loss=float(objective.detach())
                        for row in admitted:families[family(row['decision']['opcode'])]+=1
                    processed+=1;used_total+=len(admitted);excluded_total+=len(excluded)
                    game_counts[key]+=len(admitted)+len(excluded);game_used[key]+=len(admitted)
                    if game_counts[key]>expected[key]:raise ValueError('duplicate trained action accounting')
                    if game_counts[key]==expected[key]:completed_games+=1
                    ledger.write(encode(dict(game=key,index=index,completed_tick=packet['completed_tick'],
                        observer_row_sha256=packet['observer_row_sha256'],used_command_ordinals=[r['ordinal'] for r in admitted],
                        excluded=excluded,optimizer_step=steps))+b'\n');ledger.flush()
                    if processed==1 or processed%250==0:checkpoint(True,ledger)
                    if processed==1 or processed%10==0:update()
                    # Drop autograd and packet references before decoding the next input.
                    if admitted:del objective
                    del x,public,descriptors,admitted,packet
                    if max_frames and processed>=max_frames:break
            complete=used_total+excluded_total==manifest['unique_action_labels'] and completed_games==len(expected)
            saved=checkpoint(not complete,ledger)
            for path,digest in manifest['source_pins'].items():
                if sha(path)!=digest:raise ValueError('running source changed: '+path)
            result=dict(completed=complete,stopped_by_user=stopped,partial_engineering_run=bool(max_frames and not complete),
                checkpoint=saved,from_scratch=True,old_network_weights_loaded=[],optimizer_steps=steps,
                processed_frames=processed,used_action_labels=used_total,excluded_labels=excluded_total,
                excluded_reasons=dict(reasons),completed_games=completed_games,per_game_used_labels=dict(game_used),
                all_registered_labels_accounted_for=complete,all_collected_data_training_complete=complete and audit['all_collected_sources_ready'],
                pending_conversion_games=len(audit['pending']),family_used=dict(families),head_supervision=dict(heads),
                data_deleted=False,combat_ability_proved=False,real_match_evaluation_required=True,
                training_ledger_sha256=sha(ledger_path),finished=time.time())
            write_json(root/'RESULT.json',result)
            update('registered_source_pass_completed' if complete else 'stopped_checkpoint_saved',checkpoint=saved)
        except BaseException as error:
            saved=None;save_error=None
            if steps:
                try:saved=checkpoint(True,ledger)
                except BaseException as failure:save_error=repr(failure)
            write_json(root/'FAILURE.json',dict(error=repr(error),at=time.time(),processed_frames=processed,
                optimizer_steps=steps,current_game=current,checkpoint=saved,checkpoint_error=save_error,data_deleted=False))
            update('failed',error=repr(error),checkpoint=saved)
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inventory',required=True);parser.add_argument('--vocabulary',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--memory-fraction',type=float,default=.20);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--max-frames',type=int,default=0)
    args=parser.parse_args()
    run(args.inventory,args.vocabulary,args.output,device=args.device,memory_fraction=args.memory_fraction,
        workers=args.workers,max_frames=args.max_frames)
