"""Read-only inventory of corrected Standard-AI demonstrations and usable labels.

Does not start/stop capture, train, alter admission, or rewrite original records.
Counts current-loader samples separately from globally complete observations.
"""
import collections
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import psutil

W = Path(r'E:\work\Programming\Promoter_Game_training')
D = Path(r'F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261006_trial\human_input_v68\diagnostics')
OUT = W/'combat_rebuild/train_cycle_20261026/INVENTORY.json'


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def check_game(raw, compact, holdouts):
    errors = []
    def check(value, reason):
        if not value:
            errors.append(reason)
    result, alignment, start = [load(compact/n) for n in ('RESULT.json','ALIGNMENT.json','START.json')]
    closed = load(raw/'RAW_COLLECTION_RESULT.json')
    seal = load(raw/'RAW_JOURNAL_CLOSED_V94.json')
    key = alignment['whole_game_split_key']
    roles = start['binding']['roles']
    check(all(roles[r].get('ai_difficulty')==1 and roles[r].get('ai_enabled') is True
              and roles[r].get('ai_is_ai_player') is True and roles[r].get('human') is False
              for r in ('own_role','enemy_role')), 'not_actual_standard_ai_vs_standard_ai')
    check(closed['natural_terminal'] and all(closed['cleanup'].values()), 'natural_cleanup_missing')
    check(start['raw_closed_sha256']==digest(raw/'RAW_JOURNAL_CLOSED_V94.json'), 'raw_closure_hash_mismatch')
    check(result['completed'] and result['chain_sha256']==seal['journal_chain_sha256'], 'conversion_chain_mismatch')
    if (compact/'RAW_RETIREMENT.json').is_file():
        retired=load(compact/'RAW_RETIREMENT.json')
        check(retired.get('authorized_by_user') is True and retired['original_replay_sha256']==key
              and retired['whole_game_split_key']==key, 'retired_replay_identity_mismatch')
        check(retired['existing_conversion_receipt_sha256']==digest(compact/'RESULT.json')
              and retired['binding_context_receipt_sha256']==digest(compact/'BINDING_CONTEXT_COMPLETE.json'),
              'retired_conversion_receipt_mismatch')
    else:
        check(digest(Path(alignment['replay']))==key, 'original_replay_digest_mismatch')
    check(alignment['collector_selection_labels']==0 and alignment['all_raw_commands_retained'], 'collector_action_exclusion_unproved')
    raw_index=(compact/'INDEX.jsonl').read_bytes()
    check(hashlib.sha256(raw_index).hexdigest()==result['index_sha256'], 'index_digest_mismatch')
    index=[json.loads(line) for line in raw_index.splitlines()]
    check(len(index)==result['observations']==result['processed_input_count']==seal['journal_records'], 'observation_count_mismatch')
    check(sum(bool(row['input_complete']) for row in index)==result['complete'], 'complete_count_mismatch')
    previous=-1
    files={e.name:e.stat().st_size for e in os.scandir(compact/'frames') if e.is_file()}
    for i,row in enumerate(index):
        check(row['index']==i and row['completed_tick']>=previous, 'index_order_mismatch')
        previous=row['completed_tick']
        check(files.get(Path(row['file']).name)==row['stored_bytes'], 'frame_file_missing_or_size_mismatch')
    terrain=load(compact/'TERRAIN.json')
    check(digest(compact/'terrain.npz')==terrain['sha256'], 'terrain_digest_mismatch')
    seen=set(); counts=collections.Counter(); unique_ops=collections.Counter(); eligible_ops=collections.Counter()
    families=collections.Counter(); complete_unique=0; unknown_schema=set(); label_hash=hashlib.sha256()
    with (compact/'LABELS.jsonl').open('rb') as f:
        for line in f:
            label_hash.update(line); row=json.loads(line);counts['labels']+=1
            check(row['whole_game_split_key']==key, 'label_game_identity_mismatch')
            if not row['eligible']:
                continue
            counts['eligible']+=1; decision=row['decision']; op=decision['opcode'];eligible_ops[str(op)]+=1
            i=row['observation_index']
            if not isinstance(i,int) or not 0<=i<len(index):
                errors.append('eligible_label_index_invalid');continue
            age=row['action_tick']-index[i]['completed_tick']
            check(0<age<=128 and not row['reasons'], 'eligible_label_causal_or_reason_invalid')
            check(row['global_input_complete']==index[i]['input_complete'], 'label_completeness_mismatch')
            unknown_schema.add(row.get('admission_contract'))
            item=(i,json.dumps(decision,ensure_ascii=False,sort_keys=True,separators=(',',':')))
            if item in seen:
                counts['duplicate_same_observation_decision']+=1;continue
            seen.add(item);unique_ops[str(op)]+=1
            families[str(op)+':'+str(decision.get('argument_symbol') or '')]+=1
            complete_unique+=int(index[i]['input_complete'])
    check(dict(eligible_ops)==alignment['eligible_opcode_counts'], 'eligible_opcode_count_mismatch')
    check(counts['labels']==alignment['counts']['owner_commands'], 'owner_label_count_mismatch')
    check(unknown_schema=={'full_schema_explicit_unknowns_action_relevant_identity_v1'}, 'unexpected_admission_contract')
    check(bool(seen), 'zero_usable_labels')
    return dict(raw=str(raw), compact=str(compact), whole_game_split_key=key,
                existing_holdout=key in holdouts, observations=len(index), globally_complete_observations=result['complete'],
                eligible_labels=counts['eligible'], usable_unique_labels=len(seen), globally_complete_unique_labels=complete_unique,
                duplicate_labels=counts['duplicate_same_observation_decision'], opcode_counts=dict(unique_ops),
                action_argument_counts=dict(families), passed_current_loader_record_checks=not errors,
                errors=sorted(set(errors)), label_sha256=label_hash.hexdigest(),
                index_sha256=result['index_sha256'], game_level_training_eligible_flag=alignment['training_eligible'])


def run():
    started=time.time(); roots=[D/'combat_rebuild_20261016/standard_base_epoch']
    for day in ('20261022','20261023'):
        roots.extend(sorted((D/('combat_rebuild_'+day)).glob('standard_continuous_*')))
    roots.append(D/'combat_rebuild_20261025/standard_target_2000')
    old=load(W/'combat_rebuild/information_run_011/MANIFEST.json');holdouts=set(old['holdout_games'])
    attempts=[]; candidates=[]
    # Freeze the list first: records that finish during this audit belong to the next inventory.
    for root in roots:
        for raw in sorted(root.glob('lane_*/episode_*')):
            compact=raw.parent/raw.name.replace('episode_','compact_')
            rfile=raw/'RAW_COLLECTION_RESULT.json'; failure=raw/'COLLECTION_RESULT.json'
            r=load(rfile) if rfile.exists() else load(failure) if failure.exists() else {}
            natural=r.get('natural_terminal') is True
            converted=(compact/'RESULT.json').exists() and load(compact/'RESULT.json').get('completed') is True
            aligned=(compact/'ALIGNMENT.json').exists()
            row=dict(root=str(root),raw=str(raw),natural=natural,converted=converted,aligned=aligned,
                     failure=r.get('failure'),phase=r.get('phase'),finished=r.get('finished'))
            attempts.append(row)
            if natural and converted and aligned:
                candidates.append((raw,compact))
    frozen=time.time(); games=[]
    for n,(raw,compact) in enumerate(candidates):
        try:
            row=check_game(raw,compact,holdouts)
        except Exception as e:
            row=dict(raw=str(raw),compact=str(compact),passed_current_loader_record_checks=False,
                     errors=[type(e).__name__+': '+str(e)])
        games.append(row)
        if (n+1)%40==0:print(json.dumps(dict(processed=n+1,total=len(candidates),errors=sum(not g['passed_current_loader_record_checks'] for g in games))),flush=True)
    accepted={}; duplicates=[]
    for game in games:
        if not game['passed_current_loader_record_checks']:continue
        key=game['whole_game_split_key']
        if key in accepted:duplicates.append(game['compact'])
        else:accepted[key]=game
    usable=list(accepted.values());train=[g for g in usable if not g['existing_holdout']]
    ops=collections.Counter();families=collections.Counter()
    for g in train:ops.update(g['opcode_counts']);families.update(g['action_argument_counts'])
    byroot={}
    for root in roots:
        rows=[a for a in attempts if a['root']==str(root)]
        valid=[g for g in usable if Path(g['raw']).is_relative_to(root)]
        byroot[str(root)]=dict(attempts=len(rows),natural=sum(a['natural'] for a in rows),
            ready=len(valid),failed=sum(bool(a['failure']) for a in rows),
            awaiting_conversion_or_alignment=sum(a['natural'] and not(a['converted'] and a['aligned']) for a in rows))
    processes=[]
    for name in ('standard_continuous_20261022','standard_continuous_20261023b','standard_continuous_20261023c'):
        p=load(W/'combat_rebuild'/name/'PROGRESS.json')
        def alive(entry):
            try:return entry.get('create_time') is not None and abs(psutil.Process(entry['pid']).create_time()-entry['create_time'])<.01
            except psutil.Error:return False
        processes.append(dict(name=name,coordinator_alive=alive(p),raw_workers_alive=sum(alive(r) for r in p['raw'].values()),
                              offline_jobs_recorded=len(p['offline']),updated=p['updated'],worker_exit_codes={k:v['exit_code'] for k,v in p['raw'].items()}))
    summary=dict(natural_games=sum(a['natural'] for a in attempts),attempts=len(attempts),
                 completed_and_aligned_candidates=len(candidates),verified_unique_sample_source_games=len(usable),
                 usable_training_games_excluding_existing_holdout=len(train),existing_holdout_games=len(usable)-len(train),
                 newly_available_training_games=sum(g['whole_game_split_key'] not in old['train_games'] for g in train),
                 converted_observations=sum(g['observations'] for g in usable),
                 globally_complete_observations=sum(g['globally_complete_observations'] for g in usable),
                 training_unique_action_samples=sum(g['usable_unique_labels'] for g in train),
                 strict_complete_frame_training_games=sum(g['globally_complete_unique_labels']>0 for g in train),
                 strict_complete_frame_training_samples=sum(g['globally_complete_unique_labels'] for g in train),
                 game_level_training_eligible_true=sum(g['game_level_training_eligible_flag'] is True for g in usable),
                 failed_attempts=sum(bool(a['failure']) for a in attempts),
                 natural_awaiting_conversion_or_alignment=sum(a['natural'] and not(a['converted'] and a['aligned']) for a in attempts),
                 audit_errors=sum(not g['passed_current_loader_record_checks'] for g in games),duplicate_games=len(duplicates))
    report=dict(started=started,frozen_at=frozen,finished=time.time(),
                as_of_jst=datetime.fromtimestamp(frozen,timezone(timedelta(hours=9))).isoformat(),
                summary=summary,by_root=byroot,training_opcode_counts=dict(ops),training_action_argument_counts=dict(families),
                games=games,attempts=attempts,duplicate_paths=duplicates,process_snapshot=processes,
                free_disk_gib=shutil.disk_usage(D).free/1024**3,
                definition='Completed corrected Standard-vs-Standard games with authentic actor/target/causal labels accepted by current Data loader. Explicit unknown inputs preserved. Existing holdout excluded.',
                excluded='Pre-base/epoch-fix trials, old sparse/restricted-action datasets, model/script probes, unfinished conversions, failed attempts, duplicate originals and existing holdout are not counted as training games.',
                validation_scope='Every INDEX and LABELS row, frame existence/size, original REC hash, closure/index/terrain hashes, natural cleanup, actual difficulty/roles. Conversion already reloads every frame before RESULT. This inventory does not re-decompress all frames or recompile all raw facts.',
                does_not_claim='All frames complete, skill/technology mastery, or whole-game training qualification. training_eligible=false remains unchanged.',
                no_capture_control=True,no_training_started=True,no_data_deleted=True)
    assert not OUT.exists(), 'preserve previous audit'
    OUT.write_text(json.dumps(report,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print(json.dumps(dict(path=str(OUT),as_of_jst=report['as_of_jst'],summary=summary,by_root=byroot,process_snapshot=processes),ensure_ascii=False),flush=True)


if __name__=='__main__':run()
