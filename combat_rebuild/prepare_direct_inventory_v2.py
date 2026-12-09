"""Inventory all sealed corrected games, including independently recovered outputs."""
import argparse,json,time
from pathlib import Path
from .compact import W,write_json,sha
from .inventory_training_games_20261026 import check_game

ROOT=W/'combat_rebuild/train_cycle_20261026'


def run(output):
    output=Path(output)
    if output.exists():raise ValueError('inventory output already used')
    base=json.loads((ROOT/'INVENTORY.json').read_bytes())
    holdouts={g['whole_game_split_key'] for g in base['games'] if g.get('existing_holdout') and g['passed_current_loader_record_checks']}
    extras={}
    for path in sorted((ROOT/'remaining_converted').glob('*_SOURCE.json')):
        record=json.loads(path.read_bytes());extras.setdefault(record['raw'],[]).append(Path(record['output']))
    games={};aliases={};pending=[];errors=[];unsealed=[];sealed=[];examined=[]
    for attempt in base['attempts']:
        if not attempt['natural']:continue
        raw=Path(attempt['raw']);seal_path=raw/'RAW_JOURNAL_CLOSED_V94.json'
        if not seal_path.exists():
            unsealed.append(dict(raw=str(raw),reason='no_verified_raw_closure',historical_failure=attempt.get('failure')));continue
        seal=json.loads(seal_path.read_bytes())
        if seal.get('verified') is not True or not all(seal.get('cleanup',{}).values()):
            errors.append(dict(raw=str(raw),errors=['raw_seal_or_cleanup_invalid']));continue
        sealed.append(str(raw))
        choices=[raw.parent/raw.name.replace('episode_','compact_')]+extras.get(str(raw),[])
        accepted=None
        for compact in choices:
            if not all((compact/n).exists() for n in ('RESULT.json','ALIGNMENT.json','LABELS.jsonl')):continue
            if not json.loads((compact/'RESULT.json').read_bytes()).get('completed'):continue
            try:value=check_game(raw,compact,holdouts)
            except Exception as error:
                errors.append(dict(raw=str(raw),compact=str(compact),errors=[repr(error)]));continue
            if not value['passed_current_loader_record_checks']:errors.append(value);continue
            if accepted is not None:
                if (value['whole_game_split_key'],value['index_sha256'],value['label_sha256']) != (accepted['whole_game_split_key'],accepted['index_sha256'],accepted['label_sha256']):
                    raise ValueError('multiple supposedly equivalent conversions differ: '+str(raw))
            else:accepted=value
        if accepted is None:pending.append(str(raw));continue
        key=accepted['whole_game_split_key'];aliases.setdefault(key,[]).append(str(raw));games.setdefault(key,accepted)
        examined.append(dict(raw=str(raw),compact=accepted['compact'],whole_game_split_key=key))
    result=dict(schema='direct_full_source_accounting_v2',parent_inventory_sha256=sha(ROOT/'INVENTORY.json'),
        games=list(games.values()),attempts=base['attempts'],verified_sources=examined,original_replay_aliases=aliases,
        available_verified_games=len(games),available_unique_action_labels=sum(g['usable_unique_labels'] for g in games.values()),
        sealed_natural_sources=sealed,pending_sealed_sources=pending,unsealed_natural_records=unsealed,
        record_errors=errors,all_sealed_natural_sources_accounted_for=not pending and not errors,
        previous_holdouts_included_for_training=True,offline_performance_evaluation=False,
        integrity_checks_only=True,all_data_retained=True,finished=time.time())
    write_json(output,result)
    print(json.dumps(dict(path=str(output),verified=len(games),sealed=len(sealed),pending=len(pending),unsealed=len(unsealed),errors=len(errors),full_accounting=result['all_sealed_natural_sources_accounted_for'])),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();run(args.output)
