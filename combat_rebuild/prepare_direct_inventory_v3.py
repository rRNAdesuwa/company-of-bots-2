"""Account for retained 815-source cycle plus the authorized storage continuation."""
import json,time,argparse
from pathlib import Path
from .compact import sha,write_json
from .prepare_direct_inventory_v2 import run as baseline
from .inventory_training_games_20261026 import check_game
from .collection_storage_policy_v20261026 import OUT

def run(output):
    output=Path(output)
    if output.exists():raise ValueError('inventory output already used')
    continuation=json.loads((OUT/'RESULT.json').read_bytes())
    if not continuation.get('completed') or not continuation.get('all_natural_games_converted'):raise ValueError('continuation capture/conversion incomplete')
    audit=baseline(output.with_name(output.stem+'_ORIGINAL_815.json'))
    games={g['whole_game_split_key']:g for g in audit['games']}
    holdouts={k for k,g in games.items() if g.get('existing_holdout')}
    for key,raw_record in continuation['completed_games'].items():
        from .stall_control_v1.policy import require_trainable
        raw=Path(raw_record['raw'])
        require_trainable(json.loads((raw/'RAW_COLLECTION_RESULT.json').read_bytes()),raw)
        converted=continuation['converted'].get(key)
        if not converted:raise ValueError('sealed new natural game missing conversion')
        value=check_game(Path(raw_record['raw']),Path(converted['output']),holdouts)
        if value['whole_game_split_key']!=key or not value['passed_current_loader_record_checks']:
            raise ValueError('new source identity/input/action checks failed')
        if key in games:raise ValueError('new natural game duplicates prior original REC')
        games[key]=value;audit['sealed_natural_sources'].append(raw_record['raw'])
        audit['verified_sources'].append(dict(raw=value['raw'],compact=value['compact'],whole_game_split_key=key))
        audit['original_replay_aliases'][key]=[value['raw']]
        audit['attempts'].append(dict(raw=value['raw'],compact=value['compact'],natural=True,aligned=True,failure=None))
    audit.update(schema='direct_full_source_accounting_v3',games=list(games.values()),available_verified_games=len(games),
        available_unique_action_labels=sum(v['usable_unique_labels'] for v in games.values()),
        additional_storage_collection_games=len(continuation['completed_games']),
        storage_continuation_result=str(OUT/'RESULT.json'),storage_continuation_sha256=sha(OUT/'RESULT.json'),finished=time.time())
    write_json(output,audit)
    print(json.dumps(dict(verified=len(games),new=len(continuation['completed_games']),full_accounting=audit['all_sealed_natural_sources_accounted_for'])),flush=True)
    return audit
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
