"""Add late converted sources without rewriting the earlier inventory."""
import json,time
from pathlib import Path
from .compact import W,write_json,sha
from .inventory_training_games_20261026 import check_game

ROOT=W/'combat_rebuild/train_cycle_20261026'


def run(output):
    output=Path(output)
    if output.exists():raise ValueError('inventory output already exists')
    base=json.loads((ROOT/'INVENTORY.json').read_bytes())
    games=[g for g in base['games'] if g['passed_current_loader_record_checks']]
    holdouts={g['whole_game_split_key'] for g in games if g['existing_holdout']}
    keys={g['whole_game_split_key'] for g in games};known_raw={g['raw'] for g in games}
    for g in games:
        path=Path(g['compact'])
        assert sha(path/'INDEX.jsonl')==g['index_sha256']
        assert sha(path/'LABELS.jsonl')==g['label_sha256']
    extra={}
    for p in (ROOT/'remaining_converted').glob('*_SOURCE.json'):
        r=json.loads(p.read_bytes());extra[r['raw']]=Path(r['output'])
    added=[];errors=[]
    for attempt in base['attempts']:
        raw=attempt['raw']
        if not attempt['natural'] or raw in known_raw:continue
        source=Path(raw);original=source.parent/source.name.replace('episode_','compact_')
        choices=[original]+([extra[raw]] if raw in extra else [])
        for compact in choices:
            if not all((compact/n).exists() for n in ('RESULT.json','ALIGNMENT.json','LABELS.jsonl')):continue
            if not json.loads((compact/'RESULT.json').read_bytes()).get('completed'):continue
            value=check_game(source,compact,holdouts)
            if not value['passed_current_loader_record_checks']:errors.append(value);break
            if value['whole_game_split_key'] not in keys:
                games.append(value);added.append(value['whole_game_split_key']);keys.add(value['whole_game_split_key'])
            known_raw.add(raw);break
    result=dict(schema='direct_full_action_training_inventory_v1',parent_inventory_sha256=sha(ROOT/'INVENTORY.json'),
        games=games,attempts=base['attempts'],newly_verified_games=added,new_errors=errors,
        available_verified_games=len(games),available_unique_action_labels=sum(g['usable_unique_labels'] for g in games),
        pending_natural_sources=[a['raw'] for a in base['attempts'] if a['natural'] and a['raw'] not in known_raw],
        previous_holdouts_included_for_training=True,offline_performance_evaluation=False,
        integrity_checks_only=True,all_data_retained=True,finished=time.time())
    write_json(output,result);print(json.dumps({k:v for k,v in result.items() if k not in ('games','attempts','pending_natural_sources','new_errors')}))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
