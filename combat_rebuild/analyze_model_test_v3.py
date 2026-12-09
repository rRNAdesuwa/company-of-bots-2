"""Review all real callback/command evidence without treating ACK as damage."""
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .compact import sha, write_json
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import verify_roles


def analyze(root):
    root = Path(root)
    result = json.loads((root / 'RESULT.json').read_bytes())
    roles = verify_roles(result['actual_registered_players'])
    assert roles == result['roles']
    owner = roles['model_player_id']
    own = next(p for p in result['actual_registered_players'] if p['player_id'] == owner)
    assert own['human'] is True and own['ai_enabled'] is False and own['ai_is_ai_player'] is False
    first = last = None
    first_counters = last_counters = {}
    initial_squads = set()
    initial_entities = set()
    origins, movement, births, new_squads = {}, {}, {}, {}
    callbacks = 0
    for line in (root / 'CALLBACKS_V90.jsonl').open(encoding='utf8'):
        sample = json.loads(line)
        row = sample['row']
        aux = row['own_auxiliary']
        entities = {e['id']: e for e in row['entities'] if e.get('owner_id') == owner}
        squads = {s['id']: s for s in aux['squads']}
        counters = aux['player_information']['domains'].get('own_battle_statistics', {}).get('counters', {})
        available = {k: v['value'] for k, v in counters.items() if v.get('available') and isinstance(v.get('value'), (int, float))}
        if first is None:
            first = sample
            first_counters = available
            initial_entities = set(entities)
            initial_squads = set(squads)
        for ident, entity in entities.items():
            if ident not in initial_entities and ident not in births:
                births[ident] = dict(blueprint=entity['blueprint'], game_time=aux['game_time'])
        for ident, squad in squads.items():
            if ident not in initial_squads and ident not in new_squads:
                new_squads[ident] = dict(game_time=aux['game_time'], member_blueprints=sorted({entities[e]['blueprint'] for e in squad['entity_ids'] if e in entities}))
            position = squad.get('position')
            if isinstance(position, list) and len(position) == 3:
                origin = origins.setdefault(ident, position)
                movement[ident] = max(movement.get(ident, 0), math.hypot(position[0] - origin[0], position[2] - origin[2]))
        last, last_counters = sample, available
        callbacks += 1
    counts, attempted, acknowledged, rejected = Counter(), Counter(), Counter(), Counter()
    queries = defaultdict(list)
    predictions = []
    for line in (root / 'MODEL_ACTIONS.jsonl').open(encoding='utf8'):
        event = json.loads(line)
        kind = event['kind']
        counts[kind] += 1
        if kind in ('native_unconfirmed', 'model_command_ack'):
            attempted[str(event['prediction']['opcode'])] += 1
        if kind == 'model_command_ack':
            acknowledged[str(event['prediction']['opcode'])] += 1
        if kind in ('native_unconfirmed', 'binding_rejected', 'actor_input_rejected', 'stale_input_rejected'):
            rejected[str(event.get('reason', event.get('gaps', kind)))] += 1
        if 'prediction_started' in event:
            predictions.append(event['prediction_started'])
        if kind == 'information_query_result':
            response = event['response']
            queries[str(response.get('kind', response.get('request', {})))] .append(response)
    deltas = {k: last_counters[k] - v for k, v in first_counters.items() if k in last_counters}
    kills = {k: deltas.get(k) for k in ('Stats_SoldiersKilled', 'Stats_VehiclesKilled')}
    # 52 is unload, not attack. Missing counters remain unknown, never a zero.
    attacks = sum(acknowledged[str(op)] for op in (43, 47))
    proved_kills = any(v is not None and v > 0 for v in kills.values())
    game_span = last['row']['own_auxiliary']['game_time'] - first['row']['own_auxiliary']['game_time']
    wall_span = last['after'] - first['after']
    intervals = [b-a for a, b in zip(predictions, predictions[1:])]
    report = dict(schema='all_callback_model_behavior_v3', callbacks=callbacks, roles=roles,
        actual_human_model_ai_disabled=True, easy_enemy_verified=True, checkpoint=result['checkpoint'],
        censored=result.get('censored'), natural_terminal=result.get('terminal'), failure=result.get('failure'),
        attempted_opcodes=dict(attempted), acknowledged_opcodes=dict(acknowledged), events=dict(counts),
        rejected_reasons=dict(rejected), queries={k: len(v) for k, v in queries.items()},
        actual_game_seconds=game_span, callback_wall_seconds=wall_span,
        measured_simulation_speed=game_span/wall_span if wall_span > 0 else None,
        prediction_interval_median=statistics.median(intervals) if intervals else None,
        own_native_counter_deltas=deltas, confirmed_kill_deltas=kills,
        newly_observed_own_squads=new_squads, newly_observed_own_entities=births,
        maximum_squad_displacements=movement, model_attack_commands_acknowledged=attacks,
        basic_production_and_combat_observed=bool(acknowledged['3'] and new_squads and attacks and proved_kills and sum(v >= 20 for v in movement.values()) >= 2),
        acknowledged_skill_commands=sum(acknowledged[str(op)] for op in (13, 48, 86)),
        skill_execution_or_damage_proved=False, exclusive_action_effects_proved=False,
        formal_eight_test_game=False, data_retained=True, cleanup=result.get('cleanup'),
        sources={n: sha(root/n) for n in ('RESULT.json', 'MODEL_ACTIONS.jsonl', 'CALLBACKS_V90.jsonl')})
    write_json(root/'BEHAVIOR_REVIEW_V3.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    print(json.dumps(analyze(parser.parse_args().root), ensure_ascii=False))
