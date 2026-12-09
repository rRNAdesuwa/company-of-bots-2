"""Summarize verified natural LTC skirmishes and match movement orders to later player observations."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from ..actions import DECODER
from .corpus import digest, save_json
from .features import TICKS_PER_SECOND, loads
from .live_view import team_relation
from .play import roster


def lines(path):
    with path.open('rb') as stream:
        for line in stream:
            yield json.loads(line)


def matched_destinations(timeline, commands):
    latest_squad_order = {}
    matched = {}
    for event in lines(timeline):
        index = event.get('decision_id')
        record = commands.get(index)
        if record is None:
            continue
        action = record['action']
        actor = action['actor_id']
        if DECODER.actor_kind_for_opcode(record['prediction']['opcode']) != 'squad':
            continue
        if event['kind'] == 'decision':
            latest_squad_order[actor] = index
            continue
        if (event['kind'] != 'action_followup' or latest_squad_order.get(actor) != index or index in matched
                or record['kind'] != 'acknowledged' or event['tick'] <= record['issue_tick']
                or action['name'] not in ('move','reverse','move_facing','reverse_facing','attack_move')):
            continue
        target = action['position'][::2]
        for change in event['events']:
            if change['type'] != 'actor_destination' or change['after'] is None:
                continue
            distance = math.dist(change['after'][::2], target)
            if distance <= 5 and (change['before'] is None or math.dist(change['before'][::2], target) > 5):
                matched[index] = dict(decision=index, actor=actor, issue_tick=record['issue_tick'],
                                      observation_tick=event['tick'], distance_to_requested_destination=distance)
                break
    return list(matched.values())


def public_objectives(callbacks, commands, roles):
    if not callbacks.is_file():
        return dict(available=False)
    by_observation = {}
    for cmd in commands.values():
        if cmd["kind"]=="acknowledged" and cmd["prediction"]["opcode"]==42:
            by_observation.setdefault(cmd["observer_seq"],[]).append(cmd)
    previous,pending,types,starting_relation = {},{},Counter(),Counter()
    first_vp = first_vp_order = None
    changes = []
    with callbacks.open("rb") as stream:
        for line in stream:
            row = loads(line)["row"]
            tick = row["sample_completed_world_ticks"]
            aux = row["own_auxiliary"]
            if aux["observer_player_id"]!=roles["model_player_id"]:
                raise ValueError("Public point observations changed player")
            view = aux["player_information"]["domains"]["player_view_v23"]
            points = {p["runtime_entity_id"]:p for p in view.get("public_points",[])}
            for identity,pt in points.items():
                relation = team_relation(pt,roles)
                if pt["kind"]=="victory" and relation=="own_team" and first_vp is None:
                    first_vp = tick/TICKS_PER_SECOND
                if relation=="own_team" and previous.get(identity) in ("neutral","opposing_team"):
                    recent = [c for c in pending.get(identity,[]) if 0<tick-c["issue_tick"]<=90*TICKS_PER_SECOND]
                    if recent:
                        last = recent[-1]
                        changes.append(dict(kind=pt["kind"],target_id=identity,decision=last["decision_id"],
                                            issue_tick=last["issue_tick"],owned_at_tick=tick))
                        pending[identity] = [c for c in pending[identity] if c["issue_tick"]>=tick]
                if relation:
                    previous[identity] = relation
            for cmd in by_observation.get(row["seq"],[]):
                target = cmd["prediction"]["target_id"]
                pt = points.get(target)
                kind = pt["kind"] if pt else "unknown"
                relation = team_relation(pt,roles) if pt else None
                types[kind] += 1
                starting_relation[relation or "unknown"] += 1
                if kind=="victory" and first_vp_order is None:
                    first_vp_order = cmd["issue_tick"]/TICKS_PER_SECOND
                if relation in ("neutral","opposing_team"):
                    pending.setdefault(target,[]).append(cmd)
    return dict(available=True,acknowledged_capture_orders=sum(types.values()),by_point_type=dict(types),
                by_prior_ownership=dict(starting_relation),first_victory_order_seconds=first_vp_order,
                first_observed_own_victory_seconds=first_vp,orders_followed_by_public_ownership=changes,
                ownership_followup_seconds=90,exclusive_attribution=False)


def score_game(directory, result):
    native = Path(result['native_directory'])
    lifecycle = json.loads((native/'NATIVE_LIFECYCLE.json').read_bytes())
    trace = lifecycle['native_trace_integrity']
    if not (trace['verified'] and all(lifecycle['cleanup'].values()) and
            trace['sha256'] == result['native_trace_sha256'] == digest(Path(trace['path']))):
        raise ValueError('Closed native match trace differs')
    receipt = json.loads((directory/'TERMINAL.json').read_bytes())
    terminal, observation = receipt['result'], receipt['observation']
    roles = roster(result['players'])
    if not (roles == result['roles'] == roster(observation['observer_players']) and
            result['model_training_steps'] == 0 and observation['pid'] == result['native_pid'] and
            terminal['natural_model_game_qualified'] and terminal['effective_terminal_reason'] == 'natural'):
        raise ValueError('Unverified model-controlled natural match')
    statuses = Counter()
    commands = {}
    counts = Counter()
    submission_errors = Counter()
    observation_ticks = {}
    proof = None
    for row in lines(directory/'MODEL_ACTIONS.jsonl'):
        if row['kind'] == 'terminal_boundary':
            proof = row['resolution']['proofs'][-1]
        if 'decision_id' not in row:
            continue
        statuses[row['kind']] += 1
        observation_ticks[row['native_sequence']] = row['completed_tick']
        if row['kind'] not in ('acknowledged','submission_unconfirmed'):
            continue
        index = row['decision_id']
        if index in commands or not 0 < row['issue_tick']-row['completed_tick'] <= 128:
            raise ValueError('Duplicate or stale live game order')
        commands[index] = row
        if row['kind'] == 'acknowledged':
            ack = row['ack']
            if not (row['action']['player_id'] == roles['model_player_id'] and
                    ack['action'] == row['action'] and ack['ack']['status'] == 'ok'):
                raise ValueError('Game command acknowledgement differs from the model order')
            counts[row['action']['name']] += 1
        else:
            submission_errors[row['reason']] += 1
    if not (proof and proof['verified'] and proof['pid'] == observation['pid'] and
            proof['winner_team'] == terminal['winner_team'] == observation['winner_team'] and
            proof['winner_source'] == observation['winner_source'] and
            proof['observer']['tickers'] == observation['team_tickers'] and
            statuses.total() == result['counts']['predictions'] and counts == result['actions'] and
            counts.total() == terminal['model_command_acknowledgements'] > 0):
        raise ValueError('Game winner, score or command accounting differs')
    won = proof['winner_team'] == roles['model_team']
    if won != terminal['model_win'] or ('win' if won else 'loss') != result['outcome']:
        raise ValueError('Model side incorrectly credited')
    dest = matched_destinations(directory/'RTS_TIMELINE.jsonl', commands)
    counters = result['battle_counter_changes']
    tickets = proof['observer']['tickers']
    replay = Path(observation['replay'])
    tick_values = list(observation_ticks.values())
    intervals = [(b-a)/TICKS_PER_SECOND for a,b in zip(tick_values,tick_values[1:])]
    return dict(match=directory.name, seed=result['seed'], win=won, map_id=observation['map_id'],
                model_tickets=tickets[roles['model_team']-1], enemy_tickets=tickets[roles['enemy_team']-1],
                game_seconds=proof['native_tick']/TICKS_PER_SECOND, actions=dict(counts),
                acknowledged=counts.total(), decision_statuses=dict(statuses),
                submission_errors=dict(submission_errors),
                infantry_killed=counters.get('Stats_SoldiersKilled'), infantry_lost=counters.get('Stats_InfantryLost'),
                movement_destinations_matched=len(dest), movement_observations=dest,
                decision_observations=len(tick_values),median_decision_interval_seconds=median(intervals) if intervals else None,
                objective_play=public_objectives(native/'CALLBACKS_V90.jsonl',commands,roles),
                requested_speed=result.get('requested_speed'),decision_seconds=result.get('decision_seconds'),
                inspection_seconds=result.get('inspection_seconds'),public_point_view=result.get('public_point_view'),
                result_path=str(directory/'RESULT.json'), replay=str(replay), replay_sha256=digest(replay),
                checkpoint_sha256=result['checkpoint_sha256'], temperature=result['temperature'])


def score(root, expected_games):
    rows, failures, pending = [], [], []
    for directory in sorted(root.glob('game_*')):
        if not directory.is_dir():
            continue
        marker = directory/'RESULT.json'
        if not marker.exists():
            pending.append(directory.name)
            continue
        result = json.loads(marker.read_bytes())
        if result['phase'] != 'finished':
            failures.append(dict(attempt=directory.name, phase=result['phase'], error=result.get('error')))
            continue
        if digest(Path(result['checkpoint'])) != result['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint differs')
        rows.append(score_game(directory, result))
    settings = {tuple(r[k] for k in ('checkpoint_sha256','map_id','temperature','requested_speed',
                                     'decision_seconds','inspection_seconds','public_point_view')) for r in rows}
    if len(settings) > 1 or len({r['seed'] for r in rows}) != len(rows):
        raise ValueError('Results from different test conditions or a repeated seed')
    if expected_games is not None and (len(rows) != expected_games or pending):
        raise ValueError(f'Expected {expected_games} completed games, found {len(rows)}, pending {pending}')
    wins = sum(r['win'] for r in rows)
    report = dict(opponent='Easy', controller='frozen_ltc_policy', games=len(rows), wins=wins,
                  losses=len(rows)-wins, win_rate=wins/len(rows) if rows else None, matches=rows,
                  technical_attempts=failures, pending=pending, acknowledged=sum(r['acknowledged'] for r in rows),
                  movement_destinations_matched=sum(r['movement_destinations_matched'] for r in rows))
    save_json(root/'SCORECARD.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--expected-games', type=int)
    args = parser.parse_args()
    report = score(args.run.resolve(), args.expected_games)
    print(json.dumps({k:v for k,v in report.items() if k != 'matches'}))
