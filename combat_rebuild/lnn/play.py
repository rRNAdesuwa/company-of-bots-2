"""Play one natural skirmish with the frozen LTC policy and the game's Easy opponent."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import psutil
import torch

from ..compact import W
from ..actions_public_capture_v2 import bind
from ..backend_silent_v1 import open_match
from ..direct_online_v3 import DirectCapture
from ..model_audio_v1 import PRIVATE
from ..online import OnlineCapture
from ..rts_timeline_v1 import Timeline
from .corpus import digest, save_json
from .features import catalogue
from .live_view import normalize_point_view
from .policy import ReplayPolicy, load_checkpoint
from .rollout import Rollout
from .squad_policy import SquadLiquidPolicy, SquadReplayPolicy
from .verify import check_decision
from ai_live_ui_replayer_v102 import append_original
from model_capture_v109 import NaturalTerminal
from model_terminal_v117 import finish_or_validate_poll
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer, natural_result
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import submit, verify_roles


def roster(players):
    roles = verify_roles(players)
    own = next(p for p in players if p['player_id'] == roles['model_player_id'])
    enemy = next(p for p in players if p['player_id'] == roles['enemy_player_id'])
    if not (own['human'] is True and own['ai_enabled'] is False and own['ai_is_ai_player'] is False
            and own['race'] == 'soviet' and enemy['race'] == 'german' and enemy['ai_difficulty'] == 0):
        raise ValueError('Live player slots do not match the model versus Easy configuration')
    return roles


def send_prediction(policy, frame, game, row, roles, symbols, sampler, channel):
    return send_decision(policy.observe(frame, game),frame,row,roles,symbols,sampler,channel)


def send_decision(prediction, frame, row, roles, symbols, sampler, channel):
    decision = prediction['decision']
    event = dict(prediction=decision, action_probability=prediction['action_probability'],
                 completed_tick=frame['completed_tick'], input_complete=frame['input_complete'])
    if decision is None:
        return 'wait', event
    try:
        check_decision(decision, frame, roles['model_player_id'])
        action, context, transport = bind(decision, row, roles, symbols)
    except (KeyError, ValueError, TypeError) as exc:
        return 'binding_rejected', dict(event, reason=str(exc))
    game_state, tick = sampler.completion_probe()
    event.update(action=asdict(action), transport=transport, issue_tick=tick)
    if game_state != 0 or type(tick) is not int or not 0 < tick-frame['completed_tick'] <= 128:
        return 'stale_input', event
    try:
        ack = submit(channel, action, context)
    except Exception as exc:
        return 'submission_unconfirmed', dict(event, reason=str(exc))
    return 'acknowledged', dict(event, ack=ack)


def play(checkpoint, output, seed, speed, temperature, expected_sha=None, decision_seconds=None,
         inspection_seconds=None, collect_rollout=False):
    checkpoint, output = checkpoint.resolve(), output.resolve()
    weight_sha = digest(checkpoint)
    if expected_sha and weight_sha != expected_sha:
        raise ValueError('Requested checkpoint checksum differs')
    torch.set_num_threads(2)
    model = load_checkpoint(checkpoint, 'cpu')
    multi = isinstance(model,SquadLiquidPolicy)
    policy = (SquadReplayPolicy if multi else ReplayPolicy)(model,temperature,seed)
    if collect_rollout and (not multi or temperature != 1.):
        raise ValueError('Training rollouts require the sampled multi-unit policy at temperature one')
    if any(v is not None and not 0 < v <= 120 for v in (decision_seconds,inspection_seconds)):
        raise ValueError('Invalid decision or inspection interval')
    rollout = Rollout() if collect_rollout else None
    army, _ = catalogue()
    output.mkdir(parents=True, exist_ok=False)
    key = hashlib.sha256(str(output).casefold().encode()).hexdigest()[:24]
    native = PRIVATE/'lnn_matches'/key
    if native.exists():
        raise FileExistsError(native)
    options = SimpleNamespace(output=native, lane=0, speed=speed, diagnostic=True, release_receipt=None,
        commander_mode='ordinary_available', collection_only=False, takeover_candidate=False, takeover_dev=False,
        native_ready=W/'fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json',
        collector='fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector')
    counts, actions = Counter(), Counter()
    timeline = Timeline(output)
    report = dict(started=time.time(), phase='launching', checkpoint=str(checkpoint),
                  checkpoint_sha256=weight_sha, opponent='easy', seed=seed, temperature=temperature,
                  requested_speed=speed, model_training_steps=0, native_directory=str(native), outcome=None,
                  decision_seconds=decision_seconds,inspection_seconds=inspection_seconds, multi_unit=multi)
    report['public_point_view'] = 'verified_1v1_personal_or_team_ownership_v1'
    sources = [Path(__file__), *(Path(__file__).with_name(n) for n in ('policy.py','features.py','live_view.py'))]
    if multi:
        sources.extend(Path(__file__).with_name(n) for n in ('squad_policy.py','rollout.py'))
    pins = {str(p):digest(p) for p in sources}
    backend = None
    terminal = None
    last_status = 0.

    def log(kind, **data):
        append_original(output/'MODEL_ACTIONS.jsonl', dict(kind=kind, at=time.time(), **data))

    def progress(force=False):
        nonlocal last_status
        if force or time.monotonic()-last_status >= 3:
            save_json(output/'PROGRESS.json', dict(report, counts=dict(counts), actions=dict(actions),
                      game_seconds=(timeline.last or {}).get('game_seconds'), updated=time.time()))
            last_status = time.monotonic()

    progress(True)
    try:
        with open_match(options) as backend:
            adapter, session, request = (backend[k] for k in ('adapter','session','request'))
            channel, sampler = (backend['attachment'][k] for k in ('channel','sampler'))
            token = channel.expected_session_token
            initial = fresh_observer(adapter, session, expected_token=token)
            roles = roster(initial.players)
            if roles != backend['roles']:
                raise ValueError('Game session and live player roles differ')
            report.update(roles=roles, players=initial.players, native_pid=session.pid, phase='binding_player_view')
            progress(True)
            stop = threading.Event()

            def poll(timeout):
                res = adapter.poll(session, request, 1, timeout, stop)
                return finish_or_validate_poll(res, adapter=adapter, session=session, request=request, stop_event=stop,
                        sampler=sampler, token=token, roles=roles, initial=initial, record=log)

            bound = dict(backend, output=native, episode_token=token, sampler=sampler, channel=channel, poll=poll,
                         process_create_time=psutil.Process(session.pid).create_time())
            capture = DirectCapture(bound, timeline=timeline, public_catalogue=army)
            last_sequence = None
            last_inspection_tick = last_decision_tick = None
            try:
                capture.bind_owner(initial.players, pins)
                report.update(phase='model_control')
                progress(True)
                while True:
                    if (output/'STOP').exists() or (output.parent/'STOP').exists():
                        raise InterruptedError('Match stop requested')
                    capture.sample('ltc_control')
                    latest_tick = (timeline.last or {}).get('tick')
                    if (inspection_seconds is None or last_inspection_tick is None or
                            (latest_tick is not None and latest_tick-last_inspection_tick >= 8*inspection_seconds)):
                        capture.inspect_one()
                        last_inspection_tick = (timeline.last or {}).get('tick')
                    latest_tick = (timeline.last or {}).get('tick')
                    if (decision_seconds is not None and last_decision_tick is not None and latest_tick is not None
                            and latest_tick-last_decision_tick < 8*decision_seconds):
                        time.sleep(.02)
                        continue
                    # Read the exact admitted training frame before DirectCapture's MoE-specific transform.
                    value = OnlineCapture.input(capture)
                    if value is None:
                        counts['missing_input'] += 1
                        progress()
                        continue
                    frame, _, source = value
                    seq = source.frame['sequence']
                    if seq == last_sequence:
                        counts['same_observation'] += 1
                        progress()
                        continue
                    if last_sequence is not None and seq < last_sequence:
                        raise ValueError('Game observation sequence regressed')
                    last_sequence = seq
                    if decision_seconds is not None and last_decision_tick is not None and (
                            frame['completed_tick']-last_decision_tick < 8*decision_seconds):
                        continue
                    last_decision_tick = frame['completed_tick']
                    frame, point_ownership = normalize_point_view(frame,source.observer_row,roles)
                    before = time.time()
                    if source.after['after'] > before:
                        raise ValueError('Decision started before the observation completed')
                    predictions = policy.observe_many(frame,token) if multi else [policy.observe(frame,token)]
                    if rollout is not None:
                        rollout.add(frame,seq,policy.rollout)
                    counts['policy_observations'] += 1
                    if len(predictions)>1:
                        counts['multi_unit_observations'] += 1
                    for prediction in predictions:
                        status,event = send_decision(prediction,frame,source.observer_row,roles,army.symbols,sampler,channel)
                        counts['predictions'] += 1
                        counts[status] += 1
                        identity = counts['predictions']
                        if status == 'acknowledged':
                            actions[event['action']['name']] += 1
                        event.update(decision_id=identity, native_sequence=seq, observer_seq=source.observer_row['seq'],
                                     observer_row_sha256=frame['observer_row_sha256'], inference_started=before,
                                     public_point_ownership=point_ownership)
                        log(status, **event)
                        timeline.decision(identity, event['prediction'], source.observer_row, status=status,
                                          details=dict(issue_tick=event.get('issue_tick'), native_sequence=seq))
                    progress()
            except NaturalTerminal:
                obs = bound['terminal_observation']
                terminal = natural_result(obs, roles, model_acknowledgements=counts['acknowledged'],
                                          sampled_frames=timeline.counts['callbacks'], roles_unchanged=True,
                                          native_poll_terminal=True)
                save_json(output/'TERMINAL.json', dict(result=terminal, observation=asdict(obs)))
                log('natural_terminal', **terminal)
        integrity = backend['native_trace_integrity']
        if not (all(backend['cleanup'].values()) and integrity['verified'] and
                digest(checkpoint) == weight_sha and all(digest(p) == h for p,h in pins.items())):
            raise ValueError('Match evidence or fixed policy verification failed')
        if not (terminal and terminal['natural_model_game_qualified'] and counts['acknowledged'] > 0 and
                terminal['model_win'] != terminal['model_loss']):
            raise ValueError('Completed match lacks a verified model-operated natural result')
        if rollout is not None:
            report['rollout'] = rollout.commit(output/'ROLLOUT.npz')
        report.update(phase='finished', outcome='win' if terminal['model_win'] else 'loss',
                      terminal=terminal, native_trace_sha256=integrity['sha256'], cleanup=backend['cleanup'])
    except BaseException as exc:
        report.update(phase='interrupted' if isinstance(exc, InterruptedError) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        timeline.finish(terminal)
        if timeline.last and timeline.first:
            first, last = timeline.first['counters'], timeline.last['counters']
            report['battle_counter_changes'] = {k:v-first[k] for k,v in last.items()
                                                if isinstance(v, (float,int)) and isinstance(first.get(k), (float,int))}
        report.update(finished=time.time(), counts=dict(counts), actions=dict(actions),
                      game_seconds_at_last_callback=(timeline.last or {}).get('game_seconds'), source_pins=pins)
        save_json(output/'RESULT.json', report)
        progress(True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--sha256')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261119)
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--speed', type=int, choices=(1,8,16), default=8)
    parser.add_argument('--decision-seconds',type=float)
    parser.add_argument('--inspection-seconds',type=float)
    parser.add_argument('--collect-rollout',action='store_true')
    args = parser.parse_args()
    result = play(args.checkpoint, args.output, args.seed, args.speed, args.temperature, args.sha256,
                  args.decision_seconds,args.inspection_seconds,args.collect_rollout)
    print(json.dumps({k:result[k] for k in ('outcome','counts','actions','game_seconds_at_last_callback')}), flush=True)
