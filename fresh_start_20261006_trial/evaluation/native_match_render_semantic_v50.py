"""Unreleased player-view successor; preserve natural return and failure rules.

No launch, production publication or policy update occurs on import. Full
player observation replay and exact cleanup are additional training gates.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time

from .controlled_resources import require, validate_binding
from .predicted_commands_player_view_v23 import bind_prediction, submit
from .predicted_commands_recovery_v21 import verify_roles
from .sampler_adapter import attach_controlled_probe
from .native_match_bc_v2_sampling import append, fresh_observer, observed_effect, natural_result
from ..reward.runtime_v1.frame_adapter import RewardFrameAdapter
from ..reward.v2.reward import TerminalEvidence
from ..reward.recovery_v13.runtime import validate_config, make_reward, make_technology_reward
from .own_battle_metrics_v2 import ObservationSeries
from .match_time_policy_v1 import validate_match_budget, check_match_lifetime

BASIC_OPS = (3, 38, 39, 42, 43, 44, 47, 54, 79)
SCHEMA = "render_semantic_runtime_trajectory_v50"
from .disk_trajectory_store_render_semantic_v50 import Store, EventTail


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def write_json(path, value):
    with Path(path).open("xb") as f:
        f.write(json_bytes(value)); f.flush(); os.fsync(f.fileno())


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Trajectory:
    def __init__(self, output, *, token, roles, source_hashes, reward_config=None, diagnostic_only=False, production_count=32):
        import numpy as np
        self.np = np
        self.output, self.token, self.roles = Path(output), token, roles
        self.source_hashes = source_hashes
        self.reward_config = reward_config
        self.production_count = production_count
        self.rows = Store(self.output, np, production_count)
        self.events = EventTail(self.output / 'reward_events_complete.jsonl')
        self.identity = None
        self.unassigned_reward = 0.
        self.boundary_proved = True
        self.own_observations = ObservationSeries(roles['model_player_id'])
        require(type(diagnostic_only) is bool, 'typed diagnostic exclusion')
        self.diagnostic_only = diagnostic_only

    def add(self, predicted, row, reference):
        np = self.np
        decision = predicted.get("rl_decision")
        require(isinstance(decision, dict), "predictor has no RL decision; not reward-training compatible")
        action = decision.get("action", {})
        op, actor = action.get("opcode_index"), action.get("actor")
        require(type(op) is int and 0 <= op < len(BASIC_OPS) and type(actor) is int and 0 <= actor < 192,
                "RL categorical action invalid")
        require(predicted["prediction"]["opcode"] == BASIC_OPS[op] and predicted["prediction"]["actor"] == actor,
                "RL decision differs from submitted model prediction")
        require(decision.get("opcode_temperature") == .65 and decision.get("actor_temperature") == .75,
                "RL temperatures differ from winning sampling contract")
        version, checkpoint = decision.get("policy_version"), decision.get("checkpoint_sha256")
        require(type(version) is int and version >= 0 and isinstance(checkpoint, str) and
                re.fullmatch(r"[0-9a-f]{64}", checkpoint), "RL epoch/checkpoint missing")
        identity = {"policy_version": version, "checkpoint_sha256": checkpoint,
                    "opcode_temperature": .65, "actor_temperature": .75}
        require(self.identity is None or self.identity == identity, "policy changed within one episode")
        oldprob, value = decision.get("old_log_probability"), decision.get("value")
        require(all(type(v) in (int, float) and math.isfinite(v) for v in (oldprob, value)) and oldprob <= 1e-6,
                "RL log probability/value invalid")
        frame = predicted["frame"]
        require(frame.get("sample") == row["world_ticks"] and frame.get("complete") == row["sample_completed_world_ticks"],
                "RL frame is not this completed causal observation")
        specs = {"features": ((192, 24), np.float32), "blueprints": ((192,), np.int64),
                 "present": ((192,), np.bool_), "actor_types": ((192,), np.int64), "scalar": ((16,), np.float32), "construction_actor": ((192,),np.bool_), "reserved_actor": ((192,),np.bool_), "retreat_actor": ((192,),np.bool_)}
        copied = {}
        for key, (shape, dtype) in specs.items():
            original = np.asarray(frame[key])
            require(original.shape == shape and original.dtype.kind in
                    ("b" if key in ("present","construction_actor","reserved_actor","retreat_actor") else "iu" if key in ("blueprints", "actor_types") else "fiu"),
                    "RL frame shape/dtype mismatch: " + key)
            array = original.astype(dtype, copy=True)
            require(np.isfinite(array).all(), "RL nonfinite frame: " + key)
            copied[key] = array
        view_context=np.asarray(frame['render_semantic_context'])
        require(view_context.shape==(192,) and view_context.dtype==np.float32 and
                np.isfinite(view_context).all(),'invalid player-view context')
        copied['render_semantic_context']=view_context.copy()
        copied['public_point_target']=np.asarray([
            key[0]=='entity' and key[1] in frame['public_point_bindings']
            for key in frame['keys']]+[False]*(192-len(frame['keys'])),dtype=np.bool_)
        require(copied['public_point_target'].any(),'no native public objective targets')
        require(np.isfinite(np.float32(oldprob)) and np.isfinite(np.float32(value)), "RL f32 scalar overflow")
        full_support = np.asarray(frame['production_support'])
        production_actor = np.asarray(frame['production_actor'])
        production_index = action.get('production_index')
        require(full_support.shape == (192,self.production_count) and full_support.dtype.kind == 'b'
                and production_actor.shape == (192,) and production_actor.dtype.kind == 'b'
                and np.array_equal(production_actor,full_support.any(axis=-1)), 'production support/frame mismatch')
        require(type(production_index) is int and 0 <= production_index < self.production_count,
                'recorded production index out of range')
        require(op != 0 or full_support[actor,production_index], 'sampled production is outside native support')
        require(op != 0 or predicted['prediction']['production'] == production_index, 'production prediction differs from sampled action')
        require(op == 0 or production_index == 0, 'nonproduction action must use neutral production index')
        weights=np.asarray(frame['production_weights'])
        require(weights.shape==(self.production_count,) and weights.dtype==np.float32 and np.isfinite(weights).all() and (weights>0).all(), 'production weights frame/type/value')
        copied['production_weights']=weights.copy()
        copied.update(production_actor=production_actor.copy(), production_support=full_support[actor].copy() if op==0 else np.zeros(self.production_count,dtype=np.bool_),
                      production_index=production_index)
        copied.update(opcode_index=op, actor=actor, old_log_probability=float(oldprob), value=float(value))
        self.identity = identity
        self.rows.add(copied, {"index": len(self.rows), "frame": reference, "native_accepted": False,
                              "outcome": "decision_recorded", "effect_verified": False})
        return len(self.rows) - 1

    def credit(self, result, reference):
        index = len(self.rows) - 1
        self.events.append({"decision_index": index if index >= 0 else None, "frame": reference, **result})
        if index < 0:
            self.unassigned_reward += result["reward"]
        else:
            self.rows.credit(result["reward"], result.get("dt_game_seconds", 0.))

    def outcome(self, index, name, **fields):
        self.rows.outcome(index, name, fields)

    def persist(self, *, terminal, qualified, truncated, guard, failure=None):
        np = self.np
        count = len(self.rows)
        require(not qualified or count > 0, "empty/no-RL trajectory cannot train")
        guard()
        path = self.output / "trajectory.npz"
        array_specs = self.rows.write_npz(path, qualified, guard)
        require(path.stat().st_size <= 512 * 1024 * 1024, "trajectory compressed NPZ storage cap after terminal")
        event_storage = self.events.finish()
        digest = file_sha(path)
        guard()
        metadata = {"schema": SCHEMA, "count": count, "trajectory_npz": str(path), "trajectory_sha256": digest,
                    "episode_token": self.token, "roles": self.roles, "terminal": terminal,
                    "natural_model_game_qualified": bool(qualified), "training_eligible": False,
                    "player_view_replay_and_root_cleanup_required": True,
                    "diagnostic_only": self.diagnostic_only,
                    "no_native_own_AI": True, "truncated": bool(truncated), "failure": failure,
                    "causal_frame_binding_proved": True, "strict_past_observation_proved": True,
                    "source_hashes": self.source_hashes, **(self.identity or {}),
                    "reward_config": self.reward_config,
                    "terminal_source_sha256": next((e["frame"]["terminal_source_sha256"] for e in reversed(self.events)
                                                     if "terminal_source_sha256" in e["frame"]), None),
                    "reward_assignment": "each later completed frame credits preceding actual decision; terminal credits last decision",
                    "decision_outcomes": self.rows.outcome_tail(), "reward_events": list(self.events),
                    "reward_event_storage": event_storage,
                    "decision_outcomes_omitted": max(0, count-len(self.rows.outcome_tail())),
                    "recording_storage": "bounded_sqlite_spool_and_streamed_standard_npz",
                    "unassigned_predecision_reward": self.unassigned_reward,
                    "array_specs": array_specs,
                    "failure_precedence": "TRAJECTORY_FAILED.json overrides partial NPZ/metadata; root natural return and shutdown required",
                    "native_acceptance_is_not_effect_verification": True,
                    "terminal_after_last_callback_dt_unobserved": True,
                    "observation_extension": "own_resource_battle_series_v1",
                    "own_resource_battle_observations": self.own_observations.finish()}
        self.rows.close()
        metadata['private_spool'] = {'path': str(self.rows.path), 'sha256': file_sha(self.rows.path),
                                    'training_eligible': False, 'purpose': 'complete retained decision and outcome evidence'}
        require(len(json_bytes(metadata)) <= 64*2**20, 'canonical trajectory metadata storage cap after terminal')
        write_json(self.output / "trajectory.json", metadata)
        guard()
        return str(path), str(self.output / "trajectory.json")


def run_match(adapter, session, request, predictor, *, output, vocabularies, blueprint_paths, player_journal,
              wall_budget_seconds=None, episode=0, stop_event=None, decision_game_seconds=1.0, diagnostic_only=False, reward_config=None):
    wall_budget_seconds = validate_match_budget(wall_budget_seconds, diagnostic_only=diagnostic_only)
    require(decision_game_seconds > 0, "positive decision spacing required")
    from .player_observation_journal_v50 import PlayerObservationJournal
    require(isinstance(player_journal,PlayerObservationJournal),'complete player observation journal required')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    require(not any((output/name).exists() for name in ("model_actions.jsonl", "trajectory.npz", "trajectory.json", "TRAJECTORY_FAILED.json")),
            "rollout namespace already consumed; no retry")
    started, counts = time.monotonic(), Counter()
    stop_event = stop_event or threading.Event()
    def guard():
        check_match_lifetime(started, time.monotonic(), wall_budget_seconds, stop_event)
    observer = fresh_observer(adapter, session)
    roles = verify_roles(observer.players)
    attachment = attach_controlled_probe(adapter, session, owner=roles["model_player_id"], episode=episode)
    sampler, channel, token = attachment["sampler"], attachment["channel"], attachment["episode_token"]
    fa = RewardFrameAdapter(token=token, roles=roles, players=observer.players)
    rawteams = (fa.binding.model_team_zero_based, fa.binding.enemy_team_zero_based)
    initial = [observer.initial_tickers[i] for i in rawteams]
    require(all(type(v) is int and v > 0 for v in initial) and initial[0] == initial[1], "verified initial VP target missing")
    reward_config = validate_config(reward_config)
    reward = make_reward(token=token, roles=fa.binding, initial_tickets=initial[0], config=reward_config)
    paths = (Path(__file__), Path(__file__).with_name("disk_trajectory_store_render_semantic_v50.py"), Path(__file__).with_name('player_observation_journal_v50.py'), Path(__file__).parents[1]/"reward/runtime_v1/frame_adapter.py",
             Path(__file__).parents[1]/"reward/v2/reward.py", Path(__file__).with_name("native_match_bc_v2_sampling.py"),
             Path(__file__).with_name("controlled_resources.py"), Path(__file__).with_name("predicted_commands_player_view_v23.py"), Path(__file__).with_name("production_recovery_v1.py"), Path(__file__).with_name("army_composition_v20.py"), Path(__file__).parents[1]/"scar/production_recovery_v1.scar", Path(__file__).parents[1]/"scar/recovery_commander_v16.scar", Path(__file__).with_name("technology_v6.py"), Path(__file__).parents[1]/"reward/recovery_v13/runtime.py", Path(__file__).parents[1]/"scar/tech_construction_v4.scar",
             Path(__file__).with_name("match_time_policy_v1.py"), Path(__file__).with_name("own_battle_metrics_v2.py"), Path(__file__).parents[1]/"scar/own_battle_metrics_v2.scar")
    source_hashes = {str(p): file_sha(p) for p in paths}
    trace = Trajectory(output, token=token, roles=roles, source_hashes=source_hashes,
                       reward_config=reward_config,
                       diagnostic_only=diagnostic_only, production_count=len(vocabularies["production"]))
    from .technology_v6 import observation
    from .production_recovery_v1 import observation as production_observation
    technology_reward=make_technology_reward(config=reward_config)
    pending, last_complete, next_decision, terminal = [], -1, -1., None
    next_production_observation = -1.
    ledger = output/"model_actions.jsonl"
    try:
        with ledger.open("x", encoding="utf-8", newline="\n") as stream:
            append(stream, {"kind":"model_control_registration", "session":asdict(session), "roles":roles,
                            "episode_token":token, "native_own_AI_disabled":True,
                            "reward_config":reward_config, "source_hashes":source_hashes})
            while True:
                guard()
                poll = adapter.poll(session, request, episode, .10, stop_event)
                require(not poll.failure, f"native poll failed: {poll.failure}")
                current = fresh_observer(adapter, session, expected_token=token)
                require(verify_roles(current.players, roles["model_player_id"]) == roles, "reward rollout roles changed")
                row = sampler.last_completed_state_row
                new_row = row is not None and row.get("sample_completed_world_ticks", -1) > last_complete
                active_row = new_row and row.get("game_state") == 0
                reference = None
                if active_row:
                    rf, reference = fa.convert(row)
                    trace.own_observations.add(row, reference)
                    last_complete = row["sample_completed_world_ticks"]
                    counts["sampled_frames"] += 1
                    rr = reward.step(rf)
                    trace.credit(rr, reference)
                    battle_reward = reward.observe_battle(trace.own_observations.last)
                    trace.credit(battle_reward, reference)
                    append(stream, {"kind":"native_battle_reward", "frame":reference, **battle_reward})
                    domain=observation(row,roles['model_player_id'])
                    append(stream,{'kind':'own_technology_observation','frame':reference,'domain':domain})
                    if rf.game_time >= next_production_observation:
                        append(stream, {'kind':'production_domain_observation', 'frame':reference,
                            'domain':production_observation(row, roles['model_player_id'])})
                        next_production_observation = rf.game_time + 30.
                    for tech_event in technology_reward.step(domain,rf.game_time,reference):
                        trace.credit(tech_event,reference)
                        append(stream,{"kind":"technology_completion_reward",**tech_event})
                    append(stream, {"kind":"reward_frame", "frame":reference, **rr})
                    clock = rf.game_time
                    retained = []
                    for action, before, receipt in pending:
                        effect = observed_effect(before, row, action)
                        if effect["native_change_observed"]:
                            counts["native_changes_observed"] += 1
                            append(stream, {"kind":"native_effect_observation", "receipt_sequence":receipt["ack"]["sequence"],
                                            "action":asdict(action), "frame_sequence":row["seq"], **effect})
                        elif clock - before["own_auxiliary"]["game_time"] < 120:
                            retained.append((action, before, receipt))
                    pending = retained
                if poll.terminal:
                    terminal = natural_result(poll.observation, roles, model_acknowledgements=counts["acknowledged"],
                        sampled_frames=counts["sampled_frames"], roles_unchanged=True, native_poll_terminal=True)
                    require(terminal["natural_model_game_qualified"] is True, "unqualified terminal cannot train")
                    require(len(trace.rows) > 0, "natural result has no RL decisions; cannot train")
                    terminal["winner_player_id"] = roles["model_player_id"] if terminal["winner_team"] == roles["model_team"] else roles["enemy_player_id"]
                    evidence = {"terminal":terminal, "episode_token":token, "roles":roles,
                                "observer_sequence":current.sequence, "poll_terminal":True,
                                "source":terminal["winner_source"], "source_hashes":source_hashes}
                    evidence_sha = hashlib.sha256(json_bytes(evidence)).hexdigest()
                    rr = reward.finish(TerminalEvidence(token, roles["model_player_id"], roles["model_team"], roles["enemy_team"],
                        terminal["winner_team"], True, terminal["winner_source"], evidence_sha))
                    trace.credit(rr, {"terminal_source_sha256":evidence_sha})
                    append(stream, {"kind":"terminal", **terminal, "reward":rr, "terminal_evidence":evidence,
                                    "terminal_source_sha256":evidence_sha})
                    break
                if not active_row:
                    counts["invalid_or_duplicate_frames"] += 1
                    continue
                if clock < next_decision:
                    continue
                next_decision = clock + decision_game_seconds
                predicted = predictor(row, None)
                observation_index=player_journal.add(predicted)
                append(stream,dict(kind='player_observation_recorded',observation_index=observation_index,
                                   frame_sequence=row['seq'],completed_tick=last_complete))
                if predicted.get("wait") is True:
                    counts["model_waits"] += 1
                    append(stream, {"kind":"model_wait", "frame_sequence":row["seq"], "sampling":predicted.get("sampling")})
                    continue
                index = trace.add(predicted, row, reference)  # Before binding/native rejection: real sampled action.
                counts["model_attempts"] += 1
                if predicted['prediction']['opcode'] == 3:
                    append(stream, {'kind':'production_policy_choice', 'decision_index':index,
                        'production_index':predicted['rl_decision']['action']['production_index'],
                        'actor_index':predicted['prediction']['actor'],
                        'support_audit':predicted.get('production_audit'),
                        'resolved_production':predicted.get('resolved_production')})
                try:
                    action, context, bound = bind_prediction(predicted["prediction"], predicted["frame"], row,
                        roles, vocabularies, blueprint_paths)
                except (KeyError, ValueError, TypeError) as exc:
                    counts["prediction_rejected"] += 1
                    trace.outcome(index, "binding_rejected", reason=str(exc))
                    append(stream, {"kind":"prediction_rejected", "decision_index":index, "frame_sequence":row["seq"], "reason":str(exc)})
                    continue
                emit_state, emit_tick = sampler.completion_probe()
                if emit_state != 0 or type(emit_tick) is not int or emit_tick <= last_complete:
                    counts["emission_boundary_rejected"] += 1
                    trace.outcome(index, "emission_boundary_rejected", emit_tick=emit_tick)
                    append(stream, {"kind":"emission_boundary_rejected", "decision_index":index,
                                    "frame_completed_tick":last_complete, "emit_tick":emit_tick})
                    continue
                try:
                    receipt = submit(channel, action, context)
                except Exception as exc:
                    counts["native_rejected"] += 1
                    trace.outcome(index, "native_rejected", reason=str(exc))
                    append(stream, {"kind":"native_command_rejected", "decision_index":index, "action":asdict(action),
                                    "binding":bound, "reason":str(exc)})
                    continue
                if predicted['prediction']['opcode']==79:
                    actor_id=int(predicted['frame']['keys'][predicted['prediction']['actor']][1])
                    proposal=next(p for p in predicted['frame']['technology']['proposals'] if p['actor_id']==actor_id)
                    technology_reward.submitted(proposal,clock,receipt['ack']['sequence'],index)
                    predictor.construction_submitted(proposal,clock,receipt['ack']['sequence'])
                counts["acknowledged"] += 1
                trace.outcome(index, "native_acknowledged", native_accepted=True, receipt_sequence=receipt["ack"]["sequence"])
                append(stream, {"kind":"model_command_ack", "decision_index":index, "frame_sequence":row["seq"],
                    "frame_completed_tick":last_complete, "native_emit_before_tick":emit_tick,
                    "prediction":predicted["prediction"], "rl_decision":predicted["rl_decision"], "binding":bound, "receipt":receipt})
                pending.append((action, row, receipt)); pending = pending[-128:]
            guard()
        require(all(file_sha(p) == source_hashes[str(p)] for p in paths), "rollout source changed during episode")
        npz, metadata = trace.persist(terminal=terminal, qualified=True, truncated=False, guard=guard)
        journal_receipt=player_journal.close()
        return {"schema":"finite_model_native_reward_match_v1", "roles":roles, "counts":dict(counts),
                "terminal":terminal, "action_ledger":str(ledger), "trajectory_npz":npz, "trajectory_metadata":metadata,
                "policy_input_contract":"causal_player_view_v23_plus_pre_raster_display_semantics_v50", "no_native_own_AI":True, "training_eligible":False,
                "player_observation_journal":journal_receipt,"independent_full_replay_and_cleanup_pending":True,
                "diagnostic_only":diagnostic_only,
                "native_model_effects_all_verified":False, "actual_native_16x_proved":False,
                "match_time_limit_seconds":wall_budget_seconds, "natural_terminal_only":not diagnostic_only,
                "elapsed_wall_seconds":time.monotonic()-started}
    except BaseException as exc:
        # Preserve partial trace, no terminal loss for timeout/failure. FAILED
        # overrides even a visible partial NPZ/JSON after persistence failure.
        reason = f"{type(exc).__name__}: {exc}"
        partial_error = None
        try:
            if not reward.closed:
                trace.credit(reward.truncate(reason), {"truncated":True})
            if not (output/"trajectory.npz").exists():
                trace.persist(terminal=terminal, qualified=False, truncated=True, guard=lambda:None, failure=reason)
        except BaseException as persist_exc:
            partial_error = f"{type(persist_exc).__name__}: {persist_exc}"
        try:
            write_json(output/"TRAJECTORY_FAILED.json", {"schema":SCHEMA+"_failed", "training_eligible":False,
                "failure":reason, "partial_persistence_error":partial_error, "count":len(trace.rows),
                "natural_terminal_claim_does_not_override_failure":True})
        except BaseException:
            pass  # Original error propagates; absence of successful root return also rejects adoption.
        raise
    finally:
        player_journal.close()
        try:
            trace.rows.close()
        finally:
            trace.events.finish()
