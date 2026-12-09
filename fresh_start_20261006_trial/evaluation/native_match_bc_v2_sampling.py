"""Root-owned, bounded model match loop. This module never launches a game."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import threading
import time

from .controlled_resources import require, validate_binding
from .predicted_commands_bc_v2 import bind_prediction, submit, verify_roles
from .sampler_adapter import attach_controlled_probe


def append(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def observed_effect(before, after, action):
    """Narrow native observations, separate from causal/full-route certification."""
    evidence = {"effect_verified": False, "exclusive_causality_proved": False,
                "native_change_observed": False, "reason": "no matched subsequent native observation"}
    if after["sample_completed_world_ticks"] <= before["sample_completed_world_ticks"]:
        return evidence
    own = before["own_auxiliary"]["observer_player_id"]
    validate_binding(after["own_auxiliary"], own)
    if action.name in ("move", "reverse", "move_facing", "reverse_facing", "attack_move"):
        squad = next((s for s in after["own_auxiliary"]["squads"] if s["id"] == action.actor_id), None)
        if squad and squad.get("has_destination") is True and squad.get("destination") is not None:
            actual, desired = squad["destination"], action.position
            if desired is not None and math.hypot(actual[0] - desired[0], actual[2] - desired[2]) <= 5:
                evidence.update(native_change_observed=True, reason="native squad destination matches submitted position",
                                source="SCAR squad motion callback", actual_destination=actual)
    elif action.name == "capture":
        previous = next((e for e in before["entities"] if e["id"] == action.target_id), None)
        current = next((e for e in after["entities"] if e["id"] == action.target_id), None)
        if previous and current and previous.get("owner_id") != own and current.get("owner_id") == own:
            evidence.update(native_change_observed=True, reason="native target ownership changed to model player",
                            source="same-ID native entity census", target_id=action.target_id)
    elif action.name == "produce":
        old = {s["id"] for s in before["own_auxiliary"]["squads"]}
        new = sorted({s["id"] for s in after["own_auxiliary"]["squads"]} - old)
        if new:
            evidence.update(native_change_observed=True, reason="subsequent new owned squads; exact production blueprint not independently matched",
                            source="native own squad census", new_squad_ids=new)
    return evidence


def natural_result(observation, roles, *, model_acknowledgements, sampled_frames, roles_unchanged,
                   native_poll_terminal=False):
    # Native CCM/VP may declare its winner before the active-world state leaves
    # zero. Preserve the raw reason; only explicit poll terminal confirmation
    # can qualify that specific empty-reason case. Timeout/forced reasons do not.
    raw_reason = observation.terminal_reason
    winner_proved = (observation.winner_team in (1, 2)
                     and observation.winner_source in ("scar_ccm_winning_team", "scar_vp_tickers"))
    poll_confirmed = raw_reason == "" and native_poll_terminal is True and winner_proved
    accepted = ((raw_reason == "natural" or poll_confirmed) and winner_proved
                and roles_unchanged and sampled_frames > 0)
    qualification_source = ("raw_terminal_reason" if accepted and raw_reason == "natural"
                            else "native_poll_terminal_with_ccm_or_vp_winner" if accepted else None)
    return {"natural_model_game_qualified": bool(accepted),
            "winner_team": observation.winner_team, "winner_source": observation.winner_source,
            "terminal_reason": raw_reason,
            "effective_terminal_reason": "natural" if accepted else raw_reason,
            "qualification_source": qualification_source,
            "native_poll_terminal": native_poll_terminal is True,
            "model_win": bool(accepted and model_acknowledgements > 0 and observation.winner_team == roles["model_team"]),
            "model_loss": bool(accepted and observation.winner_team == roles["enemy_team"]),
            "unattributed_native_win": bool(accepted and model_acknowledgements == 0 and observation.winner_team == roles["model_team"]),
            "model_command_acknowledgements": model_acknowledgements,
            "basic_operation_demonstrated": model_acknowledgements > 0,
            "native_model_effects_all_verified": False}


def fresh_observer(adapter, session, *, expected_token=None):
    """Retry a concurrently written observer receipt for at most two seconds.

    Missing/torn and stale/future reads may be retried; only a receipt inside
    the existing [0,10] second freshness window is returned. A known token
    mismatch remains an immediate failure, never an accepted new episode.
    """
    deadline = time.monotonic() + 2.0
    reason = "missing observer receipt"
    while True:
        observer = adapter.observer_status(session)
        if observer is not None:
            if expected_token is not None:
                require(observer.token == expected_token, "current role receipt token changed")
            stamp = observer.mtime
            age = time.time() - stamp if type(stamp) in (int, float) and math.isfinite(stamp) else None
            if age is not None and 0 <= age <= 10:
                require(time.monotonic() <= deadline, "fresh role receipt returned after two-second retry budget")
                return observer
            reason = "observer receipt outside original 0..10 second freshness window"
        else:
            reason = "missing/torn observer receipt"
        remaining = deadline - time.monotonic()
        require(remaining > 0, "fresh role receipt unavailable within two seconds: " + reason)
        time.sleep(min(0.005, remaining))


def run_match(adapter, session, request, predictor, *, output, vocabularies, blueprint_paths,
              wall_budget_seconds, episode=0, stop_event=None, decision_game_seconds=1.0):
    """Use an already bootstrapped root-owned session. No restart or AI strategy.

    predictor(row, history=None) returns {prediction,frame}. Raw history remains
    missing until an actual native own-command trace can be authenticated; typed
    ACKs are never fabricated into replay wire labels. Root handles shutdown.
    """
    require(0 < wall_budget_seconds <= 3600 and decision_game_seconds > 0, "finite match budget missing")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / "model_actions.jsonl"
    require(not ledger.exists(), "match action ledger already exists; no attempt retry")
    stop_event = stop_event or threading.Event()
    started, counts = time.monotonic(), Counter()
    observer = fresh_observer(adapter, session)
    roles = verify_roles(observer.players)
    attachment = attach_controlled_probe(adapter, session, owner=roles["model_player_id"], episode=episode)
    sampler, channel = attachment["sampler"], attachment["channel"]
    token, next_decision = attachment["episode_token"], -1.0
    pending, last_complete, terminal = [], -1, None
    with ledger.open("x", encoding="utf-8", newline="\n") as stream:
        append(stream, {"kind": "model_control_registration", "session": asdict(session), "roles": roles,
                        "episode_token": token, "native_own_AI_disabled": True,
                        "live_history_policy": "missing until authenticated native own raw trace", "wall_budget_seconds": wall_budget_seconds})
        while True:
            require(time.monotonic() - started < wall_budget_seconds, "finite match wall budget expired; not a natural result")
            require(not stop_event.is_set(), "root stopped match; not a natural result")
            poll = adapter.poll(session, request, episode, 0.10, stop_event)
            require(not poll.failure, "native poll failed: " + poll.failure)
            current_observer = fresh_observer(adapter, session, expected_token=token)
            current_roles = verify_roles(current_observer.players, roles["model_player_id"])
            require(current_roles == roles, "model/enemy identity or role changed")
            if poll.terminal:
                terminal = natural_result(poll.observation, roles,
                    model_acknowledgements=counts["acknowledged"], sampled_frames=counts["sampled_frames"],
                    roles_unchanged=True, native_poll_terminal=poll.terminal)
                append(stream, {"kind": "terminal", **terminal})
                break
            row = sampler.last_completed_state_row
            if row is None or row["sample_completed_world_ticks"] <= last_complete:
                counts["invalid_or_duplicate_frames"] += 1
                continue
            validate_binding(row["own_auxiliary"], roles["model_player_id"])
            require(row["own_auxiliary"]["resource_callback_token"] == token, "frame changed episode token")
            last_complete = row["sample_completed_world_ticks"]
            clock = row["own_auxiliary"]["game_time"]
            counts["sampled_frames"] += 1
            retained = []
            for pending_action, before, receipt in pending:
                effect = observed_effect(before, row, pending_action)
                if effect["native_change_observed"]:
                    counts["native_changes_observed"] += 1
                    append(stream, {"kind": "native_effect_observation", "receipt_sequence": receipt["ack"]["sequence"],
                                    "action": asdict(pending_action), "frame_sequence": row["seq"], **effect})
                elif clock - before["own_auxiliary"]["game_time"] < 120:
                    retained.append((pending_action, before, receipt))
            pending = retained
            if clock < next_decision:
                continue
            next_decision = clock + decision_game_seconds
            try:
                predicted = predictor(row, None)
                if predicted.get('wait') is True:
                    counts['model_waits'] += 1
                    append(stream, {'kind':'model_wait', 'frame_sequence':row['seq'], 'sampling':predicted.get('sampling'), 'reason':predicted.get('wait_reason')})
                    continue
                action, context, bound = bind_prediction(predicted["prediction"], predicted["frame"], row,
                    roles, vocabularies, blueprint_paths)
            except (KeyError, ValueError, TypeError) as exc:
                counts["prediction_rejected"] += 1
                append(stream, {"kind": "prediction_rejected", "frame_sequence": row["seq"], "reason": str(exc)})
                continue
            counts["model_attempts"] += 1
            emit_state, emit_tick = sampler.completion_probe()
            if emit_state != 0 or type(emit_tick) is not int or emit_tick <= last_complete:
                counts["emission_boundary_rejected"] += 1
                append(stream, {"kind": "emission_boundary_rejected", "frame_sequence": row["seq"],
                                "frame_completed_tick": last_complete, "emit_tick": emit_tick,
                                "reason": "complete frame must be strictly before native emission boundary"})
                continue
            try:
                receipt = submit(channel, action, context)
            except Exception as exc:
                counts["native_rejected"] += 1
                append(stream, {"kind": "native_command_rejected", "frame_sequence": row["seq"],
                                "action": asdict(action), "binding": bound, "reason": str(exc)})
                continue
            counts["acknowledged"] += 1
            append(stream, {"kind": "model_command_ack", "frame_sequence": row["seq"], "frame_completed_tick": last_complete,
                            "native_emit_before_tick": emit_tick,
                            "prediction": predicted["prediction"], "sampling": predicted.get("sampling"), "binding": bound, "receipt": receipt})
            pending.append((action, row, receipt))
            pending = pending[-128:]
        require(time.monotonic() - started < wall_budget_seconds, "match result persisted after budget; not accepted")
    return {"schema": "finite_model_native_match_basic_v2_sampling", "roles": roles, "counts": dict(counts),
            "terminal": terminal, "action_ledger": str(ledger), "live_history_missing": False, "policy_input_contract": "FRAME5-only; training and live match", "history_input_used": False,
            "no_native_own_AI": True, "full_command_parameter_coverage": False,
            "actual_native_16x_proved": False, "elapsed_wall_seconds": time.monotonic() - started}
