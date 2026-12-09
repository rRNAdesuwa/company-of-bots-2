"""Typed collection ending and strict terminal proof for a controlled player.

No native command, role rewrite, policy frame, or winner inference is issued.
The original sampler's non-match guard is adapted to the already authenticated
AI-disabled model owner; its clock/token/native-state/winner checks remain.
"""
from copy import deepcopy
from dataclasses import asdict
import math

from .predicted_commands_bc_v2 import verify_roles


def require(condition, message):
    if not condition:
        raise ValueError(message)


class CollectorTerminalBoundary(RuntimeError):
    """A sampler returned a non-policy terminal attempt, never an input error."""
    def __init__(self, observation, *, pending=None):
        super().__init__('native sampler reached a non-policy terminal boundary')
        self.observation = observation
        self.pending = deepcopy(pending)


IDENTITY_FIELDS = ('index', 'player_id', 'race', 'team_zero_based', 'human',
                   'ai_is_ai_player', 'ai_enabled', 'embedded_observer_sanitized')


def _roles_equal(players, baseline, roles):
    require(verify_roles(players, roles['model_player_id']) == roles,
            'terminal controlled roster roles changed')
    old = {p['player_id']: p for p in baseline}
    current = {p['player_id']: p for p in players}
    require(set(old) == set(current) and all(
        current[key].get(field) == old[key].get(field)
        for key in old for field in IDENTITY_FIELDS), 'terminal roster identity changed')


def verify_controlled_boundary(*, sampler, session, token, roles, initial_observer,
                               evidence, native_state, native_tick, pending=None,
                               observation=None, prior_confirmation=None):
    """Pure validation; a failed proof never clears pending sampler state."""
    require(type(session.pid) is int and sampler.pid == session.pid,
            'terminal PID does not match owned sampler')
    require(native_state == 1 and sampler.last_game_state == 1,
            'terminal boundary is not a native terminal world')
    require(type(native_tick) is int and native_tick >= 0 and
            not getattr(sampler, '_native_clock_reset_seen', False), 'terminal native clock reset')
    previous = getattr(sampler, '_last_in_match_tick', None)
    completed = getattr(sampler, '_last_in_match_completed_tick', None)
    require(type(previous) is int and native_tick >= max(previous, completed or 0),
            'terminal boundary has no monotonic prior in-match evidence')
    require(sampler.observer_player_id == roles['model_player_id'] and
            sampler._in_match_observer_player_id == roles['model_player_id'],
            'terminal sampler observer changed')
    require(initial_observer is not None and initial_observer.token == token and
            evidence is not None and evidence.token == token and token,
            'terminal lacks current episode token evidence')
    require(type(evidence.sequence) is int and evidence.sequence > initial_observer.sequence and
            type(evidence.mtime) in (int, float) and math.isfinite(evidence.mtime) and
            evidence.mtime >= initial_observer.mtime, 'terminal observer predates this episode')
    if prior_confirmation is not None:
        previous_observer = prior_confirmation['observer']
        require(evidence.sequence >= previous_observer['sequence'] and
                evidence.mtime >= previous_observer['mtime'], 'confirmed terminal evidence regressed')
    _roles_equal(evidence.players, initial_observer.players, roles)
    # The model legitimately submits ordinary commands. The original standard
    # AI sampler's read_only=True/zero-command test cannot apply to this owner.
    # Preserve the actual mode and monotonic counters instead of changing them.
    require(evidence.read_only_observer == initial_observer.read_only_observer,
            'terminal observer command mode changed')
    for name in ('outbound_query_commands', 'outbound_game_command_attempts', 'outbound_game_commands_executed'):
        value = getattr(evidence, name)
        require(type(value) is int and value >= getattr(initial_observer, name),
                'terminal observer command counters regressed')
    require(evidence.outbound_game_commands_executed <= evidence.outbound_game_command_attempts,
            'terminal command counters inconsistent')
    winner, source = evidence.winner(allow_annihilation=False)
    require(winner in (roles['model_team'], roles['enemy_team']) and
            source in ('scar_ccm_winning_team', 'scar_vp_tickers'),
            'terminal lacks authoritative CCM/VP winner')
    if pending is not None:
        before = pending.get('observer_before') or {}
        continued_terminal = bool(prior_confirmation and prior_confirmation.get('verified') is True and
            prior_confirmation.get('pid') == session.pid and prior_confirmation.get('episode_token') == token and
            prior_confirmation.get('native_game_state') == 1 and pending.get('prior_game_state') == 1 and
            type(pending.get('native_tick')) is int and pending['native_tick'] >= prior_confirmation['native_tick'])
        require(pending.get('native_game_state') == 1 and (pending.get('prior_game_state') == 0 or continued_terminal) and
                type(pending.get('prior_in_match_tick')) is int and
                type(pending.get('native_tick')) is int and
                native_tick >= pending['native_tick'] >= max(pending['prior_in_match_tick'],
                    pending.get('prior_completed_tick') or 0), 'invalid pending native terminal boundary')
        require(pending.get('observer_player_id') == pending.get('prior_observer_player_id') == roles['model_player_id'],
                'pending terminal observer changed')
        require(before.get('token') == token and
                evidence.sequence >= before.get('sequence', -1) and
                evidence.mtime >= before.get('mtime', -1) >= initial_observer.mtime,
                'pending terminal observer is stale or from another episode')
        _roles_equal(before.get('players', []), initial_observer.players, roles)
        require(pending.get('policy_sample_written') is False and pending.get('events_written') is False,
                'terminal attempt was incorrectly admitted as a policy frame')
    if observation is not None:
        require(observation.pid == session.pid and observation.process_alive is True and
                type(observation.world_ticks) is int and native_tick >= observation.world_ticks >= previous,
                'terminal poll PID/process/clock evidence mismatch')
        require(observation.terminal_reason in ('', 'natural'), 'forced/non-natural terminal reason')
        require(observation.winner_team == winner and observation.winner_source in
                ('scar_ccm_winning_team', 'scar_vp_tickers'),
                'native poll and final observer winner disagree')
    return dict(schema='controlled_player_terminal_boundary_v79', verified=True,
        pid=session.pid, episode_token=token, native_game_state=native_state, native_tick=native_tick,
        winner_team=winner, winner_source=source, observer=asdict(evidence),
        native_poll_winner_source=observation.winner_source if observation is not None else None,
        pending_attempt=deepcopy(pending), roles=deepcopy(roles),
        original_read_only_observer=evidence.read_only_observer,
        controlled_owner_role_adaptation=True, role_flags_rewritten=False,
        policy_sample_written=False, events_written=False,
        incomplete_collection_admitted=False, selection_restoration_claimed=False,
        continued_already_verified_terminal=bool(pending and pending.get('prior_game_state') == 1),
        visibility_failures_preserved=getattr(sampler, 'visibility_failures', None))


def resolve_terminal(*, adapter, session, request, episode, stop_event, sampler,
                     token, roles, initial_observer, poll=None, boundary=None):
    """Finish only a real native terminal poll; never recover arbitrary errors."""
    require((poll is None) != (boundary is None), 'exactly one terminal entry path required')
    state = adapter._state(session)  # Existing ownership/lifetime validation.
    require(state.process.pid == session.pid and
            (not session.create_time or state.create_time == session.create_time),
            'terminal owned process lifetime changed')
    proofs = []

    def confirm(observation=None):
        evidence = adapter.observer_status(session)
        native_state, native_tick = sampler.completion_probe()
        pending = getattr(sampler, 'pending_non_match_boundary', None)
        proof = verify_controlled_boundary(sampler=sampler, session=session, token=token, roles=roles,
            initial_observer=initial_observer, evidence=evidence, native_state=native_state,
            native_tick=native_tick, pending=pending, observation=observation,
            prior_confirmation=proofs[-1] if proofs else None)
        proofs.append(proof)
        # Clear only this verified diagnostic attempt. No counters, frames,
        # clocks, identity flags, or original toolchain consumer are changed.
        if pending is not None:
            require(sampler.pending_non_match_boundary is pending, 'terminal attempt changed during proof')
            sampler.pending_non_match_boundary = None
        return evidence

    if boundary is not None:
        require(isinstance(boundary, CollectorTerminalBoundary), 'untyped collector failure is not a terminal')
        require(boundary.observation.pid == session.pid and boundary.observation.last_event in
                ('non_match_boundary_pending', 'match_ended'), 'collector terminal provenance mismatch')
        require(boundary.pending == getattr(sampler, 'pending_non_match_boundary', None),
                'collector terminal attempt changed')
        confirm()
        poll = adapter.poll(session, request, episode, .0, stop_event)
    require(not poll.failure and poll.terminal is True, 'authoritative native terminal poll absent')
    evidence = confirm(poll.observation)
    return poll, evidence, dict(schema='controlled_terminal_resolution_v79', proofs=proofs,
        entry='collector_terminal_boundary' if boundary is not None else 'native_poll',
        native_terminal_poll_confirmed=True, failed_collection_not_a_policy_frame=True)
