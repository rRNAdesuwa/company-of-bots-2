"""Pure online offensive reward accounting; no process, SCAR or training access.

Attack activity requires a successful native Squad_IsAttacking query. This says
an attack occurred within the query window, not continuous firing, a hit, a kill,
or proof of which target was attacked. ACKs never establish that fact.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

POINT_BLUEPRINTS = frozenset({"gameplay/territory_point_mp", "gameplay/fuel_point_mp",
                            "gameplay/munition_point_mp", "gameplay/victory_point_mp"})


@dataclass(frozen=True)
class RewardConfig:
    engagement_bonus: float = 10.0
    capture_bonus: float = 15.0
    reward_cap: float = 20.0
    native_window_seconds: float = 1.0
    reference_window_seconds: float = 1.0
    max_observation_gap_ticks: int = 128
    ticks_per_second: float = 8.0


@dataclass(frozen=True)
class RewardState:
    episode_token: str
    observer_player_id: int
    player_teams: tuple
    first_game_time: float
    last_game_time: float
    last_sample_tick: int
    last_completed_tick: int
    visible_point_owners: dict = field(default_factory=dict)
    captured_points: frozenset = frozenset()
    credited_attack_window_end: dict = field(default_factory=dict)


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def validate_frame(row, observer, teams, config):
    sample, completed = row.get("world_ticks"), row.get("sample_completed_world_ticks")
    aux, visibility = row.get("own_auxiliary", {}), row.get("visibility", {})
    if row.get("game_state") != 0 or type(sample) is not int or type(completed) is not int or not 0 <= sample <= completed:
        raise ValueError("active completed observation required")
    if not (aux.get("available") is True and aux.get("observer_player_id") == observer
            and aux.get("entity_visibility_verified") is True
            and visibility.get("enabled") is True and visibility.get("usable") is True
            and visibility.get("observer_player_id") == observer):
        raise ValueError("observer/auxiliary/FOW evidence mismatch")
    if str(observer) not in teams or any(type(v) is not int or v < 0 for v in teams.values()):
        raise ValueError("verified observer roster required")
    time = aux.get("game_time")
    if not finite(time) or not sample <= time * config.ticks_per_second <= completed + 1:
        raise ValueError("auxiliary clock outside observation completion interval")
    if not isinstance(aux.get("squads"), list) or not isinstance(aux.get("visible_entity_ids"), list):
        raise ValueError("explicit own squad/visible entity census required")
    squads = aux["squads"]
    ids = [s.get("id") for s in squads]
    if any(type(i) is not int or i <= 0 for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("owned squad identities invalid")
    visible = set(aux["visible_entity_ids"])
    points, ids = {}, set()
    for entity in row.get("entities", []):
        identity = entity.get("id")
        if type(identity) is not int or identity <= 0 or identity in ids:
            raise ValueError("entity identity invalid or duplicated")
        ids.add(identity)
        if entity.get("blueprint", "").lower() not in POINT_BLUEPRINTS:
            continue
        # Missing owner is unknown, explicit null is observed neutral/unowned.
        if "owner_id" not in entity or identity not in visible or entity.get("visible") is not True:
            continue
        owner = entity["owner_id"]
        if owner is not None and type(owner) is not int:
            continue
        points[identity] = owner
    return sample, completed, float(time), squads, points


def update_reward(state, observation, actual_executed_action=None, *, episode_token,
                  observer_player_id, player_teams, config=RewardConfig()):
    """Return (new immutable state, reward evidence); never mutate an input.

    Capture is a side-level observed ownership transition, not actor attribution.
    A first frame, visibility gap or observation gap establishes a new baseline.
    One point can earn capture bonus at most once per episode. A positive attack
    window must not overlap any previously credited window of the same squad.
    Native false is known no-attack-in-window; missing/failed queries are unknown.
    """
    if not isinstance(episode_token, str) or not episode_token:
        raise ValueError("nonempty session/episode token required")
    if type(observer_player_id) is not int or observer_player_id <= 0:
        raise ValueError("valid observer identity required")
    for name in ("engagement_bonus", "capture_bonus", "reward_cap", "native_window_seconds", "reference_window_seconds", "ticks_per_second"):
        value = getattr(config,name)
        if not finite(value) or value < 0 or (name.endswith("seconds") and value == 0):
            raise ValueError("invalid fixed reward configuration")
    teams = {str(k):v for k,v in player_teams.items()}
    roster = tuple(sorted(teams.items()))
    sample, completed, game_time, squads, points = validate_frame(observation,observer_player_id,teams,config)
    if state is not None and (state.episode_token != episode_token or state.observer_player_id != observer_player_id or state.player_teams != roster):
        raise ValueError("reward state cannot cross episode/observer/roster boundary")
    result = dict(schema="coh2-online-offensive-reward-evidence-v1",episode_token=episode_token,
        observer_player_id=observer_player_id,sample_tick=sample,completed_tick=completed,game_time=game_time,
        reward=0.0,uncapped_reward=0.0,components={"loss_penalty":0.0,"observed_attack_activity":0.0,"capture_ownership_gain":0.0},
        evidence=[],unknown_attack_squads=[],known_not_attacking_squads=[],suppressed=[],
        acknowledgement_reward=0.0,actual_action_supplied=actual_executed_action is not None,
        action_causality_proven=False,continuous_combat_duration_proven=False)
    if state is None:
        result["baseline_only"] = True
        return RewardState(episode_token,observer_player_id,roster,game_time,game_time,sample,completed,points),result
    if sample < state.last_sample_tick or completed < state.last_completed_tick or game_time < state.last_game_time:
        raise ValueError("observation clock moved backwards")
    if sample == state.last_sample_tick or completed == state.last_completed_tick or game_time == state.last_game_time:
        result["suppressed"].append("duplicate_observation")
        return state,result
    captured = set(state.captured_points)
    attack_end = dict(state.credited_attack_window_end)
    gap = sample - state.last_completed_tick > config.max_observation_gap_ticks
    if gap:
        result["suppressed"].append("observation_gap_new_baseline")
    else:
        for point, owner in sorted(points.items()):
            if owner != observer_player_id or point not in state.visible_point_owners:
                continue
            old = state.visible_point_owners[point]
            if old == observer_player_id:
                continue
            if point in captured:
                result["suppressed"].append(f"capture_already_credited:{point}")
                continue
            captured.add(point)
            result["components"]["capture_ownership_gain"] += config.capture_bonus
            result["evidence"].append(dict(kind="capture_ownership_gain",point_id=point,owner_before=old,
                owner_after=owner,from_completed_tick=state.last_completed_tick,to_completed_tick=completed,
                actor_causality_proven=False))
    for squad in squads:
        sid = squad["id"]
        ev = squad.get("attacking_evidence", {})
        window, observed_at = ev.get("window_seconds"), ev.get("sampled_game_time")
        known = (ev.get("query") == "Squad_IsAttacking" and ev.get("available") is True
                 and type(ev.get("value")) is bool and finite(window) and finite(observed_at)
                 and math.isclose(window,config.native_window_seconds,abs_tol=1e-9,rel_tol=0)
                 and math.isclose(observed_at,game_time,abs_tol=1e-6,rel_tol=0))
        if not known:
            result["unknown_attack_squads"].append(sid)
            continue
        if ev["value"] is False:
            result["known_not_attacking_squads"].append(sid)
            continue
        start = observed_at - window
        cutoff = attack_end.get(sid,state.first_game_time)
        if gap or start < cutoff - 1e-9:
            result["suppressed"].append(f"attack_window_overlap_or_gap:{sid}")
            continue
        attack_end[sid] = observed_at
        weight = window / config.reference_window_seconds
        result["components"]["observed_attack_activity"] += config.engagement_bonus * weight
        result["evidence"].append(dict(kind="observed_attack_activity",actor_id=sid,
            native_query="Squad_IsAttacking",window_start=start,window_end=observed_at,
            time_weight=weight,continuous_duration_proven=False,enemy_target_or_damage_proven=False))
    result["uncapped_reward"] = sum(result["components"].values())
    result["reward"] = min(config.reward_cap,result["uncapped_reward"])
    result["cap_applied"] = result["reward"] != result["uncapped_reward"]
    return replace(state,last_game_time=game_time,last_sample_tick=sample,last_completed_tick=completed,
                   visible_point_owners=points,captured_points=frozenset(captured),credited_attack_window_end=attack_end),result
