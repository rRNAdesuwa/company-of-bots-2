"""Read-only SCAR evidence for a native training session.

The memory team flag used by early prototypes is not stable in the reviewed
retail build.  This module loads a small, pinned SCAR observer and consumes its
file-backed evidence for player configuration, VP tickers and the winner.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

from .lobby import TrainingRequest


OBSERVER_STATUS_NAME = "__promoter_session_observer.txt"
OBSERVER_SCHEMA = "promoter-session-observer-v5"
_OBSERVER_SCHEMAS = {
    "promoter-session-observer-v1",
    "promoter-session-observer-v2",
    "promoter-session-observer-v3",
    "promoter-session-observer-v4",
    OBSERVER_SCHEMA,
}
# v4 adds two per-player fields (AI_IsAIPlayer, AI_GetDifficulty) to each player
# row. v5 adds embedded_observer_sanitized; the top-level field count is
# unchanged. The v4 AI fields are the only
# machine-checkable evidence that a slot is an AI slot and which difficulty it
# actually runs at.
_PLAYER_ROW_FIELDS_BY_SCHEMA = {
    "promoter-session-observer-v1": 9,
    "promoter-session-observer-v2": 11,
    "promoter-session-observer-v3": 11,
    "promoter-session-observer-v4": 13,
    OBSERVER_SCHEMA: 14,
}


@dataclass(frozen=True)
class SessionObserverEvidence:
    token: str
    sequence: int
    mode: str
    mode_ready: bool
    ticket_target: int
    initial_tickers: tuple[int | None, ...]
    tickers: tuple[int | None, ...]
    winner_zero_based: int | None
    starting_resources: str
    starting_positions: str
    fog_of_war: str
    players: tuple[dict[str, Any], ...]
    read_only_observer: bool
    outbound_query_commands: int
    outbound_game_command_attempts: int
    outbound_game_commands_executed: int
    status_path: str
    mtime: float

    def winner(self, *, allow_annihilation: bool = False) -> tuple[int | None, str]:
        if self.winner_zero_based is not None and 0 <= self.winner_zero_based <= 7:
            return self.winner_zero_based + 1, "scar_ccm_winning_team"
        known = {index + 1: value for index, value in enumerate(self.tickers) if value is not None}
        live = [team for team, value in known.items() if value > 0]
        defeated = [team for team, value in known.items() if value == 0]
        if len(known) == 2 and len(live) == 1 and len(defeated) == 1:
            return live[0], "scar_vp_tickers"
        if allow_annihilation:
            squads_by_team: dict[int, int] = {}
            assets_by_team: dict[int, int] = {}
            for player in self.players:
                team = int(player["team_zero_based"]) + 1
                squads = int(player.get("squad_count", 0))
                squads_by_team[team] = squads_by_team.get(team, 0) + squads
                assets_by_team[team] = (
                    assets_by_team.get(team, 0)
                    + squads
                    + int(player.get("entity_count", 0))
                )
            surviving_squads = [
                team for team, squads in squads_by_team.items() if squads > 0
            ]
            eliminated_squads = [
                team for team, squads in squads_by_team.items() if squads == 0
            ]
            if (
                len(squads_by_team) == 2
                and len(surviving_squads) == 1
                and len(eliminated_squads) == 1
            ):
                return surviving_squads[0], "scar_surviving_squads"
            surviving = [team for team, assets in assets_by_team.items() if assets > 0]
            eliminated = [team for team, assets in assets_by_team.items() if assets == 0]
            if len(assets_by_team) == 2 and len(surviving) == 1 and len(eliminated) == 1:
                return surviving[0], "scar_surviving_assets"
        return None, ""


def observer_status_path() -> Path:
    return (
        Path.home()
        / "Documents"
        / "My Games"
        / "Company of Heroes 2"
        / OBSERVER_STATUS_NAME
    )


def _optional_int(value: str) -> int | None:
    value = value.strip()
    if value in {"", "-", "nil", "None"}:
        return None
    return int(round(float(value)))


def _ticker_tuple(value: str) -> tuple[int | None, ...]:
    return tuple(_optional_int(item) for item in value.split(","))


def parse_observer_status(
    text: str,
    *,
    status_path: str = "",
    mtime: float = 0.0,
) -> SessionObserverEvidence:
    fields = text.strip().split("|")
    expected_lengths = {
        "promoter-session-observer-v1": 11,
        "promoter-session-observer-v2": 14,
        "promoter-session-observer-v3": 18,
        "promoter-session-observer-v4": 18,
        OBSERVER_SCHEMA: 18,
    }
    schema = fields[0] if fields else ""
    if expected_lengths.get(schema) != len(fields):
        raise ValueError("session observer status has an unsupported schema")
    if len(fields) in {14, 18}:
        starting_resources, starting_positions, fog_of_war = fields[9:12]
        player_count_field = fields[12]
        players_field = fields[13]
    else:
        starting_resources = starting_positions = fog_of_war = ""
        player_count_field = fields[9]
        players_field = fields[10]
    players: list[dict[str, Any]] = []
    if players_field:
        for item in players_field.split(";"):
            values = item.split(",")
            if len(values) != _PLAYER_ROW_FIELDS_BY_SCHEMA[schema]:
                raise ValueError("session observer player row is malformed")
            players.append(
                {
                    "index": int(values[0]),
                    "player_id": int(values[1]),
                    "team_zero_based": int(values[2]),
                    "race": values[3],
                    "human": values[4] == "1",
                    "ai_enabled": values[5] == "1",
                    "difficulty_applied": values[6] == "1",
                    "population_cap_applied": values[7] == "1",
                    "population_cap": _optional_int(values[8]),
                    "squad_count": int(values[9]) if len(values) >= 11 else 0,
                    "entity_count": int(values[10]) if len(values) >= 11 else 0,
                    # v4-only: slot type and the difficulty the AI actually runs at.
                    "ai_is_ai_player": values[11] == "1" if len(values) >= 13 else None,
                    "ai_difficulty": _optional_int(values[12]) if len(values) >= 13 else None,
                    "embedded_observer_sanitized": (
                        values[13] == "1" if len(values) >= 14 else False
                    ),
                }
            )
    player_count = int(player_count_field)
    if player_count != len(players):
        raise ValueError(
            f"session observer player count mismatch: {player_count}/{len(players)}"
        )
    return SessionObserverEvidence(
        token=fields[1],
        sequence=int(fields[2]),
        mode=fields[3],
        mode_ready=fields[4] == "1",
        ticket_target=int(fields[5]),
        initial_tickers=_ticker_tuple(fields[6]),
        tickers=_ticker_tuple(fields[7]),
        winner_zero_based=_optional_int(fields[8]),
        starting_resources=starting_resources,
        starting_positions=starting_positions,
        fog_of_war=fog_of_war,
        players=tuple(players),
        read_only_observer=len(fields) == 18 and fields[14] == "1",
        outbound_query_commands=int(fields[15]) if len(fields) == 18 else 0,
        outbound_game_command_attempts=int(fields[16]) if len(fields) == 18 else 0,
        outbound_game_commands_executed=int(fields[17]) if len(fields) == 18 else 0,
        status_path=status_path,
        mtime=float(mtime),
    )


def read_observer_status(
    *,
    expected_token: str,
    minimum_mtime: float,
    path: Path | None = None,
) -> SessionObserverEvidence | None:
    target = (path or observer_status_path()).resolve()
    try:
        stat = target.stat()
        if stat.st_mtime < float(minimum_mtime):
            return None
        evidence = parse_observer_status(
            target.read_text(encoding="utf-8-sig", errors="replace"),
            status_path=str(target),
            mtime=stat.st_mtime,
        )
    except (OSError, UnicodeError, ValueError):
        return None
    return evidence if evidence.token == expected_token else None


def wait_for_observer_status(
    *,
    expected_token: str,
    minimum_mtime: float,
    timeout: float,
    path: Path | None = None,
) -> SessionObserverEvidence | None:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while time.monotonic() <= deadline:
        evidence = read_observer_status(
            expected_token=expected_token,
            minimum_mtime=minimum_mtime,
            path=path,
        )
        if evidence is not None:
            return evidence
        time.sleep(0.05)
    return None


def render_session_config_lua(request: TrainingRequest, *, observer_token: str) -> str:
    levels = {"easy": 0, "standard": 1, "hard": 2, "expert": 3}
    players = [
        {
            "slot": slot.slot,
            "controller": (
                "training_agent" if slot.controller == "player" else slot.controller
            ),
            "difficulty": levels[slot.difficulty],
            "team": slot.team,
            "faction": slot.faction,
        }
        for slot in sorted(request.lobby.slots, key=lambda item: item.slot)
        if slot.controller in {"training_agent", "computer"}
        or (slot.controller == "player" and slot.human_control_enabled)
    ]
    config = {
        "token": str(observer_token),
        "mode": request.lobby.mode,
        "tickets": int(request.lobby.ticket_count),
        "population_cap": int(request.lobby.population_cap),
        "starting_resources": request.lobby.starting_resources,
        "starting_positions": request.lobby.starting_positions,
        "fog_of_war": request.lobby.fog_of_war,
        # SCAR rate calls did not change the measured simulation rate and can
        # stack unpredictably with the native clock hook. Keep SCAR at retail
        # baseline; native_adapter applies request.runtime.speed after bootstrap.
        "simulation_rate": 1.0,
        "requested_simulation_multiplier": float(request.runtime.speed),
        # This independent toolchain is exclusively used for read-only AI-vs-AI
        # collection. The implicit host must have no assets or team vision.
        "read_only_observer": True,
        "lobby_observer_slots": [
            slot.slot
            for slot in sorted(request.lobby.slots, key=lambda item: item.slot)
            if slot.controller == "player" and not slot.human_control_enabled
        ],
        "players": players,
    }
    return "return " + _to_lua(config) + "\n"


def _to_lua(value: Any) -> str:
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, list):
        return "{" + ",".join(_to_lua(item) for item in value) + "}"
    if isinstance(value, dict):
        return "{" + ",".join(f"[{_to_lua(str(key))}]={_to_lua(item)}" for key, item in value.items()) + "}"
    raise TypeError(f"cannot render Lua value {type(value)!r}")
