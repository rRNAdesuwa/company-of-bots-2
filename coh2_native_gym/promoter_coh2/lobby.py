"""Typed virtual-lobby contract used by the isolated training WebUI.

The browser never drives the retail lobby.  It submits this contract, the
runtime records both requested and engine-observed values, and a mismatch is
treated as a failed episode rather than silently producing mislabeled data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


FACTIONS = ("soviet", "german", "usf", "west_german", "british")
DIFFICULTIES = ("easy", "standard", "hard", "expert")
CONTROLLERS = ("training_agent", "player", "computer", "closed")
MODES = ("victory_point", "annihilation")
STARTING_RESOURCES = ("standard", "high")
STARTING_POSITIONS = ("fixed", "random")
FOG_MODES = ("standard", "explored", "disabled")
LOCAL_ROLES = ("auto", "external_observer", "manual_player", "training_agent")


@dataclass(frozen=True)
class MapDefinition:
    id: str
    label: str
    scenario: str
    slots: int = 2
    direct_start_supported: bool = True


# Internal scenario folders observed from the owned MPScenarios.sga.  The
# adapter ships identifiers only; it never redistributes map content.
from .settings import ROSTER

MAP_CATALOG = {row["id"]: MapDefinition(**row) for row in ROSTER["maps"]}
VERIFIED_DIRECT_MAP_IDS = frozenset({"arnhem_checkpoint", "across_the_rhine_2v2"})


@dataclass
class SlotConfiguration:
    slot: int
    controller: str = "closed"
    team: int = 1
    faction: str = "soviet"
    difficulty: str = "standard"
    # Only meaningful for the single local player slot. False keeps the
    # player attached as a read-only observer; True permits manual control.
    human_control_enabled: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any], slot: int) -> "SlotConfiguration":
        return cls(
            slot=int(data.get("slot", slot)),
            controller=str(data.get("controller", "closed")),
            team=int(data.get("team", 1)),
            faction=str(data.get("faction", "soviet")),
            difficulty=str(data.get("difficulty", "standard")),
            human_control_enabled=bool(data.get("human_control_enabled", False)),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not 1 <= self.slot <= 8:
            errors.append(f"slot {self.slot}: slot index must be 1..8")
        if self.controller not in CONTROLLERS:
            errors.append(f"slot {self.slot}: unsupported controller {self.controller!r}")
        if self.team not in (1, 2):
            errors.append(f"slot {self.slot}: team must be 1 or 2")
        if self.faction not in FACTIONS:
            errors.append(f"slot {self.slot}: unsupported faction {self.faction!r}")
        if self.difficulty not in DIFFICULTIES:
            errors.append(f"slot {self.slot}: unsupported difficulty {self.difficulty!r}")
        if self.controller != "player" and self.human_control_enabled:
            errors.append(
                f"slot {self.slot}: human_control_enabled is only valid for a player slot"
            )
        return errors


def default_slots() -> list[SlotConfiguration]:
    return [
        SlotConfiguration(1, "training_agent", 1, "soviet", "standard"),
        SlotConfiguration(2, "computer", 2, "german", "standard"),
        *[SlotConfiguration(index) for index in range(3, 9)],
    ]


@dataclass
class LobbyConfiguration:
    map_id: str = "arnhem_checkpoint"
    mode: str = "victory_point"
    victory_condition: str = "tickets"
    ticket_count: int = 500
    starting_resources: str = "standard"
    starting_positions: str = "fixed"
    fog_of_war: str = "standard"
    # The local Steam client is not a logical combatant while collecting native
    # AI demonstrations.  The self-hosted native backend may reserve one engine
    # row for it, but that row must be neutralised and is not one of these eight
    # user-configurable combat slots.
    local_role: str = "auto"
    population_cap: int = 100
    slots: list[SlotConfiguration] = field(default_factory=default_slots)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LobbyConfiguration":
        raw_slots = data.get("slots")
        slots = (
            [SlotConfiguration.from_dict(item, index) for index, item in enumerate(raw_slots, 1)]
            if isinstance(raw_slots, list)
            else default_slots()
        )
        return cls(
            map_id=str(data.get("map_id", "arnhem_checkpoint")),
            mode=str(data.get("mode", "victory_point")),
            victory_condition=str(data.get("victory_condition", "tickets")),
            ticket_count=int(data.get("ticket_count", 500)),
            starting_resources=str(data.get("starting_resources", "standard")),
            starting_positions=str(data.get("starting_positions", "fixed")),
            fog_of_war=str(data.get("fog_of_war", "standard")),
            local_role=str(data.get("local_role", "auto")),
            population_cap=int(data.get("population_cap", 100)),
            slots=slots,
        )

    @property
    def map(self) -> MapDefinition | None:
        return MAP_CATALOG.get(self.map_id)

    def validate(self) -> list[str]:
        errors: list[str] = []
        map_definition = self.map
        if map_definition is None:
            errors.append(f"unsupported map_id {self.map_id!r}")
        if self.mode not in MODES:
            errors.append(f"unsupported mode {self.mode!r}")
        if self.victory_condition not in {"tickets", "annihilation"}:
            errors.append(f"unsupported victory_condition {self.victory_condition!r}")
        if self.mode == "victory_point" and self.victory_condition != "tickets":
            errors.append("victory_point mode requires ticket victory")
        if self.mode == "annihilation" and self.victory_condition != "annihilation":
            errors.append("annihilation mode requires annihilation victory")
        if not 50 <= self.ticket_count <= 5000:
            errors.append("ticket_count must be between 50 and 5000")
        if self.starting_resources not in STARTING_RESOURCES:
            errors.append(f"unsupported starting_resources {self.starting_resources!r}")
        if self.starting_positions not in STARTING_POSITIONS:
            errors.append(f"unsupported starting_positions {self.starting_positions!r}")
        if self.fog_of_war not in FOG_MODES:
            errors.append(f"unsupported fog_of_war {self.fog_of_war!r}")
        if self.local_role not in LOCAL_ROLES:
            errors.append(f"unsupported local_role {self.local_role!r}")
        if not 50 <= self.population_cap <= 500:
            errors.append("population_cap must be between 50 and 500")
        if len(self.slots) != 8:
            errors.append("exactly 8 lobby slots must be submitted")
        seen: set[int] = set()
        for slot in self.slots:
            errors.extend(slot.validate())
            if slot.slot in seen:
                errors.append(f"duplicate slot index {slot.slot}")
            seen.add(slot.slot)
        active = [slot for slot in self.slots if slot.controller != "closed"]
        agents = [slot for slot in active if slot.controller == "training_agent"]
        players = [slot for slot in active if slot.controller == "player"]
        computers = [slot for slot in active if slot.controller == "computer"]
        if self.local_role == "external_observer":
            if players or agents:
                errors.append(
                    "external observer must be absent from all eight combat slots"
                )
            if len(computers) != 2:
                errors.append(
                    "strict spectator collection requires exactly two computer slots"
                )
            if sorted(slot.team for slot in computers) != [1, 2]:
                errors.append(
                    "strict spectator collection requires one computer on each team"
                )
            if any(slot.difficulty != "standard" for slot in computers):
                errors.append(
                    "strict spectator collection requires Standard difficulty for both AIs"
                )
            if map_definition is not None and map_definition.slots < 4:
                errors.append(
                    "self-hosted spectator collection requires a 2v2, 3v3 or 4v4 map "
                    "because the local observer needs one extra engine position"
                )
        elif self.local_role == "manual_player":
            if len(players) != 1 or not players[0].human_control_enabled:
                errors.append(
                    "manual diagnostic mode requires exactly one enabled player slot"
                )
            if agents:
                errors.append("manual diagnostic mode permits no training_agent slot")
            if not computers:
                errors.append("manual diagnostic mode requires at least one computer opponent")
        elif self.local_role == "training_agent":
            if players:
                errors.append("training_agent mode permits no player slot")
            if len(agents) != 1:
                errors.append("training_agent mode requires exactly one training_agent slot")
            if not computers:
                errors.append("training_agent mode requires at least one computer opponent")
        else:
            # Compatibility for non-WebUI callers. New collection requests
            # always submit an explicit role and therefore cannot use this
            # legacy inference path.
            if len(players) > 1:
                errors.append("exactly one player slot is allowed")
            if players:
                if agents:
                    errors.append("a fixed player lobby requires zero training_agent slots")
                observer = len(players) == 1 and not players[0].human_control_enabled
                if observer:
                    if len(computers) < 2:
                        errors.append("spectator collection requires at least two computer slots")
                    if computers and len({slot.team for slot in computers}) < 2:
                        errors.append("spectator collection requires computer players on both teams")
                elif not computers:
                    errors.append("an enabled player requires at least one computer opponent")
            else:
                if len(agents) != 1:
                    errors.append("exactly one training_agent slot is required")
                if not computers:
                    errors.append("at least one computer opponent is required")
        if map_definition and len(active) > map_definition.slots:
            errors.append(f"map {self.map_id!r} supports only {map_definition.slots} active slots")
        if active and len({slot.team for slot in active}) < 2:
            errors.append("active slots must occupy both teams")
        return errors

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["scenario"] = self.map.scenario if self.map else ""
        return data


@dataclass
class RuntimeConfiguration:
    episodes: int = 1
    # The native clock hook applies this requested in-match multiplier after
    # bootstrap. The runtime must still report the achieved game/wall-clock
    # ratio; a request value by itself is never acceleration evidence.
    speed: float = 1.0
    suppress_present: bool = True
    capture_frames: bool = False
    # Disable D3D draw calls after the match observer becomes ready.  This is
    # distinct from hiding the window or skipping Present: it removes the
    # training-time image workload while leaving the simulation/telemetry live.
    disable_rendering: bool = True
    save_replays: bool = True
    export_replays_to_playback: bool = False
    restart_between_episodes: bool = True
    show_status_console: bool = False
    authorization_interval: float = 5.0
    episode_timeout: float = 3600.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuntimeConfiguration":
        return cls(
            episodes=int(data.get("episodes", 1)),
            speed=float(data.get("speed", 1.0)),
            suppress_present=bool(data.get("suppress_present", True)),
            capture_frames=bool(data.get("capture_frames", False)),
            disable_rendering=bool(data.get("disable_rendering", True)),
            save_replays=bool(data.get("save_replays", True)),
            export_replays_to_playback=bool(
                data.get("export_replays_to_playback", False)
            ),
            restart_between_episodes=bool(data.get("restart_between_episodes", True)),
            show_status_console=bool(data.get("show_status_console", False)),
            authorization_interval=float(data.get("authorization_interval", 5.0)),
            episode_timeout=float(data.get("episode_timeout", 3600.0)),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not 1 <= self.episodes <= 10_000:
            errors.append("episodes must be between 1 and 10000")
        if not 0.1 <= self.speed <= 16.0:
            errors.append("speed must be between 0.1 and 16")
        if self.export_replays_to_playback and not self.save_replays:
            errors.append("save_replays must be enabled when replay export is enabled")
        if not 1.0 <= self.authorization_interval <= 60.0:
            errors.append("authorization_interval must be between 1 and 60 seconds")
        if self.episode_timeout != 0 and not 10.0 <= self.episode_timeout <= 86_400.0:
            errors.append("episode_timeout must be 0 (unlimited) or between 10 and 86400 seconds")
        if self.suppress_present and self.capture_frames:
            errors.append("capture_frames must be disabled when suppress_present is enabled")
        if self.disable_rendering and self.capture_frames:
            errors.append("capture_frames must be disabled when rendering is disabled")
        if self.disable_rendering and not self.suppress_present:
            errors.append("suppress_present must be enabled when rendering is disabled")
        return errors


@dataclass
class TrainingRequest:
    lobby: LobbyConfiguration = field(default_factory=LobbyConfiguration)
    runtime: RuntimeConfiguration = field(default_factory=RuntimeConfiguration)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingRequest":
        return cls(
            lobby=LobbyConfiguration.from_dict(data.get("lobby") or {}),
            runtime=RuntimeConfiguration.from_dict(data.get("runtime") or {}),
        )

    def validate(self) -> list[str]:
        return [
            *self.lobby.validate(),
            *self.runtime.validate(),
        ]

    @property
    def is_spectator(self) -> bool:
        if self.lobby.local_role == "external_observer":
            return True
        return any(
            slot.controller == "player" and not slot.human_control_enabled
            for slot in self.lobby.slots
        )

    @property
    def has_player(self) -> bool:
        return any(slot.controller == "player" for slot in self.lobby.slots)

    def normalize_webui_direct_roster(self) -> None:
        """Replace stale browser slot drafts with the representable roster.

        The current retail helper can launch only a complete Eastern Front
        roster.  The WebUI therefore treats manual/direct mode as an explicit
        stable preset: one local player in T1/slot 1 and Standard-or-selected
        AI in every other map slot.  Spectator requests are never rewritten.
        """

        definition = self.lobby.map
        if self.is_spectator or definition is None or not self.has_player:
            return
        self.lobby.local_role = "manual_player"
        team_size = definition.slots // 2
        for slot in self.lobby.slots:
            team = 1 if slot.slot <= 4 else 2
            position = (slot.slot - 1) % 4 + 1
            slot.team = team
            slot.faction = "soviet" if team == 1 else "german"
            if position > team_size:
                slot.controller = "closed"
                slot.human_control_enabled = False
            elif slot.slot == 1:
                slot.controller = "player"
                slot.human_control_enabled = True
            else:
                slot.controller = "computer"
                slot.human_control_enabled = False

    def direct_skirmish_issues(self) -> list[str]:
        """Return settings the retail direct-start helper cannot represent.

        ``Game_StartSkirmish`` creates the map's complete built-in roster and
        assigns the retail Eastern Front factions before the in-match SCAR
        owner exists. SCAR can set AI difficulty afterwards, but it cannot
        remove those players or replace their races.
        """

        if self.is_spectator or self.lobby.map is None:
            return []
        if not self.lobby.map.direct_start_supported:
            return [
                f"map {self.lobby.map_id!r} requires the custom-lobby backend; "
                "the retail direct-start helper cannot load this flexible scenario"
            ]
        if self.lobby.map_id not in VERIFIED_DIRECT_MAP_IDS:
            return [
                f"map {self.lobby.map_id!r} has not passed live direct-start acceptance; "
                "it is hidden from the WebUI until real engine evidence is recorded"
            ]
        active = [
            slot for slot in self.lobby.slots if slot.controller != "closed"
        ]
        issues: list[str] = []
        if len(active) != self.lobby.map.slots:
            issues.append(
                "direct Game_StartSkirmish requires every map slot to be occupied; "
                f"requested {len(active)}/{self.lobby.map.slots}"
            )
        for slot in active:
            expected_faction = "soviet" if slot.team == 1 else "german"
            if slot.faction != expected_faction:
                issues.append(
                    f"slot {slot.slot}: direct Game_StartSkirmish fixes team "
                    f"{slot.team} to {expected_faction}; requested {slot.faction}"
                )
        return issues

    def public_dict(self) -> dict[str, Any]:
        return {"lobby": self.lobby.public_dict(), "runtime": asdict(self.runtime)}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.public_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def _lua_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def render_session_lua(request: TrainingRequest, *, marker_name: str = "promoter_session_bootstrap.log") -> str:
    """Render the frontend entry script without embedding game assets.

    Values which require the in-match command bridge are recorded as requested
    configuration and must be confirmed by runtime telemetry before the
    episode can be accepted.
    """

    errors = request.validate()
    if errors:
        raise ValueError("; ".join(errors))
    lobby = request.lobby
    scenario = lobby.map.scenario if lobby.map else ""
    requested_json = json.dumps(request.public_dict(), ensure_ascii=True, separators=(",", ":"))
    if request.is_spectator:
        # Deliberately do not fall back to Game_StartSkirmish here. That entry
        # auto-fills map-defined slots and includes the local human as a
        # combatant, so it cannot produce AI 1v1 + external observer on a 2v2
        # map. The custom-lobby adapter owns the entire launch and must prove
        # one neutralised local observer plus two true AI through telemetry.
        team_size = max(1, min(4, int(lobby.map.slots // 2 if lobby.map else 1)))
        return f'''-- Generated Promoter spectator request. Native custom-lobby bootstrap owns startup.\nPROMOTER_CUSTOM_LOBBY_SCENARIO = {_lua_string(scenario)}\nPROMOTER_CUSTOM_LOBBY_TEAM_SIZE = {team_size}\nPROMOTER_REQUEST_JSON = {_lua_string(requested_json)}\nprint("[PROMOTER] script_loaded")\nprint("[PROMOTER] requested_config=" .. PROMOTER_REQUEST_JSON)\nprint("[PROMOTER] custom_lobby_observer_required")\n'''
    return f'''-- Generated Promoter virtual-lobby session. No retail assets are embedded.\nPROMOTER_REQUEST_JSON = {_lua_string(requested_json)}\nfunction Promoter_OnMatchStart()\n    print("[PROMOTER] match_start_callback")\nend\nprint("[PROMOTER] script_loaded")\nprint("[PROMOTER] requested_config=" .. PROMOTER_REQUEST_JSON)\nGame_StartSkirmish({_lua_string(scenario)}, "Promoter_OnMatchStart")\nprint("[PROMOTER] start_skirmish_called")\n'''


def webui_schema() -> dict[str, Any]:
    verified_maps = [
        item
        for item in MAP_CATALOG.values()
        if item.id in VERIFIED_DIRECT_MAP_IDS and item.direct_start_supported
    ]
    map_sizes = [
        {
            "team_size": team_size,
            "slots": team_size * 2,
            "label": f"{team_size}v{team_size}",
            "map_ids": [
                item.id for item in verified_maps if item.slots == team_size * 2
            ],
        }
        for team_size in range(1, 5)
    ]
    spectator_slots = [
        SlotConfiguration(1, "computer", 1, "soviet", "standard"),
        *[SlotConfiguration(index, team=1) for index in range(2, 5)],
        SlotConfiguration(5, "computer", 2, "german", "standard"),
        *[SlotConfiguration(index, team=2, faction="german") for index in range(6, 9)],
    ]
    spectator_default = TrainingRequest(
        lobby=LobbyConfiguration(
            map_id="across_the_rhine_2v2",
            local_role="external_observer",
            slots=spectator_slots,
        ),
        runtime=RuntimeConfiguration(episodes=100, speed=16.0),
    )
    return {
        "maps": [asdict(item) for item in verified_maps],
        "map_sizes": map_sizes,
        "map_catalog": {
            "audited": len(MAP_CATALOG),
            "exposed_verified": len(verified_maps),
            "hidden_unverified": len(MAP_CATALOG) - len(verified_maps),
        },
        "factions": list(FACTIONS),
        "difficulties": list(DIFFICULTIES),
        "webui_difficulties": list(DIFFICULTIES),
        "controllers": list(CONTROLLERS),
        "player_limit": 1,
        "modes": list(MODES),
        "starting_resources": list(STARTING_RESOURCES),
        "starting_positions": list(STARTING_POSITIONS),
        "fog_modes": list(FOG_MODES),
        "default": spectator_default.public_dict(),
        "local_roles": ["external_observer", "manual_player"],
        "human_playable_controller_exposed": True,
    }
