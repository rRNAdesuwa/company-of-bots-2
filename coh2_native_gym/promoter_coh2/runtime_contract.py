"""Adapter-only runtime contract for isolated, non-visual training.

The controller owns orchestration and validation.  A platform adapter may
launch the pinned retail process and translate its native/SCAR telemetry into
this contract, but it may never claim an already-running process as its own.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .lobby import TrainingRequest


@dataclass
class RuntimeObservation:
    pid: int | None = None
    process_alive: bool = False
    steam_authorized: bool = False
    steam_authority: str = "SteamAPI inside the original game process"
    authorization: dict[str, Any] = field(default_factory=dict)
    script_loaded: bool = False
    start_called: bool = False
    in_match: bool = False
    world_ticks: int | None = None
    # Achieved simulation-seconds / wall-clock-seconds ratio.  A requested
    # multiplier is never accepted as speed evidence.
    measured_speed: float = 0.0
    map_id: str | None = None
    scenario: str | None = None
    engine_scenario: str | None = None
    engine_win_condition: str | None = None
    mode: str | None = None
    victory_condition: str | None = None
    ticket_count: int | None = None
    starting_resources: str | None = None
    starting_positions: str | None = None
    fog_of_war: str | None = None
    population_cap: int | None = None
    slots: list[dict[str, Any]] = field(default_factory=list)
    # Raw observer evidence is kept in engine team-index order (team 0 at
    # index 0). Persist it so terminal labels cannot confuse UI/player order
    # with the engine's team order.
    team_tickers: list[int | None] = field(default_factory=list)
    observer_players: list[dict[str, Any]] = field(default_factory=list)
    read_only_observer: bool = False
    outbound_query_commands: int = 0
    outbound_game_command_attempts: int = 0
    outbound_game_commands_executed: int = 0
    resources: dict[str, Any] = field(default_factory=dict)
    entities: list[dict[str, Any]] = field(default_factory=list)
    # CAPABILITY_TRAVERSAL_ASSURANCE_PLAN.md section 8: engine evidence for
    # buildings (blueprint, heading, orientation, build progress, production
    # queue with ordered items and item types) and placement hints (valid and
    # invalid samples with builder squad id, blueprint, position, facing and
    # orientation).  Each queue change is written as a timed snapshot by the
    # sampler; the observation carries the latest snapshot.
    buildings: list[dict[str, Any]] = field(default_factory=list)
    placement_hints: list[dict[str, Any]] = field(default_factory=list)
    # Raw strategy-state transport only.  No legacy fixed-width encoder or
    # small policy model is permitted to consume this field.
    strategic_state: dict[str, Any] = field(default_factory=dict)
    event_sequence: int = 0
    events_emitted: int = 0
    coordinate_samples: int = 0
    events_path: str = ""
    state_path: str = ""
    # Standard-AI imitation samples are invalid unless these are produced by
    # the native AI command-dispatch hook and per-player FOW state sampler.
    native_ai_commands: int = 0
    native_ai_command_stream_path: str = ""
    native_ai_command_capture_loss_count: int = 0
    perceived_state_path: str = ""
    perceived_state_coverage_complete: bool = False
    fog_leak_count: int = 0
    winner_team: int | None = None
    winner_source: str = ""
    terminal_reason: str = ""
    replay: str = ""
    replay_export: str = ""
    last_event: str = "prepared"


@dataclass(frozen=True)
class OwnedRuntimeSession:
    """A session returned only by the adapter call that created it."""

    pid: int
    ownership_token: str
    create_time: float = 0.0

    def validate(self) -> None:
        if self.pid <= 0:
            raise ValueError("runtime adapter returned an invalid PID")
        if not self.ownership_token:
            raise ValueError("runtime adapter did not provide an ownership token")
        if self.create_time < 0:
            raise ValueError("runtime adapter returned an invalid process creation time")


@dataclass
class AuthorizationEvidence:
    native_path_intact: bool
    authority: str = "SteamAPI inside the original game process"
    details: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


@dataclass
class BootstrapEvidence:
    script_loaded: bool
    start_called: bool
    accepted: dict[str, Any] = field(default_factory=dict)
    failure: str = ""


@dataclass
class RuntimePoll:
    observation: RuntimeObservation
    terminal: bool = False
    failure: str = ""


@dataclass(frozen=True)
class ShutdownEvidence:
    """Proof that an adapter-owned runtime left no training residue."""

    process_exited: bool
    ports_released: bool
    loose_files_restored: bool
    residual_pids: tuple[int, ...] = ()
    residual_ports: tuple[int, ...] = ()
    residual_files: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return bool(
            self.process_exited
            and self.ports_released
            and self.loose_files_restored
            and not self.residual_pids
            and not self.residual_ports
            and not self.residual_files
        )


class TrainingRuntimeAdapter(Protocol):
    """Narrow boundary between orchestration and platform-specific launch."""

    name: str
    available: bool
    # True only after the adapter has implemented and self-tested lossless,
    # native AI command-dispatch capture. State polling/replay inference does
    # not satisfy this capability.
    native_ai_command_capture_available: bool
    # True only when the adapter starts a real custom/multiplayer lobby with
    # one continuously neutralised local observer row and exactly the requested
    # true-AI combat roster. Game_StartSkirmish does not satisfy this capability
    # because it fills the map-defined roster and keeps the local human armed.
    custom_lobby_observer_available: bool

    def launch(self, request: TrainingRequest, job_dir: Path) -> OwnedRuntimeSession: ...

    def authorize(self, session: OwnedRuntimeSession) -> AuthorizationEvidence: ...

    def bootstrap(
        self,
        session: OwnedRuntimeSession,
        request: TrainingRequest,
        script_path: Path,
        episode: int,
    ) -> BootstrapEvidence: ...

    def poll(
        self,
        session: OwnedRuntimeSession,
        request: TrainingRequest,
        episode: int,
        timeout: float,
        stop_event: threading.Event,
    ) -> RuntimePoll: ...

    def shutdown(self, session: OwnedRuntimeSession) -> ShutdownEvidence: ...


class DecisionTraceRecorder(Protocol):
    """Optional fail-closed observer for live policy decisions."""

    def prepare(self, job_dir: Path, request: TrainingRequest, job_id: str) -> None: ...

    def record(
        self,
        episode: int,
        observation: RuntimeObservation,
        *,
        terminal: bool,
    ) -> None: ...

class UnavailableRuntimeAdapter:
    """Safe default: task generation works, external execution does not."""

    name = "unconfigured"
    available = False
    native_ai_command_capture_available = False
    custom_lobby_observer_available = False

    @staticmethod
    def _unavailable() -> RuntimeError:
        return RuntimeError("no live runtime adapter is configured for isolated port 8877")

    def launch(self, request: TrainingRequest, job_dir: Path) -> OwnedRuntimeSession:
        raise self._unavailable()

    def authorize(self, session: OwnedRuntimeSession) -> AuthorizationEvidence:
        raise self._unavailable()

    def bootstrap(
        self,
        session: OwnedRuntimeSession,
        request: TrainingRequest,
        script_path: Path,
        episode: int,
    ) -> BootstrapEvidence:
        raise self._unavailable()

    def poll(
        self,
        session: OwnedRuntimeSession,
        request: TrainingRequest,
        episode: int,
        timeout: float,
        stop_event: threading.Event,
    ) -> RuntimePoll:
        raise self._unavailable()

    def shutdown(self, session: OwnedRuntimeSession) -> ShutdownEvidence:
        raise self._unavailable()
