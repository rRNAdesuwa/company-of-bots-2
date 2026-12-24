"""Isolated file-backed channel for the capability-walk SCAR agent."""

from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


RESOURCE_PRODUCER_VERSION = "soviet_ai_resource_owner_v1"
RESOURCE_INCOME_UNITS = "resource_per_game_second"
RESOURCE_INCOME_SEMANTICS = "engine_Player_GetResourceRate_not_independently_upkeep_adjusted"
RESOURCE_UNITS_SOURCE = "local_official_BIA_ScarFunctions_API_Player_GetResourceRate_per_second"
RESOURCE_NAMES = ("manpower", "munition", "fuel")


def validate_ai_resource_binding(auxiliary: dict[str, Any], observer: int) -> None:
    """Reject unbound resource scalars, including old observer-only envelopes."""
    if type(observer) is not int or observer <= 0 or not isinstance(auxiliary, dict):
        raise ValueError("invalid resource observer identity")
    if auxiliary.get("available") is not True:
        raise ValueError("resource callback is unavailable")
    for key in ("observer_player_id", "resource_player_id", "resource_request_observer_id"):
        if type(auxiliary.get(key)) is not int or auxiliary[key] != observer:
            raise ValueError("resource player/request identity mismatch")
    if (auxiliary.get("resource_player_race") != "soviet"
            or auxiliary.get("resource_player_is_ai") is not True
            or auxiliary.get("resource_player_ai_enabled") is not True
            or auxiliary.get("resource_player_is_human") is not False):
        raise ValueError("resources are not from the selected nonhuman Soviet AI")
    if (auxiliary.get("resource_producer_version") != RESOURCE_PRODUCER_VERSION
            or auxiliary.get("resource_binding_verified") is not True
            or auxiliary.get("resource_binding_verification_scope") != "request_ack_getter_owner_equality_not_effect_or_tick_mapping"
            or auxiliary.get("resource_runtime_units_calibrated") is not False
            or auxiliary.get("resource_tick_mapping_proved") is not False
            or auxiliary.get("resource_balance_getter") != "Player_GetResource"
            or auxiliary.get("resource_income_getter") != "Player_GetResourceRate"
            or auxiliary.get("resource_clock_getter") != "World_GetGameTime"
            or auxiliary.get("resource_income_units_source") != RESOURCE_UNITS_SOURCE
            or auxiliary.get("resource_clock_units") != "game_seconds"
            or auxiliary.get("resource_income_units") != RESOURCE_INCOME_UNITS
            or auxiliary.get("resource_income_semantics") != RESOURCE_INCOME_SEMANTICS):
        raise ValueError("resource producer/clock/income contract mismatch")
    for key in ("game_time", "resource_callback_game_time"):
        value = auxiliary.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid resource callback game clock")
    if auxiliary["game_time"] != auxiliary["resource_callback_game_time"]:
        raise ValueError("resource scalars were not stamped by the same callback")
    for key in ("resources", "resource_income_rates"):
        values = auxiliary.get(key)
        if not isinstance(values, dict) or set(values) != set(RESOURCE_NAMES):
            raise ValueError("incomplete resource balance/income vector")
        if any(type(value) not in (int, float) or not math.isfinite(value)
               or (key == "resources" and value < 0) for value in values.values()):
            raise ValueError("invalid resource balance/income scalar")
    source = auxiliary.get("resource_source")
    if not isinstance(source, dict) or source.get("command") != "GET_VISIBILITY":
        raise ValueError("missing resource request provenance")
    sequence = auxiliary.get("resource_callback_sequence")
    if (type(sequence) is not int or sequence <= 0
            or type(source.get("ack_sequence")) is not int or source["ack_sequence"] != sequence
            or type(source.get("request_observer_player_id")) is not int
            or source["request_observer_player_id"] != observer
            or type(source.get("request_target_id")) is not int or source["request_target_id"] != observer
            or source.get("ack_status") not in ("ok", "ready")):
        raise ValueError("resource callback/request acknowledgement mismatch")
    for key in ("command_path", "ack_path"):
        if not isinstance(source.get(key), str) or not source[key]:
            raise ValueError("missing resource channel path provenance")
    for key in ("ack_message_sha256", "request_points_sha256"):
        value = source.get(key)
        if (not isinstance(value, str) or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)):
            raise ValueError("missing resource request/acknowledgement hash provenance")
    message, points = source.get("ack_message"), source.get("request_points_payload")
    if (not isinstance(message, str) or not isinstance(points, str)
            or hashlib.sha256(message.encode("utf-8")).hexdigest() != source["ack_message_sha256"]
            or hashlib.sha256(points.encode("utf-8")).hexdigest() != source["request_points_sha256"]):
        raise ValueError("resource raw request/acknowledgement hash mismatch")
    token = auxiliary.get("resource_callback_token")
    if (not isinstance(token, str) or not token
            or token != source.get("expected_session_token")):
        raise ValueError("resource callback does not match the expected session token")
    raw = source.get("raw_resource_fields")
    if not isinstance(raw, dict):
        raise ValueError("missing raw resource callback fields")
    try:
        acknowledged = parse_payload(message, reject_duplicates=True)
        if any(acknowledged.get(key) != value for key, value in raw.items()):
            raise ValueError("resource raw fields disagree with the acknowledged message")
        if (raw["aux_available"] != "1" or raw["aux_resource_available"] != "1"
                or int(raw["aux_observer_id"]) != observer
                or int(raw["aux_resource_player_id"]) != observer
                or int(raw["aux_resource_request_observer_id"]) != observer
                or int(raw["aux_resource_callback_sequence"]) != sequence
                or raw["aux_resource_callback_token"] != token
                or raw["aux_resource_player_race"] != "soviet"
                or raw["aux_resource_player_is_ai"] != "1"
                or raw["aux_resource_player_ai_enabled"] != "1"
                or raw["aux_resource_player_is_human"] != "0"
                or raw["aux_resource_producer_version"] != RESOURCE_PRODUCER_VERSION
                or raw["aux_resource_balance_getter"] != "Player_GetResource"
                or raw["aux_resource_income_getter"] != "Player_GetResourceRate"
                or raw["aux_resource_clock_getter"] != "World_GetGameTime"
                or raw["aux_resource_income_units_source"] != RESOURCE_UNITS_SOURCE
                or raw["aux_resource_clock_units"] != "game_seconds"
                or raw["aux_resource_income_units"] != RESOURCE_INCOME_UNITS
                or raw["aux_resource_income_semantics"] != RESOURCE_INCOME_SEMANTICS
                or float(raw["aux_game_time"]) != auxiliary["game_time"]
                or float(raw["aux_resource_callback_game_time"]) != auxiliary["game_time"]
                or any(float(raw[f"aux_{name}"]) != auxiliary["resources"][name]
                       or float(raw[f"aux_{name}_rate"]) != auxiliary["resource_income_rates"][name]
                       for name in RESOURCE_NAMES)):
            raise ValueError("resource decoded values disagree with the raw callback")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid raw resource callback provenance") from exc
    population = auxiliary.get("resource_population")
    if population is not None:
        if not isinstance(population, dict) or type(population.get("available")) is not bool:
            raise ValueError("invalid resource population availability")
        if population["available"]:
            if any(type(population.get(key)) not in (int, float)
                   or not math.isfinite(population[key]) or population[key] < 0 for key in ("used", "cap")):
                raise ValueError("invalid resource owner population")
        elif population.get("used") is not None or population.get("cap") is not None:
            raise ValueError("unavailable population cannot carry fallback values")


@dataclass(frozen=True)
class ScarAck:
    sequence: int
    status: str
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status.casefold() in {"ok", "ready"}


@dataclass(frozen=True)
class SquadObservation:
    id: int
    blueprint: str
    x: float
    y: float
    z: float
    heading: tuple[float, float, float]
    orientation_radians: float
    production_queue: tuple[str, ...] = ()
    production_queue_types: tuple[int, ...] = ()
    active_command: str = ""
    active_handle: str = ""
    active_command_available: bool = False
    has_active_command: bool = False
    has_setup_weapon: bool = False
    retreating: bool = False
    has_team_weapon: bool = False
    has_vehicle: bool = False
    has_soldier: bool = False
    can_hold: bool = False
    holding: bool = False
    in_hold_squad: bool = False
    in_hold_entity: bool = False
    can_reinforce: bool = False
    reinforcing: bool = False
    entity_ids: tuple[int, ...] = ()
    alive_entity_ids: tuple[int, ...] = ()
    weapon_hardpoints: int = 0
    cover_queries: int = 0
    cover_level: float = 0.0
    cover_level_available: bool = False
    heavy_cover_count: int = 0
    light_cover_count: int = 0
    negative_cover_count: int = 0
    attack_target_available: bool = False
    attack_target_ids: tuple[int, ...] = ()
    health_percent: float = 0.0
    veterancy_rank: int = 0
    veterancy_rank_available: bool = False
    veterancy_experience: float = 0.0
    veterancy_experience_available: bool = False


@dataclass(frozen=True)
class BuildingObservation:
    id: int
    blueprint: str
    x: float
    y: float
    z: float
    heading: tuple[float, float, float]
    orientation_radians: float
    build_progress: float
    production_queue: tuple[str, ...]
    production_queue_types: tuple[int, ...]
    production_queue_available: bool = True


@dataclass(frozen=True)
class EconomyObservation:
    """Raw engine economy sample.

    ``Player_GetResourceRate`` reports resources per simulation second. Keep
    that engine-native value for auditability and expose explicit per-minute
    properties for the strategic reward contract.
    """

    game_time: float
    manpower_rate: float
    munitions_rate: float
    fuel_rate: float
    strategic_points_owned: int
    strategic_points_total: int
    game_time_available: bool = True
    manpower_rate_available: bool = True
    munitions_rate_available: bool = True
    fuel_rate_available: bool = True
    strategic_points_available: bool = True

    @property
    def strategic_training_ready(self) -> bool:
        return bool(
            self.game_time_available
            and self.munitions_rate_available
            and self.fuel_rate_available
            and self.strategic_points_available
        )

    @property
    def manpower_per_minute(self) -> float:
        return self.manpower_rate * 60.0

    @property
    def munitions_per_minute(self) -> float:
        return self.munitions_rate * 60.0

    @property
    def fuel_per_minute(self) -> float:
        return self.fuel_rate * 60.0

    def to_dict(self) -> dict[str, float | int | bool]:
        payload: dict[str, float | int | bool] = asdict(self)
        payload.update(
            {
                "manpower_per_minute": self.manpower_per_minute,
                "munitions_per_minute": self.munitions_per_minute,
                "fuel_per_minute": self.fuel_per_minute,
                "strategic_training_ready": self.strategic_training_ready,
            }
        )
        return payload


@dataclass(frozen=True)
class StrategicPointObservation:
    id: int
    x: float
    y: float
    z: float
    blueprint: str = ""
    owner_id: int | None = None


class ScarCommandError(RuntimeError):
    def __init__(self, command: str, ack: ScarAck) -> None:
        super().__init__(f"{command} failed: {ack.status}: {ack.message}")
        self.command = command
        self.ack = ack


def capability_ack_path() -> Path:
    return (
        Path.home()
        / "Documents"
        / "My Games"
        / "Company of Heroes 2"
        / "__promoter_capability_ack.txt"
    )


def parse_census(value: str) -> dict[int, tuple[int, int]]:
    """Parse a per-player visibility census, e.g. "1001:8/8,1003:3/8".

    COH2 built-in AI ignores fog and answers true for every point, so this
    census is the only signal that separates an omniscient observer from a
    fog-limited one.
    """
    census: dict[int, tuple[int, int]] = {}
    for entry in value.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        player_text, _, ratio = entry.partition(":")
        seen_text, _, sampled_text = ratio.partition("/")
        try:
            census[int(player_text)] = (int(seen_text), int(sampled_text))
        except ValueError:
            continue
    return census


def parse_payload(message: str, *, reject_duplicates: bool = False) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in message.split(";"):
        key, separator, value = field.partition("=")
        if separator and key:
            key = key.strip()
            if reject_duplicates and key in result:
                raise ValueError(f"duplicate SCAR reply field: {key}")
            result[key] = value.strip()
    return result


def _number(payload: dict[str, str], key: str, cast: type[int] | type[float]) -> int | float:
    try:
        value = cast(payload[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"SCAR payload has no valid {key!r}: {payload!r}") from exc
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"SCAR payload {key!r} is not finite")
    return value


def _items(value: str) -> tuple[str, ...]:
    return tuple(item for item in value.split(",") if item)


def _integers(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def _queue_item_types(value: str) -> tuple[int, ...]:
    result: list[int] = []
    for item in value.split(","):
        if not item:
            continue
        try:
            result.append(int(item))
        except ValueError:
            result.append(0)
    return tuple(result)


def parse_observer_auxiliary(fields: dict[str, str], observer: int, *,
                             request_source: dict[str, Any]) -> dict[str, Any]:
    if int(fields["aux_observer_id"]) != observer:
        raise ValueError("auxiliary observer identity mismatch")
    resources = {name: float(fields[f"aux_{name}"]) for name in RESOURCE_NAMES}
    game_time = float(fields["aux_game_time"])
    if not all(math.isfinite(value) and value >= 0 for value in [*resources.values(), game_time]):
        raise ValueError("invalid auxiliary scalar")
    squads, seen_squads, seen_entities = [], set(), set()
    for raw in fields["aux_squads"].split("/"):
        if not raw:
            continue
        identity, members = raw.split(":", 1)
        squad_id = int(identity)
        entity_ids = [int(value) for value in members.split(",") if value]
        if squad_id <= 0 or squad_id in seen_squads or len(entity_ids) != len(set(entity_ids)):
            raise ValueError("invalid or duplicated squad membership")
        if any(identity <= 0 or identity in seen_entities for identity in entity_ids):
            raise ValueError("entity appears in more than one owned squad")
        seen_squads.add(squad_id)
        seen_entities.update(entity_ids)
        squads.append({"id": squad_id, "entity_ids": entity_ids})
    if len(squads) != int(fields["aux_squad_count"]):
        raise ValueError("auxiliary squad count mismatch")
    if "aux_squad_motion" in fields:
        by_id = {row["id"]: row for row in squads}
        seen_motion = set()
        for raw in fields["aux_squad_motion"].split("/"):
            if not raw:
                continue
            parts = raw.split(",")
            if len(parts) != 10:
                raise ValueError("invalid squad motion field count")
            identity = int(parts[0])
            if identity not in by_id or identity in seen_motion:
                raise ValueError("squad motion identity mismatch")
            seen_motion.add(identity)
            position = [float(value) for value in parts[1:4]]
            destination = [float(value) for value in parts[7:10]]
            flags = [int(value) for value in parts[4:7]]
            if any(value not in (0, 1) for value in flags) or not all(
                math.isfinite(value) for value in position + destination
            ):
                raise ValueError("invalid squad motion values")
            by_id[identity].update(position=position,
                has_destination=bool(flags[1]) if flags[0] else None,
                destination=destination if flags[0] and flags[1] and flags[2] else None)
        if seen_motion != seen_squads:
            raise ValueError("squad motion census incomplete")
    for key in ("aux_resource_player_is_ai", "aux_resource_player_ai_enabled", "aux_resource_player_is_human"):
        if fields[key] not in ("0", "1"):
            raise ValueError("invalid resource player role flag")
    resource_fields = {
        "resource_player_id": int(fields["aux_resource_player_id"]),
        "resource_player_race": fields["aux_resource_player_race"],
        "resource_player_is_ai": fields["aux_resource_player_is_ai"] == "1",
        "resource_player_ai_enabled": fields["aux_resource_player_ai_enabled"] == "1",
        "resource_player_is_human": fields["aux_resource_player_is_human"] == "1",
        "resource_request_observer_id": int(fields["aux_resource_request_observer_id"]),
        "resource_callback_sequence": int(fields["aux_resource_callback_sequence"]),
        "resource_callback_token": fields["aux_resource_callback_token"],
        "resource_callback_game_time": float(fields["aux_resource_callback_game_time"]),
        "resource_producer_version": fields["aux_resource_producer_version"],
        "resource_binding_verified": True,
        "resource_binding_verification_scope": "request_ack_getter_owner_equality_not_effect_or_tick_mapping",
        "resource_balance_getter": fields["aux_resource_balance_getter"],
        "resource_income_getter": fields["aux_resource_income_getter"],
        "resource_clock_getter": fields["aux_resource_clock_getter"],
        "resource_income_units_source": fields["aux_resource_income_units_source"],
        "resource_runtime_units_calibrated": False,
        "resource_tick_mapping_proved": False,
        "resource_clock_units": fields["aux_resource_clock_units"],
        "resource_income_rates": {name: float(fields[f"aux_{name}_rate"]) for name in RESOURCE_NAMES},
        "resource_income_units": fields["aux_resource_income_units"],
        "resource_income_semantics": fields["aux_resource_income_semantics"],
        "resource_source": {**request_source, "raw_resource_fields": {
            key: value for key, value in fields.items()
            if key.startswith("aux_resource_") or key in ("aux_available", "aux_observer_id", "aux_game_time")
            or key in {f"aux_{name}" for name in RESOURCE_NAMES}
            or key in {f"aux_{name}_rate" for name in RESOURCE_NAMES}}},
    }
    validate_ai_resource_binding({"available": True, "observer_player_id": observer, "game_time": game_time,
                                  "resources": resources, **resource_fields}, observer)
    population = {"available": False, "used": None, "cap": None}
    if "aux_resource_population_available" in fields:
        if fields["aux_resource_population_available"] not in ("0", "1"):
            raise ValueError("invalid resource population availability")
        if fields["aux_resource_population_available"] == "1":
            used, cap = float(fields["aux_resource_population_used"]), float(fields["aux_resource_population_cap"])
            if any(not math.isfinite(v) or v < 0 for v in (used, cap)):
                raise ValueError("invalid resource owner population")
            population = {"available": True, "used": used, "cap": cap}
    resource_fields["resource_population"] = population
    from .target_census import parse_target_census
    targets = parse_target_census(fields, observer)
    return {"available": True, "schema": "soviet_ai_resource_auxiliary_v4", "observer_player_id": observer,
            "game_time": game_time, "resources": resources, "squads": squads,
            "source": ("same SCAR callback; own scalars and engine-visible targets" if targets
                       else "same SCAR callback as visibility; own player only"), **targets, **resource_fields}


class CapabilityScarChannel:
    """Use only the capability-specific command and acknowledgement files."""

    def __init__(
        self,
        game_root: str | Path,
        *,
        runtime_dir: str | Path | None = None,
        ack_path: str | Path | None = None,
        session_token: str | None = None,
    ) -> None:
        root = Path(game_root).resolve()
        self.runtime_dir = (
            Path(runtime_dir).resolve()
            if runtime_dir is not None
            else root / "promoter_capability_runtime"
        )
        self.command_path = self.runtime_dir / "command.txt"
        self.ack_path = Path(ack_path).resolve() if ack_path is not None else capability_ack_path()
        self._sequence = max(int(time.time_ns() // 1_000_000), 1)
        #: Player-id -> (points seen, points sampled) from the most recent
        #: visibility call.  Recorded so a live run can prove which observer is
        #: actually fog-limited instead of assuming it.
        self.last_census: dict[int, tuple[int, int]] = {}
        self.last_auxiliary: dict[str, Any] = {}
        # Must come from the caller's current, independently registered native
        # session. Never adopt a token supplied only by a callback.
        self.expected_session_token = session_token
        self.visibility_cancelled: Callable[[], bool] | None = None

    @staticmethod
    def _lua_string(value: str) -> str:
        cleaned = str(value).replace("|", "_").replace("\r", " ").replace("\n", " ")
        return '"' + cleaned.replace("\\", "\\\\").replace('"', '\\"') + '"'

    def read_ack(self) -> ScarAck | None:
        try:
            line = self.ack_path.read_text(encoding="utf-8-sig").strip().splitlines()[-1]
            fields = line.split("|", 2)
            return ScarAck(int(fields[0]), fields[1], fields[2] if len(fields) > 2 else "")
        except (OSError, ValueError, IndexError):
            return None

    def send(
        self,
        command: str,
        *,
        player_index: int = 1,
        squad_id: int = 0,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        target_id: int = 0,
        queued: bool = False,
        blueprint: str = "-",
        direction_x: float = 0.0,
        direction_y: float = 0.0,
        direction_z: float = 0.0,
        timeout: float = 3.0,
        cancelled: Callable[[], bool] | None = None,
    ) -> ScarAck:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self._sequence += 1
        sequence = self._sequence
        fields = (
            str(sequence),
            self._lua_string(command.upper()),
            str(int(player_index)),
            str(int(squad_id)),
            f"{float(x):.6f}",
            f"{float(y):.6f}",
            f"{float(z):.6f}",
            str(int(target_id)),
            "1" if queued else "0",
            self._lua_string(blueprint or "-"),
            f"{float(direction_x):.6f}",
            f"{float(direction_y):.6f}",
            f"{float(direction_z):.6f}",
        )
        temporary = self.command_path.with_name(f".{self.command_path.name}.{sequence}.tmp")
        temporary.write_text("return {" + ", ".join(fields) + "}\n", encoding="utf-8", newline="\n")
        replace_deadline = time.monotonic() + 2.0
        while True:
            try:
                os.replace(temporary, self.command_path)
                break
            except OSError:
                if time.monotonic() >= replace_deadline:
                    raise
                time.sleep(0.025)
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() <= deadline:
            ack = self.read_ack()
            if ack is not None and ack.sequence == sequence:
                return ack
            if cancelled is not None and cancelled():
                return ScarAck(sequence, "cancelled", "native world ended before query acknowledgement")
            time.sleep(0.02)
        return ScarAck(sequence, "timeout", "capability SCAR agent did not acknowledge command")

    def checked(self, command: str, **fields: Any) -> ScarAck:
        ack = self.send(command, **fields)
        if not ack.ok:
            raise ScarCommandError(command.upper(), ack)
        return ack

    def ping(self, *, timeout: float = 3.0) -> ScarAck:
        return self.checked("PING", timeout=timeout)

    def visibility(
        self,
        points: Sequence[tuple[float, float, float]],
        *,
        observer_player_id: int = 1004,
        timeout: float = 30.0,
    ) -> list[bool]:
        """Ask the engine which of the given world points the observer can see.

        This is the authoritative fog-of-war answer: it is the same
        Player_CanSeePosition call mission scripts use, evaluated for the AI
        player whose policy is being imitated (1004 = the Soviet Standard AI).
        Anything the engine reports as not visible must never reach the model.

        Points are batched into a single command; the bridge answers with one
        flag per point in request order.
        """
        self.last_auxiliary = {}
        if not isinstance(self.expected_session_token, str) or not self.expected_session_token:
            raise ValueError("resource visibility requires the current registered session token")
        if not points:
            return []
        payload = ";".join(f"{float(x):.1f},{float(y):.1f},{float(z):.1f}" for x, y, z in points)
        ack = self.checked(
            "GET_VISIBILITY",
            target_id=int(observer_player_id),
            blueprint=payload,
            timeout=timeout,
            cancelled=self.visibility_cancelled,
        )
        fields = parse_payload(ack.message, reject_duplicates=True)
        if int(fields.get("observer_id", "0")) != observer_player_id:
            raise ValueError("visibility reply has the wrong observer identity")
        self.last_census = parse_census(fields.get("census", ""))
        if fields.get("aux_available") == "1":
            try:
                self.last_auxiliary = parse_observer_auxiliary(fields, observer_player_id, request_source={
                    "command": "GET_VISIBILITY", "request_target_id": int(observer_player_id),
                    "request_observer_player_id": int(observer_player_id),
                    "expected_session_token": self.expected_session_token,
                    "ack_sequence": ack.sequence, "ack_status": ack.status.casefold(),
                    "command_path": str(self.command_path), "ack_path": str(self.ack_path),
                    "ack_message_sha256": hashlib.sha256(ack.message.encode("utf-8")).hexdigest(),
                    "ack_message": ack.message,
                    "request_point_count": len(points),
                    "request_points_payload": payload,
                    "request_points_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                })
            except (ValueError, KeyError) as exc:
                self.last_auxiliary = {"available": False, "error": str(exc)}
        bits = fields.get("visible", "")
        requested = int(fields.get("requested", "0") or 0)
        flags = [character == "1" for character in bits]
        if len(flags) != len(points) or requested != len(points):
            raise ValueError(
                "visibility reply does not match the request: "
                f"asked={len(points)} requested={requested} flags={len(flags)}"
            )
        return flags

    def economy_state(self, *, player_index: int = 1) -> EconomyObservation:
        payload = parse_payload(
            self.checked("GET_ECONOMY_STATE", player_index=player_index).message
        )
        return EconomyObservation(
            game_time=float(_number(payload, "game_time", float)),
            manpower_rate=float(_number(payload, "manpower_rate", float)),
            munitions_rate=float(_number(payload, "munition_rate", float)),
            fuel_rate=float(_number(payload, "fuel_rate", float)),
            strategic_points_owned=int(
                _number(payload, "strategic_points_owned", int)
            ),
            strategic_points_total=int(
                _number(payload, "strategic_points_total", int)
            ),
            game_time_available=payload.get("game_time_available") == "1",
            manpower_rate_available=payload.get("manpower_rate_available") == "1",
            munitions_rate_available=payload.get("munition_rate_available") == "1",
            fuel_rate_available=payload.get("fuel_rate_available") == "1",
            strategic_points_available=payload.get("strategic_points_available") == "1",
        )

    def list_squads(self, *, player_index: int = 1) -> list[int]:
        message = self.checked("LIST_SQUADS", player_index=player_index).message
        return [int(item) for item in parse_payload(message).get("squads", "").split(",") if item]

    def list_strategic_points(
        self, *, player_index: int = 1, timeout: float = 3.0
    ) -> list[StrategicPointObservation]:
        payload = parse_payload(
            self.checked("LIST_STRATEGIC_POINTS", player_index=player_index,
                         timeout=timeout).message
        )
        rows: list[StrategicPointObservation] = []
        for raw in payload.get("points", "").split("/"):
            if not raw:
                continue
            fields = raw.split(",")
            if len(fields) not in (4, 5, 6):
                raise ValueError(f"invalid strategic point row: {raw!r}")
            rows.append(
                StrategicPointObservation(
                    id=int(fields[0]),
                    x=float(fields[1]),
                    y=float(fields[2]),
                    z=float(fields[3]),
                    blueprint=fields[4] if len(fields) >= 5 else "",
                    owner_id=(
                        int(fields[5]) if len(fields) == 6 and int(fields[5]) > 0 else None
                    ),
                )
            )
        expected = int(_number(payload, "point_count", int))
        if len(rows) != expected:
            raise ValueError(
                f"strategic point count mismatch: expected {expected}, got {len(rows)}"
            )
        return rows

    def list_entities(self, *, player_index: int = 1) -> list[int]:
        message = self.checked("LIST_ENTITIES", player_index=player_index).message
        return [int(item) for item in parse_payload(message).get("entities", "").split(",") if item]

    def squad_info(self, squad_id: int, *, player_index: int = 1) -> SquadObservation:
        payload = parse_payload(
            self.checked("GET_SQUAD_INFO", player_index=player_index, squad_id=squad_id).message
        )
        hx, hy, hz = (_number(payload, key, float) for key in ("hx", "hy", "hz"))
        return SquadObservation(
            id=int(_number(payload, "id", int)),
            blueprint=payload.get("bp", ""),
            x=float(_number(payload, "x", float)),
            y=float(_number(payload, "y", float)),
            z=float(_number(payload, "z", float)),
            heading=(float(hx), float(hy), float(hz)),
            orientation_radians=math.atan2(float(hz), float(hx)),
            production_queue=_items(payload.get("queue", "")),
            production_queue_types=_queue_item_types(payload.get("queue_types", "")),
            active_command=payload.get("active_command", ""),
            active_handle=payload.get("active_handle", ""),
            active_command_available=payload.get("active_available", "0") == "1",
            has_active_command=payload.get("has_active_command", "0") == "1",
            has_setup_weapon=payload.get("has_setup_weapon", "0") == "1",
            retreating=payload.get("retreating", "0") == "1",
            has_team_weapon=payload.get("has_team_weapon", "0") == "1",
            has_vehicle=payload.get("has_vehicle", "0") == "1",
            has_soldier=payload.get("has_soldier", "0") == "1",
            can_hold=payload.get("can_hold", "0") == "1",
            holding=payload.get("holding", "0") == "1",
            in_hold_squad=payload.get("in_hold_squad", "0") == "1",
            in_hold_entity=payload.get("in_hold_entity", "0") == "1",
            can_reinforce=payload.get("can_reinforce", "0") == "1",
            reinforcing=payload.get("reinforcing", "0") == "1",
            entity_ids=_integers(payload.get("entity_ids", "")),
            alive_entity_ids=_integers(payload.get("alive_entity_ids", "")),
            weapon_hardpoints=int(payload.get("weapon_hardpoints", "0") or 0),
            cover_queries=int(payload.get("cover_queries", "0") or 0),
            cover_level=float(payload.get("cover_level", "0") or 0.0),
            cover_level_available=(
                payload.get("cover_level_available", "0") == "1"
            ),
            heavy_cover_count=int(payload.get("heavy_cover_count", "0") or 0),
            light_cover_count=int(payload.get("light_cover_count", "0") or 0),
            negative_cover_count=int(payload.get("negative_cover_count", "0") or 0),
            attack_target_available=payload.get("attack_target_available", "0") == "1",
            attack_target_ids=_integers(payload.get("attack_target_ids", "")),
            health_percent=float(payload.get("health_percent", "0") or 0.0),
            veterancy_rank=int(payload.get("veterancy_rank", "0") or 0),
            veterancy_rank_available=(
                payload.get("veterancy_rank_available", "0") == "1"
            ),
            veterancy_experience=float(
                payload.get("veterancy_experience", "0") or 0.0
            ),
            veterancy_experience_available=(
                payload.get("veterancy_experience_available", "0") == "1"
            ),
        )

    def building_info(self, entity_id: int, *, player_index: int = 1) -> BuildingObservation:
        payload = parse_payload(
            self.checked("GET_ENTITY_INFO", player_index=player_index, target_id=entity_id).message
        )
        hx, hy, hz = (_number(payload, key, float) for key in ("hx", "hy", "hz"))
        return BuildingObservation(
            id=int(_number(payload, "id", int)),
            blueprint=payload.get("bp", ""),
            x=float(_number(payload, "x", float)),
            y=float(_number(payload, "y", float)),
            z=float(_number(payload, "z", float)),
            heading=(float(hx), float(hy), float(hz)),
            orientation_radians=math.atan2(float(hz), float(hx)),
            build_progress=float(_number(payload, "build_progress", float)),
            production_queue=_items(payload.get("queue", "")),
            production_queue_types=_queue_item_types(payload.get("queue_types", "")),
            production_queue_available=payload.get("queue_available", "1") == "1",
        )

    def can_construct(
        self,
        squad_id: int,
        blueprint: str,
        x: float,
        z: float,
        *,
        orientation_radians: float = 0.0,
        player_index: int = 1,
    ) -> bool:
        facing_x = float(x) + math.cos(orientation_radians) * 10.0
        facing_z = float(z) + math.sin(orientation_radians) * 10.0
        payload = parse_payload(
            self.checked(
                "CAN_CONSTRUCT",
                player_index=player_index,
                squad_id=squad_id,
                x=x,
                z=z,
                blueprint=blueprint,
                direction_x=facing_x,
                direction_z=facing_z,
            ).message
        )
        return payload.get("placement_valid") == "1"

    def construct(
        self,
        squad_id: int,
        blueprint: str,
        x: float,
        z: float,
        *,
        orientation_radians: float = 0.0,
        player_index: int = 1,
    ) -> ScarAck:
        return self.checked(
            "CONSTRUCT",
            player_index=player_index,
            squad_id=squad_id,
            x=x,
            z=z,
            blueprint=blueprint,
            direction_x=float(x) + math.cos(orientation_radians) * 10.0,
            direction_z=float(z) + math.sin(orientation_radians) * 10.0,
        )

    def construct_paid(
        self,
        squad_id: int,
        blueprint: str,
        x: float,
        z: float,
        *,
        orientation_radians: float = 0.0,
        player_index: int = 1,
    ) -> ScarAck:
        """Issue a reviewed construction order with audited resource debit."""

        return self.checked(
            "CONSTRUCT_PAID",
            player_index=player_index,
            squad_id=squad_id,
            x=x,
            z=z,
            blueprint=blueprint,
            direction_x=float(x) + math.cos(orientation_radians) * 10.0,
            direction_z=float(z) + math.sin(orientation_radians) * 10.0,
        )

    def build_squad(
        self, producer_entity_id: int, blueprint: str, *, player_index: int = 1
    ) -> ScarAck:
        return self.checked(
            "BUILD_SQUAD",
            player_index=player_index,
            target_id=producer_entity_id,
            blueprint=blueprint,
        )
