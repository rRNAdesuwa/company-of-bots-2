"""Read-only world-state sampler for the reviewed COH2 build.

Output is deliberately limited to events, coordinates and scalar state.  It
does not capture pixels, meshes, audio, textures or other game assets.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import time
from ctypes import wintypes
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import psutil

from .runtime_contract import RuntimeObservation
from .scar_channel import ScarCommandError, validate_ai_resource_binding
from .session_observer import SessionObserverEvidence

#: Answers, per world point and in order, whether the observed player could see
#: it.  Implemented by CapabilityScarChannel.visibility over Player_CanSeePosition.
VisibilityProbe = Callable[[Sequence[tuple[float, float, float]]], list[bool]]


IS_WINDOWS = os.name == "nt"
WORLD_STATIC_RVA = 0x02DC7D30
WORLD_TICK_OFFSET = 0x18C
WORLD_GAME_STATE_OFFSET = 0x190
WORLD_TEAM_ARRAY_OFFSET = 0x130
WORLD_TEAM_ID_MAP_OFFSET = 0x1F0
TEAM_PLAYER_ID_OFFSET = 0x10
TEAM_DECIDED_FLAG_OFFSET = 0xA0
LOCAL_PLAYER_STATIC_RVA = 0x02DCD188
# These legacy local-player offsets have no selected-AI ownership witness.
# Keep their values only as explicitly unbound diagnostics, never AI balances.
RESOURCE_OFFSETS = {"manpower": 0xB8, "fuel": 0xBC, "munition": 0xC0}
POPULATION_OFFSET = 0x6C0
POPULATION_CAP_OFFSET = 0x6CC
ENTITY_ARRAY_BEGIN_RVA = 0x02DCBD58
ENTITY_ARRAY_END_RVA = 0x02DCBD60
ENTITY_GAME_ID_OFFSET = 0x68
ENTITY_OWNER_OFFSET = 0x118
ENTITY_POSITION_OFFSET = 0x164
# Struct offsets shared with the reviewed coh2_ai_lab readers, which use the
# identical entity array (0x2DCBD58) and the identical id/owner/position
# offsets.  Without them an observation can say where a unit is but never what
# it is, which caps what any imitation policy can learn.
ENTITY_BLUEPRINT_OFFSET = 0x108  # -> blueprint object; *(bp + 0x28) = path ptr
BLUEPRINT_PATH_OFFSET = 0x28
ENTITY_HEALTH_OFFSET = 0x1F0  # -> health object; +0x6C current, +0x70 max
HEALTH_CURRENT_OFFSET = 0x6C
HEALTH_MAX_OFFSET = 0x70
BLUEPRINT_READ_LIMIT = 192
BLUEPRINT_CACHE_LIMIT = 4096
#: Blueprint paths are stored with this prefix stripped; the remainder keeps the
#: race and category segments that classify_blueprint keys off.
BLUEPRINT_PREFIXES = ("ebps/", "ebps\\", "sbps/", "sbps\\")

if IS_WINDOWS:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _OpenProcess = _kernel32.OpenProcess
    _OpenProcess.restype = wintypes.HANDLE
    _OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _ReadProcessMemory = _kernel32.ReadProcessMemory
    _ReadProcessMemory.restype = wintypes.BOOL
    _ReadProcessMemory.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCVOID,
        wintypes.LPVOID,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.restype = wintypes.BOOL
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _EnumProcessModulesEx = _psapi.EnumProcessModulesEx
    _EnumProcessModulesEx.restype = wintypes.BOOL
    _EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE),
                                    wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    _GetModuleBaseNameW = _psapi.GetModuleBaseNameW
    _GetModuleBaseNameW.restype = wintypes.DWORD
    _GetModuleBaseNameW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]


class ReadOnlyProcessMemory:
    def __init__(self, pid: int) -> None:
        if not IS_WINDOWS:
            raise OSError("COH2 state sampling is Windows-only")
        self.pid = int(pid)
        self.handle: int | None = None

    def __enter__(self) -> "ReadOnlyProcessMemory":
        handle = _OpenProcess(0x0010 | 0x0400, False, self.pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.handle = int(handle)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.handle:
            _CloseHandle(self.handle)
            self.handle = None

    def read(self, address: int, size: int) -> bytes:
        if not self.handle:
            raise RuntimeError("process memory reader is not open")
        buffer = ctypes.create_string_buffer(int(size))
        read = ctypes.c_size_t()
        if not _ReadProcessMemory(
            self.handle, ctypes.c_void_p(int(address)), buffer, int(size), ctypes.byref(read)
        ):
            raise ctypes.WinError(ctypes.get_last_error(), f"ReadProcessMemory(0x{address:X})")
        if int(read.value) != int(size):
            raise OSError(f"short process-memory read at 0x{address:X}: {read.value}/{size}")
        return buffer.raw

    def u32(self, address: int) -> int:
        return struct.unpack("<I", self.read(address, 4))[0]

    def u64(self, address: int) -> int:
        return struct.unpack("<Q", self.read(address, 8))[0]

    def f32(self, address: int) -> float:
        return struct.unpack("<f", self.read(address, 4))[0]

    def cstring(self, address: int, limit: int = BLUEPRINT_READ_LIMIT) -> str:
        """Best-effort NUL-terminated read; returns "" on any failure.

        A path may sit at the very end of a mapped page, so a full-length read
        can fail where a shorter one succeeds.  Shrinking the window keeps the
        entity instead of dropping it over a cosmetic read error.
        """
        if not address:
            return ""
        raw: bytes | None = None
        for size in (limit, 96, 64, 32, 16):
            try:
                raw = self.read(address, size)
                break
            except OSError:
                continue
        if raw is None:
            return ""
        terminator = raw.find(b"\x00")
        if terminator >= 0:
            raw = raw[:terminator]
        return raw.decode("utf-8", errors="replace")


def normalise_blueprint(path: str) -> str:
    """Strip the leading asset prefix, keeping race and category segments."""
    text = (path or "").replace("\\", "/").strip()
    for prefix in BLUEPRINT_PREFIXES:
        marker = prefix.replace("\\", "/")
        if text.startswith(marker):
            return text[len(marker):]
    return text


def classify_blueprint(path: str) -> str:
    """Coarse, stable class from the blueprint path - never guessed from size.

    Mirrors the reviewed coh2_ai_lab classifier so both code paths agree on what
    a soldier, a vehicle and a building are.
    """
    parts = normalise_blueprint(path).split("/")
    joined = "/".join(parts)
    if "buildings" in parts or joined.startswith("buildings/") or joined.endswith("_building"):
        return "building"
    if "environment" in parts or joined.startswith("environment/"):
        return "environment"
    if "soldiers" in parts or joined.endswith("_soldier"):
        return "soldier"
    if "vehicles" in parts or joined.startswith("vehicles/"):
        return "vehicle"
    if "team_weapons" in parts or "heavy_weapons" in parts:
        return "team_weapon"
    return "other"


def _blueprint_path(memory: ReadOnlyProcessMemory, entity: int, cache: dict[int, str],
                    *, blueprint: int | None = None) -> str:
    """Blueprint path for an entity, cached per blueprint object.

    Every instance of a unit type shares one blueprint object, so a snapshot with
    thousands of entities resolves to a few dozen string reads.
    """
    try:
        if blueprint is None:
            blueprint = memory.u64(entity + ENTITY_BLUEPRINT_OFFSET)
        if not blueprint:
            return ""
        cached = cache.get(blueprint)
        if cached is not None:
            return cached
        path_pointer = memory.u64(blueprint + BLUEPRINT_PATH_OFFSET)
        path = normalise_blueprint(memory.cstring(path_pointer)) if path_pointer else ""
        if len(cache) < BLUEPRINT_CACHE_LIMIT:
            cache[blueprint] = path
        return path
    except (OSError, ValueError):
        return ""


def _health(memory: ReadOnlyProcessMemory, entity: int,
            *, health_object: int | None = None) -> tuple[float | None, float | None]:
    """(current, max) health, or (None, None) when the object is absent."""
    try:
        if health_object is None:
            health_object = memory.u64(entity + ENTITY_HEALTH_OFFSET)
        if not health_object:
            return None, None
        current, maximum = struct.unpack("<ff", memory.read(health_object + HEALTH_CURRENT_OFFSET, 8))
        if not (math.isfinite(current) and math.isfinite(maximum)):
            return None, None
        return round(float(current), 2), round(float(maximum), 2)
    except (OSError, ValueError):
        return None, None


def module_base(pid: int, module_name: str = "reliccoh2.exe") -> int:
    """Use the loader's image list; file-backed memory regions are not modules."""
    wanted = module_name.casefold()
    with ReadOnlyProcessMemory(pid) as memory:
        capacity = 256
        for _ in range(3):
            modules = (wintypes.HMODULE * capacity)()
            needed = wintypes.DWORD()
            if not _EnumProcessModulesEx(memory.handle, modules, ctypes.sizeof(modules),
                                         ctypes.byref(needed), 3):
                raise ctypes.WinError(ctypes.get_last_error())
            count = needed.value // ctypes.sizeof(wintypes.HMODULE)
            if count > capacity:
                if count > 16384:
                    raise OSError("unexpected native module count")
                capacity = count
                continue
            for handle in modules[:count]:
                name = ctypes.create_unicode_buffer(260)
                if _GetModuleBaseNameW(memory.handle, handle, name, len(name)) and name.value.casefold() == wanted:
                    return int(handle)
            return 0
    raise OSError("native module list did not stabilize")


def _lookup_team(memory: ReadOnlyProcessMemory, map_object: int, player_id: int) -> int | None:
    if not map_object:
        return None
    begin = memory.u64(map_object + 0x20)
    end = memory.u64(map_object + 0x28)
    if not begin or end < begin or (end - begin) % 8:
        return None
    count = (end - begin) // 8
    if not 0 < count <= 1_000_000:
        return None
    lo, hi = 0, count
    while lo < hi:
        mid = (lo + hi) // 2
        key, value = struct.unpack("<II", memory.read(begin + mid * 8, 8))
        if key == player_id:
            return int(value) + 1
        if key < player_id:
            lo = mid + 1
        else:
            hi = mid
    return None


def _winner_team(memory: ReadOnlyProcessMemory, world: int) -> int | None:
    if memory.u32(world + WORLD_GAME_STATE_OFFSET) != 1:
        return None
    begin = memory.u64(world + WORLD_TEAM_ARRAY_OFFSET)
    end = memory.u64(world + WORLD_TEAM_ARRAY_OFFSET + 8)
    if not begin or end < begin or (end - begin) % 8:
        return -1
    count = (end - begin) // 8
    if not 0 < count <= 64:
        return -1
    map_object = memory.u64(world + WORLD_TEAM_ID_MAP_OFFSET)
    winners: list[int] = []
    for index in range(count):
        team = memory.u64(begin + index * 8)
        if not team or memory.read(team + TEAM_DECIDED_FLAG_OFFSET, 1)[0] != 0:
            continue
        player_id = memory.u32(team + TEAM_PLAYER_ID_OFFSET)
        winners.append(_lookup_team(memory, map_object, player_id) or index + 1)
    return winners[0] if len(winners) == 1 else -1


def _local_player(memory: ReadOnlyProcessMemory, base: int) -> int:
    first = memory.u64(base + LOCAL_PLAYER_STATIC_RVA)
    return memory.u64(first + 0x10) if first else 0


def _entities(
    memory: ReadOnlyProcessMemory, base: int, *, max_entities: int = 100_000
) -> list[dict[str, Any]]:
    begin = memory.u64(base + ENTITY_ARRAY_BEGIN_RVA)
    end = memory.u64(base + ENTITY_ARRAY_END_RVA)
    if not begin or end < begin or (end - begin) % 8:
        return []
    count = (end - begin) // 8
    if not 0 < count <= max_entities:
        return []
    rows: list[dict[str, Any]] = []
    # Shared across the whole snapshot: every instance of a unit type resolves
    # to the same blueprint object, so this collapses thousands of string reads
    # into a few dozen.
    blueprint_cache: dict[int, str] = {}
    kind_cache: dict[str, str] = {}
    owner_cache: dict[int, int] = {}
    try:
        pointers = memory.read(begin, count * 8)
    except OSError:
        # A concurrent array replacement must not turn a partially readable
        # snapshot into an empty world. Retain the old per-pointer fallback.
        pointers = None
    for index in range(count):
        try:
            entity = (struct.unpack_from("<Q", pointers, index * 8)[0] if pointers is not None
                      else memory.u64(begin + index * 8))
            if not entity:
                continue
            try:
                start = ENTITY_GAME_ID_OFFSET
                header = memory.read(entity + start, ENTITY_HEALTH_OFFSET + 8 - start)
                entity_id = struct.unpack_from("<I", header, 0)[0]
                x, y, z = struct.unpack_from("<fff", header, ENTITY_POSITION_OFFSET - start)
                owner = struct.unpack_from("<Q", header, ENTITY_OWNER_OFFSET - start)[0]
                blueprint_object = struct.unpack_from("<Q", header, ENTITY_BLUEPRINT_OFFSET - start)[0]
                health_object = struct.unpack_from("<Q", header, ENTITY_HEALTH_OFFSET - start)[0]
            except OSError:
                # Optional metadata may be unreadable while identity and
                # position remain valid. Preserve the previous fallback.
                entity_id = memory.u32(entity + ENTITY_GAME_ID_OFFSET)
                x, y, z = struct.unpack("<fff", memory.read(entity + ENTITY_POSITION_OFFSET, 12))
                owner = memory.u64(entity + ENTITY_OWNER_OFFSET)
                blueprint_object = health_object = None
            if entity_id <= 0:
                continue
            if not all(math.isfinite(value) for value in (x, y, z)):
                continue
            if owner and owner not in owner_cache:
                owner_cache[owner] = memory.u32(owner + TEAM_PLAYER_ID_OFFSET)
            owner_id = owner_cache[owner] if owner else None
            blueprint = _blueprint_path(memory, entity, blueprint_cache, blueprint=blueprint_object)
            kind = kind_cache.get(blueprint)
            if kind is None:
                kind = classify_blueprint(blueprint)
                if len(kind_cache) < BLUEPRINT_CACHE_LIMIT:
                    kind_cache[blueprint] = kind
            health, health_max = _health(memory, entity, health_object=health_object)
            rows.append(
                {
                    "id": int(entity_id),
                    "owner_id": owner_id,
                    "x": round(float(x), 4),
                    "y": round(float(y), 4),
                    "z": round(float(z), 4),
                    "blueprint": blueprint,
                    "kind": kind,
                    "health": health,
                    "health_max": health_max,
                }
            )
        except (OSError, ValueError):
            continue
    return rows


def read_scalar_state(pid: int, *, module_name: str | None = None,
                      module_address: int | None = None) -> dict[str, Any]:
    base = module_address or (module_base(pid) if module_name is None else module_base(pid, module_name))
    if not base:
        raise RuntimeError("RelicCoH2.exe module base is unavailable")
    with ReadOnlyProcessMemory(pid) as memory:
        world = base + WORLD_STATIC_RVA
        game_state = memory.u32(world + WORLD_GAME_STATE_OFFSET)
        tick = memory.u32(world + WORLD_TICK_OFFSET)
        player = _local_player(memory, base)
        resources: dict[str, float] = {}
        population = None
        population_cap = None
        local_team = None
        if player:
            for name, offset in RESOURCE_OFFSETS.items():
                value = memory.f32(player + offset)
                if math.isfinite(value):
                    resources[name] = round(float(value), 3)
            population = memory.f32(player + POPULATION_OFFSET)
            population_cap = memory.f32(player + POPULATION_CAP_OFFSET)
            map_object = memory.u64(world + WORLD_TEAM_ID_MAP_OFFSET)
            local_team = _lookup_team(memory, map_object, memory.u32(player + TEAM_PLAYER_ID_OFFSET))
        return {
            "game_state": int(game_state),
            "world_ticks": int(tick),
            "resources": resources,
            "population": None if population is None else round(float(population), 3),
            "population_cap": None if population_cap is None else int(round(float(population_cap))),
            "local_team": local_team,
            "winner_team": _winner_team(memory, world),
            "entities": _entities(memory, base),
        }


def _keep_only_own(current: dict[int, dict[str, Any]], own_ids: set[int]) -> None:
    """Reduce a frame to own entities when the probe could not filter it.

    Own units are observable to their owner regardless of fog, so they are the
    one group that can be emitted without a visibility answer.  Emitting the
    unfiltered frame instead would leak every entity the player could not see.
    """
    for entity_id in list(current):
        if entity_id not in own_ids:
            del current[entity_id]


def read_world_stamp(pid: int, *, module_name: str | None = None, module_address: int | None = None) -> tuple[int, int]:
    base = module_address or (module_base(pid) if module_name is None else module_base(pid, module_name))
    if not base:
        raise OSError("world module unavailable")
    with ReadOnlyProcessMemory(pid) as memory:
        tick = memory.u32(base + WORLD_STATIC_RVA + WORLD_TICK_OFFSET)
        state = memory.u32(base + WORLD_STATIC_RVA + WORLD_GAME_STATE_OFFSET)
    return state, tick


class WorldStateReader:
    """Cache only successfully read image addresses for one owned process."""

    def __init__(self, pid: int, module_name: str) -> None:
        self.pid = int(pid)
        self.module_name = module_name
        self.module_address: int | None = None

    def _read(self, reader):
        for attempt in range(3):
            try:
                base = self.module_address or module_base(self.pid, self.module_name)
                if not base:
                    raise OSError("owned game's image module is unavailable")
                value = reader(self.pid, module_address=base)
            except OSError:
                self.module_address = None
                if attempt == 2:
                    raise
                time.sleep(0.05)
            else:
                self.module_address = base
                return value

    def snapshot(self) -> dict[str, Any]:
        return self._read(read_scalar_state)

    def stamp(self) -> tuple[int, int]:
        return self._read(read_world_stamp)


def bind_observer_scalar_state(state: dict[str, Any], auxiliary: dict[str, Any] | None,
                               observer: int) -> dict[str, Any]:
    """Serialize selected-AI scalars or an explicit unusable diagnostic row."""
    row = dict(state)
    row["local_player_scalar_diagnostics"] = {
        "resources": state.get("resources"), "population": state.get("population"),
        "population_cap": state.get("population_cap"), "local_team": state.get("local_team"),
        "selected_player_binding_proved": False,
        "source": "legacy _local_player memory offsets; meaning and owner unverified",
    }
    row.update(resources=None, population=None, population_cap=None,
               resource_player_id=None, resource_binding_available=False)
    if auxiliary is None:
        return row
    validate_ai_resource_binding(auxiliary, observer)
    row.update(resources=dict(auxiliary["resources"]), resource_player_id=observer,
               resource_binding_available=True,
               resource_income_rates=dict(auxiliary["resource_income_rates"]),
               resource_income_units=auxiliary["resource_income_units"],
               resource_income_semantics=auxiliary["resource_income_semantics"],
               resource_game_time=auxiliary["resource_callback_game_time"],
               resource_clock_units=auxiliary["resource_clock_units"],
               resource_source=dict(auxiliary["resource_source"]))
    population = auxiliary.get("resource_population", {})
    if population.get("available") is True:
        row.update(population=population["used"], population_cap=population["cap"])
    return row


class EventStateSampler:
    def __init__(
        self,
        pid: int,
        output_dir: Path,
        *,
        visibility_probe: VisibilityProbe | None = None,
        observer_player_id: int = 1004,
        module_name: str | None = None,
        completion_probe: Callable[[], tuple[int, int]] | None = None,
        scalar_probe: Callable[[], dict[str, Any]] | None = None,
        terminal_observer_probe: Callable[[], SessionObserverEvidence | None] | None = None,
    ) -> None:
        self.pid = int(pid)
        self.module_name = module_name
        self.completion_probe = completion_probe
        self.scalar_probe = scalar_probe
        self.terminal_observer_probe = terminal_observer_probe
        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "events.jsonl"
        self.state_path = self.output_dir / "states.jsonl"
        self._previous: dict[int, dict[str, Any]] = {}
        self._sequence = 0
        self.events_emitted = 0
        self.coordinate_samples = 0
        self.last_game_state = -1
        #: Supplied by the capability SCAR channel.  When absent the snapshot
        #: carries no visibility flag at all, and the trainer withholds every
        #: entity it cannot prove was visible.
        self.visibility_probe = visibility_probe
        self.observer_player_id = int(observer_player_id)
        self.visibility_samples = 0
        self.visibility_failures = 0
        self.visibility_true = 0
        self.visibility_false = 0
        self.visibility_own = 0
        #: Per-player (seen, sampled) visibility census from the last probe.
        self.visibility_census: dict[int, tuple[int, int]] = {}
        self.own_auxiliary: dict[str, Any] = {}
        self.last_completed_state_row: dict[str, Any] | None = None
        #: Quality belongs to this query/frame. Historical failures remain
        #: cumulative diagnostics and never turn a later proved frame invalid.
        self.visibility_usable = False
        self.visibility_query_success = False
        self.visibility_exact_evidence = False
        self.visibility_query_error = "not_sampled"
        self.visibility_ever_failed = False
        self.pending_non_match_boundary: dict[str, Any] | None = None
        self._last_in_match_tick: int | None = None
        self._last_in_match_completed_tick: int | None = None
        self._native_clock_reset_seen = False
        self._in_match_observer_player_id: int | None = None

    @property
    def visibility_evidence(self) -> dict[str, Any]:
        """Machine-checkable evidence that the observation was really filtered."""
        return {
            "schema": "native_exact_fow_frame_quality_v1",
            "enabled": self.visibility_probe is not None,
            "observer_player_id": self.observer_player_id,
            "samples": self.visibility_samples,
            "failures": self.visibility_failures,
            "kept_own": self.visibility_own,
            "kept_visible": self.visibility_true,
            "removed_hidden": self.visibility_false,
            "usable": self.visibility_usable,
            "frame_query_success": self.visibility_query_success,
            "frame_exact_evidence": self.visibility_exact_evidence,
            "frame_query_error": self.visibility_query_error,
            "cumulative_failures": self.visibility_failures,
            "episode_had_visibility_failure": self.visibility_ever_failed,
            "census": {
                str(player): {"seen": seen, "sampled": sampled}
                for player, (seen, sampled) in self.visibility_census.items()
            },
        }

    @staticmethod
    def _append(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _exact_auxiliary_error(auxiliary: Any, observer: int) -> str:
        """Check the exact current callback identities, never position-only FOW."""
        if not isinstance(auxiliary, dict):
            return "missing own/target auxiliary"
        if (auxiliary.get("available") is not True
                or auxiliary.get("observer_player_id") != observer
                or auxiliary.get("entity_visibility_verified") is not True):
            return "missing exact observer visibility evidence"
        visible = auxiliary.get("visible_entity_ids")
        own_squads = auxiliary.get("squads")
        foreign_squads = auxiliary.get("visible_squads")
        if not all(isinstance(value, list) for value in (visible, own_squads, foreign_squads)):
            return "incomplete own/visible identity census"
        def identity(value):
            return type(value) is int and value > 0
        if any(not identity(value) for value in visible) or len(visible) != len(set(visible)):
            return "invalid or duplicated visible entity identities"
        visible_set = set(visible)
        own_ids, member_ids = set(), set()
        for squad in own_squads:
            if not isinstance(squad, dict) or not identity(squad.get("id")) or squad["id"] in own_ids:
                return "invalid or duplicated own squad identity"
            members = squad.get("entity_ids")
            if (not isinstance(members, list) or any(not identity(value) for value in members)
                    or len(members) != len(set(members)) or member_ids.intersection(members)):
                return "invalid own squad membership"
            own_ids.add(squad["id"])
            member_ids.update(members)
        foreign_ids, foreign_members = set(), set()
        for squad in foreign_squads:
            if not isinstance(squad, dict):
                return "invalid visible squad record"
            sid, owner = squad.get("id"), squad.get("owner_id")
            members = squad.get("visible_entity_ids")
            if (not identity(sid) or sid in foreign_ids or sid in own_ids
                    or not identity(owner) or owner == observer or not isinstance(members, list)
                    or not members or any(not identity(value) for value in members)
                    or len(members) != len(set(members)) or not set(members) <= visible_set
                    or foreign_members.intersection(members) or member_ids.intersection(members)):
                return "invalid or hidden visible squad membership"
            foreign_ids.add(sid)
            foreign_members.update(members)
        try:
            validate_ai_resource_binding(auxiliary, observer)
        except (KeyError, TypeError, ValueError) as exc:
            return f"invalid AI resource binding: {exc}"
        return ""

    def _visibility_failure(self, current, own_ids, error: Exception) -> Exception:
        self.visibility_failures += 1
        self.visibility_ever_failed = True
        self.visibility_usable = False
        self.visibility_query_error = f"{type(error).__name__}: {error}"[:1000]
        self.visibility_false += len(current) - len(own_ids)
        self.own_auxiliary = {}
        _keep_only_own(current, own_ids)
        return error

    def _admit_visible(self, current: dict[int, dict[str, Any]]) -> Exception | None:
        """Drop every entity the observed player could not actually obtain.

        A collected snapshot is only valid data when it contains exactly what
        the Soviet AI could perceive.  Own entities are kept unconditionally -
        a player own units are never fog-hidden - and every other entity has to
        be confirmed visible by the engine or it is removed.

        The current snapshot is usable only after this query and exact entity
        census succeed. Failed snapshots retain only own entities and remain
        explicitly unusable; cumulative failures are kept for episode review.
        """
        self.visibility_usable = False
        self.visibility_query_success = False
        self.visibility_exact_evidence = False
        self.visibility_query_error = ""
        self.own_auxiliary = {}
        self.visibility_census = {}
        own_ids = {
            entity_id
            for entity_id, entity in current.items()
            if entity.get("owner_id") == self.observer_player_id
        }
        other_ids = [entity_id for entity_id in current if entity_id not in own_ids]
        self.visibility_own += len(own_ids)
        if self.visibility_probe is None:
            return self._visibility_failure(current, own_ids, ValueError("visibility probe unavailable"))
        if not other_ids:
            # A point-only empty reply cannot prove the own/visible census.
            return self._visibility_failure(current, own_ids, ValueError("no query points for exact visibility census"))
        points = [
            (
                float(current[entity_id].get("x") or 0.0),
                float(current[entity_id].get("y") or 0.0),
                float(current[entity_id].get("z") or 0.0),
            )
            for entity_id in other_ids
        ]
        try:
            result = self.visibility_probe(points)
        except Exception as exc:
            return self._visibility_failure(current, own_ids, exc)
        auxiliary = None
        if isinstance(result, tuple):
            if len(result) != 3:
                return self._visibility_failure(current, own_ids, ValueError("visibility reply lacks exact own/target payload"))
            flags, census = result[:2]
            if len(result) == 3 and isinstance(result[2], dict):
                auxiliary = result[2]
            if census:
                self.visibility_census = census
        else:
            flags = result
        if (not isinstance(flags, (list, tuple)) or len(flags) != len(other_ids)
                or any(type(flag) is not bool for flag in flags)):
            return self._visibility_failure(current, own_ids, ValueError("visibility reply has incorrect flag count/type"))
        self.visibility_query_success = True
        auxiliary_error = self._exact_auxiliary_error(auxiliary, self.observer_player_id)
        if auxiliary_error:
            return self._visibility_failure(current, own_ids, ValueError(auxiliary_error))
        self.own_auxiliary = auxiliary
        self.visibility_exact_evidence = True
        hidden = 0
        exact_visible = set(auxiliary["visible_entity_ids"])
        for entity_id, flag in zip(other_ids, flags):
            flag = flag and entity_id in exact_visible
            if flag:
                # Mark what survived.  Without this the trainer cannot tell an
                # already-filtered frame from an unfiltered one and would have
                # to reject every enemy again to stay safe.
                current[entity_id]["visible"] = True
                self.visibility_true += 1
            else:
                del current[entity_id]
                hidden += 1
        self.visibility_false += hidden
        self.visibility_samples += 1
        self.visibility_usable = True

    def _terminal_observer(self) -> SessionObserverEvidence | None:
        if self.terminal_observer_probe is None:
            return None
        # The native observer writer can briefly leave its file unreadable.
        # Retry only missing/failed reads; a complete result, even for a wrong
        # token, is returned unchanged for the existing boundary guard.
        started = time.monotonic()
        for attempt in range(4):
            if attempt and time.monotonic() - started >= .100:
                break
            try:
                evidence = self.terminal_observer_probe()
            except (OSError, ValueError, RuntimeError, psutil.Error):
                evidence = None
            if evidence is not None:
                return evidence
            if attempt == 3 or time.monotonic() - started + .015 > .100:
                break
            time.sleep(.015)
        return None

    def _discard_terminal_visibility_sample(self, error, before, tick, previous_visibility):
        """Discard only an unacknowledged FOW query crossed by a proved ending.

        No states/events/auxiliary from this incomplete attempt reach training.
        Earlier cumulative visibility failures are never erased by this path.
        """
        if (not isinstance(error, ScarCommandError) or error.command != "GET_VISIBILITY"
                or error.ack.status not in ("timeout", "cancelled")
                or before is None or self.completion_probe is None):
            return None
        try:
            completed_state, completed_tick = self.completion_probe()
        except (OSError, ValueError, RuntimeError, psutil.Error):
            return None
        if completed_state != 1 or completed_tick < tick:
            return None
        after = self._terminal_observer()
        if (after is None or not before.token or after.token != before.token
                or after.sequence <= before.sequence or after.mtime <= before.mtime):
            return None
        winner, source = after.winner(allow_annihilation=False)
        if winner is None:
            return None
        self._append(self.output_dir / "terminal_sampling_diagnostics.jsonl", [{
            "classification": "terminal_visibility_query_interrupted",
            "sample_start_tick": tick, "native_completed_tick": completed_tick,
            "native_completed_game_state": completed_state,
            "command": error.command, "ack": asdict(error.ack),
            "before": asdict(before), "after": asdict(after),
            "winner": winner, "winner_source": source,
            "policy_sample_written": False, "events_written": False,
            "prior_visibility_usable": previous_visibility["visibility_usable"],
            "prior_visibility_failures": previous_visibility["visibility_failures"],
        }])
        for key, value in previous_visibility.items():
            setattr(self, key, value)
        self.own_auxiliary = {}
        self.last_game_state = 1
        return RuntimeObservation(pid=self.pid, process_alive=True, in_match=False,
            world_ticks=completed_tick, event_sequence=self._sequence,
            events_emitted=self.events_emitted, coordinate_samples=self.coordinate_samples,
            events_path=str(self.events_path), state_path=str(self.state_path),
            winner_team=winner, winner_source=source, terminal_reason="natural",
            last_event="match_ended")

    def confirm_non_match_boundary(self, evidence: SessionObserverEvidence | None, *, expected_token: str,
                                   minimum_mtime: float, minimum_sequence: int,
                                   terminal: bool, winner_team: int | None,
                                   roles_proved: bool, expected_observer_role: dict[str, Any] | None) -> dict[str, Any]:
        """Confirm an attempt record using the caller's current episode outcome.

        Neither pending nor confirmed boundaries are policy frames. Invalid
        boundaries stay failures; historical FOW counters are never changed.
        """
        pending = self.pending_non_match_boundary
        if pending is None:
            return {"verified": False, "failure": "no pending non-match sampling boundary"}
        before = pending.get("observer_before") or {}
        failure = ""
        winner = None
        source = ""
        if not terminal or pending["native_game_state"] != 1:
            failure = "boundary is not a native terminal world"
        elif pending["prior_game_state"] != 0 or pending.get("prior_in_match_tick") is None:
            failure = "boundary has no prior in-match sampling evidence"
        elif (self._native_clock_reset_seen
              or pending["native_tick"] < max(pending["prior_in_match_tick"], pending.get("prior_completed_tick") or 0)):
            failure = "native clock reset at non-match boundary"
        elif (pending["observer_player_id"] != self.observer_player_id
              or pending.get("prior_observer_player_id") != self.observer_player_id):
            failure = "sampler observer changed at boundary"
        elif (evidence is None or not expected_token or evidence.token != expected_token
              or before.get("token") != expected_token):
            failure = "non-match boundary lacks current episode token evidence"
        elif (evidence.mtime < minimum_mtime or before.get("mtime", -1) < minimum_mtime
              or evidence.mtime < before.get("mtime", -1)
              or evidence.sequence <= minimum_sequence or evidence.sequence < before.get("sequence", -1)):
            failure = "non-match boundary observer is stale"
        elif (evidence.read_only_observer is not True or evidence.outbound_game_command_attempts
              or evidence.outbound_game_commands_executed):
            failure = "boundary observer is not a command-free observation"
        elif roles_proved is not True:
            failure = "terminal boundary roster roles were not proved"
        else:
            selected = [p for p in evidence.players if p.get("player_id") == self.observer_player_id]
            initial_selected = [p for p in before.get("players", []) if p.get("player_id") == self.observer_player_id]
            identity_fields = ("player_id", "race", "team_zero_based", "human", "ai_is_ai_player", "ai_enabled", "embedded_observer_sanitized")
            valid_role = bool(len(selected) == len(initial_selected) == 1
                and selected[0].get("human") is False and selected[0].get("ai_is_ai_player") is True
                and selected[0].get("ai_enabled") is True and selected[0].get("embedded_observer_sanitized") is False
                and isinstance(expected_observer_role, dict)
                and all(selected[0].get(key) == initial_selected[0].get(key) == expected_observer_role.get(key)
                        for key in identity_fields))
            if not valid_role:
                failure = "observed AI identity changed or is not proved at boundary"
            else:
                winner, source = evidence.winner(allow_annihilation=False)
                teams = {int(p.get("team_zero_based", -100)) + 1 for p in evidence.players
                         if p.get("ai_is_ai_player") is True and p.get("human") is False}
                if (winner not in (1, 2) or winner not in teams or source not in ("scar_ccm_winning_team", "scar_vp_tickers")
                        or winner != winner_team):
                    failure = "boundary lacks matching authoritative natural winner"
        result = {"schema": "native_initial_non_match_boundary_v1", "verified": not bool(failure),
                  "failure": failure, "winner": winner if not failure else None,
                  "winner_source": source if not failure else "", "native_tick": pending["native_tick"],
                  "policy_sample_written": False, "events_written": False,
                  "visibility_failures_preserved": self.visibility_failures}
        self._append(self.output_dir / "terminal_sampling_diagnostics.jsonl", [{
            "classification": "initial_non_match_boundary_confirmed" if not failure else "initial_non_match_boundary_failed",
            "attempt": pending, "observer_after": asdict(evidence) if evidence is not None else None, **result}])
        self.pending_non_match_boundary = None
        return result

    def sample(self) -> RuntimeObservation:
        if self.pending_non_match_boundary is not None:
            raise RuntimeError("unresolved non-match sampling boundary")
        self.own_auxiliary = {}
        self.last_completed_state_row = None
        self.visibility_usable = False
        self.visibility_query_success = False
        self.visibility_exact_evidence = False
        self.visibility_query_error = "not_in_match"
        # Read the episode observer before the potentially expensive snapshot;
        # terminal classification requires a strictly newer after-observation.
        observer_before = self._terminal_observer()
        state = (self.scalar_probe() if self.scalar_probe is not None else
                 read_scalar_state(self.pid) if self.module_name is None else
                 read_scalar_state(self.pid, module_name=self.module_name))
        self._sequence += 1
        tick = int(state["world_ticks"])
        if int(state["game_state"]) != 0:
            # This is a sampling attempt after the policy world ended, not a
            # gameplay frame. Outcome proof belongs to the same-episode caller.
            self.pending_non_match_boundary = {
                "schema": "native_initial_non_match_boundary_attempt_v1",
                "native_game_state": int(state["game_state"]), "native_tick": tick,
                "prior_game_state": self.last_game_state, "prior_in_match_tick": self._last_in_match_tick,
                "prior_completed_tick": self._last_in_match_completed_tick,
                "prior_observer_player_id": self._in_match_observer_player_id,
                "observer_player_id": self.observer_player_id,
                "observer_before": asdict(observer_before) if observer_before is not None else None,
                "visibility_failures_preserved": self.visibility_failures,
                "policy_sample_written": False, "events_written": False,
                "terminal_outcome_verified": False,
            }
            self._append(self.output_dir / "terminal_sampling_diagnostics.jsonl", [{
                "classification": "initial_non_match_sampling_attempt", **self.pending_non_match_boundary}])
            self.last_game_state = int(state["game_state"])
            return RuntimeObservation(pid=self.pid, process_alive=True, in_match=False,
                world_ticks=tick, event_sequence=self._sequence, events_emitted=self.events_emitted,
                coordinate_samples=self.coordinate_samples, events_path=str(self.events_path),
                state_path=str(self.state_path), last_event="non_match_boundary_pending")
        if self._last_in_match_tick is not None and tick < self._last_in_match_tick:
            self._native_clock_reset_seen = True
        self._last_in_match_tick = tick
        if self._in_match_observer_player_id is None:
            self._in_match_observer_player_id = self.observer_player_id
        current = {int(entity["id"]): entity for entity in state["entities"]}
        # Filter first, so events, deltas and the serialised snapshot all
        # describe the same visible world. Missing/failed visibility queries
        # retain only own entities and carry unusable visibility evidence.
        if int(state["game_state"]) == 0:
            previous_visibility = {key: getattr(self, key) for key in (
                "visibility_samples", "visibility_failures", "visibility_true",
                "visibility_false", "visibility_own", "visibility_usable",
                "visibility_query_success", "visibility_exact_evidence",
                "visibility_query_error", "visibility_ever_failed")}
            error = self._admit_visible(current)
            if error is not None:
                terminal = self._discard_terminal_visibility_sample(
                    error, observer_before, tick, previous_visibility)
                if terminal is not None:
                    return terminal
        else:
            # Terminal/frontend worlds no longer run SCAR rules. Preserve
            # only definitely observable own entities and never wait for FOW.
            _keep_only_own(current, {identity for identity, entity in current.items()
                                     if entity.get("owner_id") == self.observer_player_id})
        events: list[dict[str, Any]] = []
        for entity_id, entity in current.items():
            previous = self._previous.get(entity_id)
            if previous is None:
                events.append({"seq": self._sequence, "tick": tick, "type": "spawn", **entity})
            elif any(entity[key] != previous[key] for key in ("x", "y", "z", "owner_id")):
                events.append(
                    {
                        "seq": self._sequence,
                        "tick": tick,
                        "type": "state_change",
                        "id": entity_id,
                        "from": previous,
                        "to": entity,
                    }
                )
        for entity_id, entity in self._previous.items():
            if entity_id not in current:
                events.append({"seq": self._sequence, "tick": tick, "type": "despawn", **entity})
        # The row carries the filtered entity list, never the raw one, plus the
        # evidence needed to prove the filtering happened.
        state_row = bind_observer_scalar_state(
            {key: value for key, value in state.items() if key != "entities"},
            self.own_auxiliary if self.visibility_usable else None, self.observer_player_id)
        state_row["seq"] = self._sequence
        state_row["entities"] = list(current.values())
        state_row["visibility"] = self.visibility_evidence
        if self.own_auxiliary:
            state_row["own_auxiliary"] = self.own_auxiliary
        # The original tick precedes the asynchronous visibility callback.
        # Record its completion boundary when available; older data continues
        # to use the next-snapshot fallback in the training reader.
        if self.completion_probe is not None:
            try:
                completed_state, completed = self.completion_probe()
                if completed_state == 0 and completed >= tick:
                    state_row["sample_completed_world_ticks"] = completed
            except (OSError, ValueError, psutil.Error):
                pass
        self._append(self.events_path, events)
        self._append(self.state_path, [state_row])
        # Expose exactly the persisted, filtered frame to online reward scoring.
        # Terminal/discarded/incomplete frames must never reuse a previous row.
        if ("sample_completed_world_ticks" in state_row and int(state_row["game_state"]) == 0
                and state_row["visibility"]["usable"] is True):
            self.last_completed_state_row = state_row
            if (self._last_in_match_completed_tick is not None
                    and state_row["sample_completed_world_ticks"] < self._last_in_match_completed_tick):
                self._native_clock_reset_seen = True
            self._last_in_match_completed_tick = state_row["sample_completed_world_ticks"]
        self.events_emitted += len(events)
        self.coordinate_samples += len(current)
        self._previous = current
        game_state = int(state["game_state"])
        self.last_game_state = game_state
        # Some retail scenarios keep WORLD_TICK_OFFSET at zero even after the
        # local player, population and owned entities are live.  Treat that
        # independently observed world population as stronger evidence than
        # the build-specific tick field instead of blocking the SCAR phase.
        owned_entities_live = any(entity.get("owner_id") is not None for entity in current.values())
        world_ready = bool(
            game_state == 0
            and (
                tick > 0
                or (
                    state.get("local_team") is not None
                    and state.get("population_cap") is not None
                    and owned_entities_live
                )
            )
        )
        return RuntimeObservation(
            pid=self.pid,
            process_alive=True,
            in_match=world_ready,
            world_ticks=tick,
            population_cap=state_row["population_cap"],
            resources={
                **(state_row["resources"] or {}),
                "population": state_row["population"],
                "local_team": state["local_team"],
            },
            entities=list(current.values())[:256],
            event_sequence=self._sequence,
            events_emitted=self.events_emitted,
            coordinate_samples=self.coordinate_samples,
            events_path=str(self.events_path),
            state_path=str(self.state_path),
            winner_team=state["winner_team"] if state["winner_team"] not in (-1, None) else None,
            winner_source=(
                "memory_team_flags" if state["winner_team"] not in (-1, None) else ""
            ),
            terminal_reason="natural" if game_state == 1 else "",
            last_event="match_ended" if game_state == 1 else "state_sample",
        )
