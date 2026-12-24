"""Runtime integrity guard for the game's native Steam authorization path.

This module does not decide licence entitlement.  SteamAPI inside the original
game process remains the only authority for that.  The guard proves that the
training process is the pinned local executable, loads the pinned sibling
``steam_api64.dll``, and still has a running Steam client.  It fails closed when
those invariants drift.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import psutil


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(path: str | Path) -> str:
    return str(Path(path).resolve()).casefold()


@dataclass(frozen=True)
class NativeAuthorizationPolicy:
    schema: str
    game_executable: str
    game_sha256: str
    steam_api: str
    steam_api_sha256: str
    require_steam_client: bool = True
    require_loaded_steam_api: bool = True

    @classmethod
    def pin(cls, executable: Path) -> "NativeAuthorizationPolicy":
        executable = executable.resolve()
        steam_api = executable.with_name("steam_api64.dll")
        if not executable.is_file():
            raise FileNotFoundError(executable)
        if not steam_api.is_file():
            raise FileNotFoundError(steam_api)
        return cls(
            schema="promoter-native-authorization-v1",
            game_executable=str(executable),
            game_sha256=sha256_file(executable),
            steam_api=str(steam_api),
            steam_api_sha256=sha256_file(steam_api),
        )

    @classmethod
    def load(cls, path: Path) -> "NativeAuthorizationPolicy":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@dataclass
class AuthorizationStatus:
    pid: int
    checked_at: float = field(default_factory=time.time)
    native_path_intact: bool = False
    entitlement_authority: str = "SteamAPI inside the original game process"
    process_executable: str = ""
    steam_client_running: bool = False
    steam_api_loaded: bool = False
    game_hash_matches: bool = False
    steam_api_hash_matches: bool = False
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _process_names(processes: Iterable) -> set[str]:
    names: set[str] = set()
    for process in processes:
        try:
            info = getattr(process, "info", {}) or {}
            name = info.get("name") if isinstance(info, dict) else None
            name = name or process.name()
            names.add(str(name).casefold())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return names


def inspect_native_authorization(
    pid: int,
    policy: NativeAuthorizationPolicy,
    *,
    process_factory: Callable[[int], object] = psutil.Process,
    process_iter: Callable[..., Iterable] = psutil.process_iter,
    hash_file: Callable[[Path], str] = sha256_file,
) -> AuthorizationStatus:
    status = AuthorizationStatus(pid=int(pid))
    try:
        process = process_factory(int(pid))
        status.process_executable = str(process.exe())
    except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
        status.failures.append(f"game process unavailable: {exc}")
        return status

    expected_exe = Path(policy.game_executable)
    expected_steam_api = Path(policy.steam_api)
    if _canonical(status.process_executable) != _canonical(expected_exe):
        status.failures.append("process executable path differs from pinned legitimate install")

    try:
        status.game_hash_matches = hash_file(expected_exe).casefold() == policy.game_sha256.casefold()
    except OSError as exc:
        status.failures.append(f"cannot hash game executable: {exc}")
    if not status.game_hash_matches:
        status.failures.append("game executable hash differs from pinned local copy")

    try:
        status.steam_api_hash_matches = hash_file(expected_steam_api).casefold() == policy.steam_api_sha256.casefold()
    except OSError as exc:
        status.failures.append(f"cannot hash steam_api64.dll: {exc}")
    if not status.steam_api_hash_matches:
        status.failures.append("steam_api64.dll hash differs from pinned local copy")

    try:
        status.steam_client_running = "steam.exe" in _process_names(process_iter(["name"]))
    except (psutil.Error, OSError) as exc:
        status.failures.append(f"cannot enumerate Steam client: {exc}")
    if policy.require_steam_client and not status.steam_client_running:
        status.failures.append("Steam client is not running")

    try:
        mappings = process.memory_maps(grouped=False)
        loaded = {_canonical(mapping.path) for mapping in mappings if getattr(mapping, "path", "")}
        status.steam_api_loaded = _canonical(expected_steam_api) in loaded
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError) as exc:
        status.failures.append(f"cannot inspect loaded modules: {exc}")
    if policy.require_loaded_steam_api and not status.steam_api_loaded:
        status.failures.append("pinned steam_api64.dll is not loaded in the game process")

    status.native_path_intact = not status.failures
    return status


def watch_native_authorization(
    pid: int,
    policy: NativeAuthorizationPolicy,
    *,
    interval: float = 5.0,
    on_status: Callable[[AuthorizationStatus], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> AuthorizationStatus:
    """Poll until the native path fails or the caller requests a stop."""
    while True:
        status = inspect_native_authorization(pid, policy)
        if on_status:
            on_status(status)
        if not status.native_path_intact or (stop_check and stop_check()):
            return status
        time.sleep(max(0.2, float(interval)))
