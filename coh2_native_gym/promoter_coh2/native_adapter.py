"""Pinned adapter for Steam-registered COH2 sessions hidden in the background."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import psutil

from .authorization import NativeAuthorizationPolicy, inspect_native_authorization, sha256_file
from .event_sampler import EventStateSampler
from .external_process import external_environment, system_dll_search
from .lobby import TrainingRequest
from .loading_gate import hide_process_windows, post_space_to_process, mission_started
from .isolated_desktop import IsolatedDesktop, create_isolated_desktop
from .native_process import (
    AdoptedProcess,
    inject_dll,
    launch_suspended,
    oldest_thread_id,
    resume_owned_process,

    suspended_primary_thread_id,
    terminate_owned_process,
)
from .runtime_contract import (
    AuthorizationEvidence,
    BootstrapEvidence,
    OwnedRuntimeSession,
    RuntimeObservation,
    RuntimePoll,
    ShutdownEvidence,
)
from .session_observer import (
    SessionObserverEvidence,
    observer_status_path,
    read_observer_status,
    render_session_config_lua,
)
from .scar_channel import CapabilityScarChannel
from .session_backend import request_scripted_session, send_bridge_command

#: Player whose fog of war defines what the imitation model is allowed to see.
#: 1004 is the Soviet Standard AI in the spectator topology; 1001 is the German
#: one.  Override with PROMOTER_FOW_OBSERVER_PLAYER_ID when the observed side
#: changes.
_FOW_OBSERVER_SETTING = os.environ.get("PROMOTER_FOW_OBSERVER_PLAYER_ID", "1004").strip()
_FOW_OBSERVER_FACTION = os.environ.get("PROMOTER_FOW_OBSERVER_FACTION", "").strip().lower()


def _resolve_fow_observer(evidence: Any, fallback: int, faction: str = "") -> int:
    """Pick the player whose fog of war defines the observation.

    The setting may be an explicit player id or the word "auto".  "auto"
    selects the human *combat* player - the person actually playing - which is
    the only correct choice for a manually played episode: the episode exists to
    capture that person's perspective and commands, and their fog differs from
    every AI's.  With no such player the configured fallback is used unchanged.
    """
    faction = str(faction or _FOW_OBSERVER_FACTION).lower()
    if faction:
        if faction not in ("german", "soviet"):
            raise ValueError("unsupported AI observation faction: " + faction)
        players = (evidence.get("players", ()) if isinstance(evidence, dict)
                   else getattr(evidence, "players", ())) if evidence is not None else ()
        matches = [p for p in players or () if p.get("race") == faction
                   and p.get("human") is False and p.get("ai_is_ai_player") is True
                   and p.get("ai_enabled") is True and p.get("embedded_observer_sanitized") is False
                   and type(p.get("player_id")) is int and 1000 < p["player_id"] < 65536]
        if len(matches) != 1:
            raise ValueError("actual roster must prove exactly one nonhuman AI for faction " + faction)
        return matches[0]["player_id"]
    if _FOW_OBSERVER_SETTING.lower() != "auto" or evidence is None:
        return fallback
    for player in getattr(evidence, "players", ()) or ():
        if not player.get("human"):
            continue
        if int(player.get("entity_count") or 0) <= 0 and int(player.get("squad_count") or 0) <= 0:
            continue
        return int(player.get("player_id") or fallback)
    return fallback


def _configured_fow_observer(fallback: int = 1004) -> int:
    """Explicit player id, or the fallback when the setting is "auto"."""
    try:
        return int(_FOW_OBSERVER_SETTING)
    except ValueError:
        return fallback

#: The visibility probe is opt-in: it only works once a bridge carrying the
#: GET_VISIBILITY command is deployed inside the game.  Left off, snapshots
#: simply carry no visibility flag and the trainer withholds everything it
#: cannot prove was visible - which is the safe direction to fail.
FOW_PROBE_ENABLED = os.environ.get("PROMOTER_FOW_PROBE", "0") not in ("", "0", "false", "False")


_ARCHIVE_ENTRY_OFFSET = 932_851_803
_ARCHIVE_ENTRY_LENGTH = 355
_ORIGINAL_ENTRY_SHA256 = "e7485051c894b6f568b0c0e91a03367c44af85ea050aad8403f469e8fb6ed879"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_range(path: Path, offset: int, length: int) -> bytes:
    with path.open("rb") as stream:
        stream.seek(int(offset))
        data = stream.read(int(length))
    if len(data) != int(length):
        raise RuntimeError(f"archive bootstrap range is truncated: {len(data)}/{length}")
    return data


def _steam_running() -> bool:
    for process in psutil.process_iter(["name"]):
        try:
            if (process.info.get("name") or "").casefold() == "steam.exe":
                return True
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return False


def _steam_gameprocess_log_path() -> Path | None:
    """Locate Steam's per-client game-process log without assuming an install drive."""

    for process in psutil.process_iter(["name", "exe"]):
        try:
            if (process.info.get("name") or "").casefold() != "steam.exe":
                continue
            executable = process.info.get("exe")
            if not executable:
                continue
            candidate = Path(executable).resolve().parent / "logs" / "gameprocess_log.txt"
            if candidate.is_file():
                return candidate
        except (OSError, psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return None


def _steam_executable_path() -> Path | None:
    for process in psutil.process_iter(["name", "exe"]):
        try:
            if (process.info.get("name") or "").casefold() != "steam.exe":
                continue
            executable = process.info.get("exe")
            if executable:
                return Path(executable).resolve()
        except (OSError, psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return None


def _vdf_object_body(text: str, key: str) -> str | None:
    match = re.search(rf'"{re.escape(key)}"\s*\{{', text)
    if match is None:
        return None
    opening = text.find("{", match.start())
    depth = 0
    quoted = False
    escaped = False
    for index in range(opening, len(text)):
        character = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
            continue
        if character == '"':
            quoted = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1 : index]
    return None


def _steam_saved_launch_options(app_id: int) -> str | None:
    steam = _steam_executable_path()
    if steam is None:
        return None
    root = steam.parent
    try:
        login_users = (root / "config" / "loginusers.vdf").read_text(
            encoding="utf-8-sig"
        )
    except OSError:
        return None
    active_steam_id: str | None = None
    for match in re.finditer(r'"(\d{17})"\s*\{', login_users):
        body = _vdf_object_body(login_users[match.start() :], match.group(1))
        if body is not None and re.search(r'"AutoLogin"\s*"1"', body):
            active_steam_id = match.group(1)
            break
    if active_steam_id is None:
        return None
    account_id = int(active_steam_id) - 76_561_197_960_265_728
    if account_id <= 0:
        return None
    try:
        local_config = (
            root / "userdata" / str(account_id) / "config" / "localconfig.vdf"
        ).read_text(encoding="utf-8-sig")
    except OSError:
        return None
    app_body = _vdf_object_body(local_config, str(int(app_id)))
    if app_body is None:
        return None
    match = re.search(r'"LaunchOptions"\s*"([^"]*)"', app_body)
    return match.group(1) if match is not None else ""


def _request_steam_app_launch(app_id: int) -> None:
    """Launch by AppID only, so Steam never asks to approve custom URI args."""

    if not hasattr(os, "startfile"):
        raise OSError("Steam protocol launch is unavailable")
    os.startfile(f"steam://rungameid/{int(app_id)}")  # type: ignore[attr-defined]


@dataclass(frozen=True)
class NativeAdapterConfiguration:
    policy_path: Path
    hook_dll: Path
    arguments: tuple[str, ...] = ("-dev", "-window", "-nomovies")
    authorization_timeout: float = 60.0
    bootstrap_timeout: float = 45.0
    archive_ready_timeout: float = 45.0
    expected_hook_sha256: str = "9fcbb30446ecb0275309798a3aa6be40d90e9e092a9e31a7c3835f88a215616f"
    # M0 (CAPABILITY_TRAVERSAL_ASSURANCE_PLAN.md section 10): pipe prefix,
    # bootstrap marker and loose-script name are pinned configuration, so a
    # capability walk can never alias the default/parallel namespace.
    control_pipe_prefix: str = "COH2AILAB_CTL_"
    bootstrap_marker_name: str = "promoter_session_bootstrap.log"
    # The native bridge reads this fixed file through Win32 and submits its
    # contents to the already-created front-end Lua state.  It is never mounted
    # as a module and never overwrites retail DATA.
    session_script_name: str = "performance_test.lua"
    session_store_name: str = "PromoterSession"
    observer_ready_timeout: float = 60.0
    capability_session_observer: bool = False
    session_scar_path: Path | None = None
    expected_session_scar_sha256: str = ""
    session_scar_name: str = "promoter_capability_command_bridge.scar"
    steam_app_id: int = 231430
    launch_via_steam: bool = False
    visibility_probe_enabled: bool | None = None
    visibility_observer_player_id: int | None = None
    visibility_observer_faction: str = ""
    steam_launch_timeout: float = 60.0
    steam_launch_retry_interval: float = 10.0
    steam_launch_max_requests: int = 3
    steam_late_cleanup_timeout: float = 15.0
    replay_root: Path | None = None
    replay_export_root: Path | None = None
    hide_game_window: bool = True
    isolate_game_desktop: bool = False
    #: When non-zero, attach to this already-running COH2 process instead of
    #: launching one.  The human may have started the game themselves, and the
    #: pinned executable plus creation time are still verified before anything

    # Historical field name retained for compatibility. Validate the arguments
    # of the pinned direct launch, which no longer uses Steam's saved options.
    required_steam_launch_options: tuple[str, ...] = ("-dev", "-window", "-nomovies")
    # Front-end/bootstrap time scale only. Keep loading at real time; after the
    # in-match observer is ready bootstrap() must switch the native hook to the
    # WebUI request.runtime.speed value. The old code incorrectly reused this
    # 1.0 default in-match, silently cancelling every WebUI acceleration request.
    bridge_time_scale: float = 1.0
    # Requires the separately reviewed loop bridge and its unload acknowledgement.
    session_loop: bool = False
    restart_timeout: float = 75.0
    user_data_root: Path | None = None
    game_module_name: str | None = None


@dataclass
class _NativeSessionState:
    process: subprocess.Popen | AdoptedProcess | None
    executable: Path
    create_time: float
    primary_thread_id: int
    token: str
    job_dir: Path
    launched_at: float = field(default_factory=time.time)
    steam_gameprocess_log: Path | None = None
    steam_gameprocess_log_offset: int = 0
    bridge_log_path: Path | None = None
    bridge_log_offset: int = 0
    window_hider_stop: threading.Event | None = None
    window_hider_thread: threading.Thread | None = None
    desktop_lease: IsolatedDesktop | None = None
    authorization_confirmed: bool = False
    script_destination: Path | None = None
    script_existed: bool = False
    script_backup: bytes = b""
    deployed_hash: str = ""
    scar_destination: Path | None = None
    scar_existed: bool = False
    scar_backup: bytes = b""
    scar_deployed_hash: str = ""
    session_config_destination: Path | None = None
    session_config_existed: bool = False
    session_config_backup: bytes = b""
    session_config_deployed_hash: str = ""
    samplers: dict[int, EventStateSampler] = field(default_factory=dict)
    observer_initial: dict[int, SessionObserverEvidence] = field(default_factory=dict)
    saw_in_match: set[int] = field(default_factory=set)
    active_episode: int = 0
    episode_started_at: float = 0.0
    frontend_ready: bool = True
    status_console: subprocess.Popen | None = None


class PinnedNativeRuntimeAdapter:
    """Launch through Steam and manage only the exact adopted COH2 process."""

    name = "pinned-native-steam-guard"
    # The current bridge captures graphics/time/SCAR telemetry only. Keep the
    # 100-match collector fail-closed until the native AI command dispatcher
    # hook and its no-loss self-test are implemented.
    native_ai_command_capture_available = False
    # Hidden live probes r22-r24 proved the custom-lobby path on 2v2, 3v3 and
    # 4v4 maps: one continuously neutralised human observer row plus exactly
    # two true Standard-AI combat players. Formal collection remains separately
    # blocked by native_ai_command_capture_available until command capture is
    # implemented and loss-tested.
    custom_lobby_observer_available = True

    def __init__(self, configuration: NativeAdapterConfiguration) -> None:
        self.configuration = configuration
        self._lock = threading.RLock()
        self._sessions: dict[int, _NativeSessionState] = {}
        self._availability_checked_at = 0.0
        self._availability_cache: list[str] = []

    def _visibility_settings(self, evidence: Any) -> tuple[bool, int]:
        enabled = self.configuration.visibility_probe_enabled
        observer = self.configuration.visibility_observer_player_id
        faction = self.configuration.visibility_observer_faction or _FOW_OBSERVER_FACTION
        resolved = (_resolve_fow_observer(evidence, _configured_fow_observer(), faction) if faction
                    else _resolve_fow_observer(evidence, _configured_fow_observer()) if observer is None else observer)
        return (
            FOW_PROBE_ENABLED if enabled is None else enabled,
            resolved,
        )

    @property
    def available(self) -> bool:
        return not self.availability_errors()

    def availability_errors(self, *, force: bool = False) -> list[str]:
        with self._lock:
            if not force and time.monotonic() - self._availability_checked_at < 10.0:
                return list(self._availability_cache)
        errors: list[str] = []
        if os.name != "nt":
            errors.append("native adapter requires Windows")
        if not self.configuration.policy_path.resolve().is_file():
            errors.append(f"authorization policy missing: {self.configuration.policy_path}")
            with self._lock:
                self._availability_cache = list(errors)
                self._availability_checked_at = time.monotonic()
            return errors
        if not self.configuration.hook_dll.resolve().is_file():
            errors.append(f"native bridge missing: {self.configuration.hook_dll}")
        else:
            hook_hash = sha256_file(self.configuration.hook_dll.resolve())
            if hook_hash.casefold() != self.configuration.expected_hook_sha256.casefold():
                errors.append("native bridge hash differs from the reviewed local build")
        session_scar_path = self.configuration.session_scar_path
        if session_scar_path is not None:
            if not session_scar_path.resolve().is_file():
                errors.append(f"session SCAR bridge missing: {session_scar_path}")
            elif not self.configuration.expected_session_scar_sha256:
                errors.append("session SCAR bridge hash is not pinned")
            elif (
                sha256_file(session_scar_path.resolve()).casefold()
                != self.configuration.expected_session_scar_sha256.casefold()
            ):
                errors.append("session SCAR bridge hash differs from the reviewed source")
        if self.configuration.capability_session_observer and session_scar_path is None:
            errors.append("capability session observer requires a pinned session SCAR bridge")
        try:
            policy = NativeAuthorizationPolicy.load(self.configuration.policy_path.resolve())
            executable = Path(policy.game_executable)
            steam_api = Path(policy.steam_api)
            if not executable.is_file() or sha256_file(executable).casefold() != policy.game_sha256.casefold():
                errors.append("pinned game executable is missing or changed")
            if not steam_api.is_file() or sha256_file(steam_api).casefold() != policy.steam_api_sha256.casefold():
                errors.append("pinned steam_api64.dll is missing or changed")
            archive = executable.parent / "CoH2" / "Archives" / "Data.sga"
            if not archive.is_file():
                errors.append(f"session bootstrap archive is missing: {archive}")
            elif _digest(
                _read_range(archive, _ARCHIVE_ENTRY_OFFSET, _ARCHIVE_ENTRY_LENGTH)
            ) != _ORIGINAL_ENTRY_SHA256:
                errors.append("session bootstrap archive range is not the reviewed original entry")
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            errors.append(f"cannot validate native adapter: {exc}")
        if not _steam_running():
            errors.append("Steam client is not running")
        errors.extend(self._background_argument_errors())
        with self._lock:
            self._availability_cache = list(errors)
            self._availability_checked_at = time.monotonic()
        return errors

    def render_session_script(self, request: TrainingRequest, observer_token: str) -> str:
        from .lobby import render_session_lua

        if (
            self.configuration.capability_session_observer
            and self.configuration.session_scar_path is not None
            and not request.is_spectator
        ):
            # The capability bridge waits for marker-file evidence while it
            # transitions from the front-end Lua state to the in-match SCAR
            # owner.  The plain renderer only prints to the game console, so
            # using it here makes a successful Game_StartSkirmish look like a
            # timeout and the controller kills the game during loading.
            from .capability_session import render_capability_session_lua

            return render_capability_session_lua(
                request,
                scar_bridge_path=self.configuration.session_scar_path,
            )
        return render_session_lua(request)

    def _background_argument_errors(self) -> list[str]:
        tokens = {token.casefold() for token in self._background_arguments()}
        missing = [flag for flag in self.configuration.required_steam_launch_options
                   if flag.casefold() not in tokens]
        return ["Pinned game launch is missing required background flags: " + ", ".join(missing)] if missing else []

    def _background_arguments(self) -> tuple[str, ...]:
        arguments: list[str] = []
        discard_mod_value = False
        for value in self.configuration.arguments:
            folded_value = value.casefold()
            if discard_mod_value:
                discard_mod_value = False
                continue
            if folded_value == "-mod":
                discard_mod_value = True
                continue
            if folded_value in {"-fullscreen", "-fullwindow"}:
                continue
            arguments.append(value)
        folded = {value.casefold() for value in arguments}
        if "-window" not in folded and "-windowed" not in folded:
            arguments.append("-window")
        if "-nomovies" not in folded:
            arguments.append("-nomovies")
        return tuple(arguments)

    @staticmethod
    def _fresh_steam_registration(
        log_path: Path,
        offset: int,
        pid: int,
        app_id: int,
    ) -> bool:
        try:
            with log_path.open("rb") as stream:
                stream.seek(max(0, int(offset)))
                fresh = stream.read().decode("utf-8", errors="replace")
        except OSError:
            return False
        return f"AppID {int(app_id)} adding PID {int(pid)} " in fresh

    def _launch_registered_steam_process(
        self,
        executable: Path,
        steam_log: Path,
        steam_log_offset: int,
        desktop_name: str | None = None,
    ) -> AdoptedProcess:
        """Create the pinned project copy without asking Steam to choose an install.

        ``steam://rungameid`` always resolves App 231430 through Steam's library
        manifest, which may point at an unrelated D-drive installation.  A
        suspended direct launch keeps the executable identity on the reviewed
        E-drive path.  ``SteamAppId``/``SteamGameId`` still leave entitlement
        and PID registration to the running Steam client and SteamAPI.
        """

        if os.name != "nt":
            raise OSError("pinned game launch is Windows-only")
        if _steam_executable_path() is None:
            raise RuntimeError("Steam executable could not be resolved from the running client")
        existing_pids: set[int] = set()
        for process in psutil.process_iter(["pid", "name"]):
            try:
                if (process.info.get("name") or "").casefold() == "reliccoh2.exe":
                    existing_pids.add(int(process.info["pid"]))
            except (OSError, psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        if existing_pids:
            raise RuntimeError("a pre-existing RelicCoH2.exe blocks Steam PID ownership")
        if self.configuration.launch_via_steam:
            if desktop_name is not None:
                raise RuntimeError("Steam-created game cannot prove isolated desktop ownership")
            return self._launch_steam_created_process(executable, steam_log, steam_log_offset)
        launch_kwargs: dict[str, Any] = {
            "environment": {
                "SteamAppId": str(int(self.configuration.steam_app_id)),
                "SteamGameId": str(int(self.configuration.steam_app_id)),
            }
        }
        if desktop_name is not None:
            launch_kwargs["desktop_name"] = desktop_name
        launched = launch_suspended(
            executable,
            self._background_arguments(),
            **launch_kwargs,
        )
        try:
            candidate = psutil.Process(int(launched.pid))
            candidate_create_time = float(candidate.create_time())
            process_executable = Path(candidate.exe()).resolve()
            if str(process_executable).casefold() != str(executable.resolve()).casefold():
                raise RuntimeError(
                    f"direct launch path drifted from pinned executable: {process_executable}"
                )
            return AdoptedProcess(candidate.pid, candidate_create_time)
        except Exception:
            try:
                launched.kill()
                launched.wait(timeout=10.0)
            except Exception:
                pass
            raise

    def _launch_steam_created_process(self, executable: Path, steam_log: Path, offset: int) -> AdoptedProcess:
        """Adopt only our fresh Steam-created process resolving to the pinned file.

        Some Steam client sessions initialize HTML Surface only when Steam
        creates the process. A Steam library junction is accepted only after
        Path.resolve proves it is the same reviewed E-drive executable.
        """
        steam = _steam_executable_path()
        if steam is None:
            raise RuntimeError("Steam client is unavailable")
        steam_pids = {p.info["pid"] for p in psutil.process_iter(["pid", "name", "exe"])
                      if (p.info.get("name") or "").casefold() == "steam.exe"
                      and p.info.get("exe") and Path(p.info["exe"]).resolve() == steam.resolve()}
        started = time.time()
        env = external_environment(dict(os.environ))
        env.pop("SteamAppId", None)
        env.pop("SteamGameId", None)
        with system_dll_search():
            launcher = subprocess.Popen(
                [str(steam), "-applaunch", str(self.configuration.steam_app_id), *self._background_arguments()],
                cwd=str(steam.parent), env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + self.configuration.steam_launch_timeout
        while time.monotonic() < deadline:
            launcher.poll()
            for candidate in psutil.process_iter(["pid", "name", "exe", "create_time", "ppid"]):
                info = candidate.info
                if (info.get("name") or "").casefold() != "reliccoh2.exe":
                    continue
                if not info.get("create_time") or info["create_time"] < started - 0.5:
                    continue
                if info.get("ppid") not in steam_pids or not info.get("exe"):
                    continue
                if Path(info["exe"]).resolve() != executable.resolve():
                    raise RuntimeError("Steam launched a different game installation; refusing adoption")
                if not self._fresh_steam_registration(steam_log, offset, candidate.pid, self.configuration.steam_app_id):
                    continue
                try:
                    # Steam has already started the loader. Suspending it can
                    # freeze a thread while it owns the loader lock, preventing
                    # the bridge's LoadLibrary thread from ever running.
                    if abs(candidate.create_time() - info["create_time"]) > 0.01:
                        raise RuntimeError("Steam PID identity changed before adoption")
                    return AdoptedProcess(candidate.pid, info["create_time"])
                except psutil.NoSuchProcess:
                    continue
            time.sleep(0.01)
        raise TimeoutError("Steam did not create a fresh registered process at the pinned game path")

    def _cleanup_late_steam_launches(
        self,
        executable: Path,
        steam_log: Path,
        steam_log_offset: int,
        existing_pids: set[int],
    ) -> tuple[int, ...]:
        """Reap only freshly registered project PIDs arriving after timeout."""

        timeout = max(0.0, float(self.configuration.steam_late_cleanup_timeout))
        if timeout == 0.0:
            return ()
        deadline = time.monotonic() + timeout
        terminated: list[int] = []
        inspected: set[tuple[int, float]] = set()
        while time.monotonic() < deadline:
            for process in psutil.process_iter(["pid", "name", "exe", "create_time"]):
                try:
                    pid = int(process.info["pid"])
                    if pid in existing_pids or pid in terminated:
                        continue
                    if (process.info.get("name") or "").casefold() != "reliccoh2.exe":
                        continue
                    process_executable = process.info.get("exe") or process.exe()
                    if (
                        str(Path(process_executable).resolve()).casefold()
                        != str(executable.resolve()).casefold()
                    ):
                        continue
                    create_time = float(
                        process.info.get("create_time") or process.create_time()
                    )
                    identity = (pid, create_time)
                    if identity in inspected and not self._fresh_steam_registration(
                        steam_log,
                        steam_log_offset,
                        pid,
                        self.configuration.steam_app_id,
                    ):
                        continue
                    inspected.add(identity)
                    hide_process_windows(pid)
                    if not self._fresh_steam_registration(
                        steam_log,
                        steam_log_offset,
                        pid,
                        self.configuration.steam_app_id,
                    ):
                        continue
                    terminate_owned_process(
                        pid,
                        expected_executable=executable,
                        expected_create_time=create_time,
                    )
                    terminated.append(pid)
                except (OSError, psutil.AccessDenied, psutil.NoSuchProcess):
                    continue
            time.sleep(0.05)
        return tuple(terminated)

    @staticmethod
    def _hide_owned_windows_loop(
        pid: int,
        create_time: float,
        stop_event: threading.Event,
    ) -> None:
        while not stop_event.is_set():
            try:
                process = psutil.Process(int(pid))
                if abs(float(process.create_time()) - float(create_time)) > 0.01:
                    return
                hide_process_windows(pid)
            except (OSError, psutil.Error):
                return
            stop_event.wait(0.05)

    def launch(self, request: TrainingRequest, job_dir: Path) -> OwnedRuntimeSession:
        # Hiding a presenting game window on the user's desktop can leave COH2
        # owning mouse focus with no visible window to release it.  Fail before
        # creating a native process until this mode has desktop isolation.
        if (self.configuration.hide_game_window
                and not self.configuration.isolate_game_desktop
                and not request.runtime.suppress_present):
            raise RuntimeError(
                "hidden COH2 rendering on the interactive desktop is disabled "
                "after a mouse-capture incident; use an isolated desktop"
            )
        if self.configuration.isolate_game_desktop and self.configuration.hide_game_window:
            raise RuntimeError("isolated desktop must not use the default-desktop window hider")
        if self.configuration.isolate_game_desktop and self.configuration.launch_via_steam:
            raise RuntimeError("Steam-created game cannot prove isolated desktop ownership")
        errors = self.availability_errors(force=True)
        if errors:
            raise RuntimeError("; ".join(errors))
        policy = NativeAuthorizationPolicy.load(self.configuration.policy_path.resolve())
        executable = Path(policy.game_executable).resolve()
        process: AdoptedProcess | None = None
        status_console: subprocess.Popen | None = None
        window_hider_stop: threading.Event | None = None
        window_hider_thread: threading.Thread | None = None
        token = uuid.uuid4().hex
        state = _NativeSessionState(
            process=None,
            executable=executable,
            create_time=0.0,
            primary_thread_id=0,
            token=token,
            job_dir=job_dir.resolve(),
        )
        try:
            native_logs = (job_dir / "native_logs").resolve()
            native_logs.mkdir(parents=True, exist_ok=True)
            # The native bridge reads this isolated session file directly;
            # no duplicate retail module or VFS overlay is loaded.
            self._deploy_script(state, job_dir / "promoter_session.lua")
            steam_gameprocess_log = _steam_gameprocess_log_path()
            if steam_gameprocess_log is None:
                raise RuntimeError("Steam gameprocess_log.txt is unavailable")
            try:
                steam_gameprocess_log_offset = steam_gameprocess_log.stat().st_size
            except OSError:
                steam_gameprocess_log_offset = 0
            if self.configuration.isolate_game_desktop:
                state.desktop_lease = create_isolated_desktop()
            process = self._launch_registered_steam_process(
                executable,
                steam_gameprocess_log,
                steam_gameprocess_log_offset,
                desktop_name=(state.desktop_lease.startup_name
                              if state.desktop_lease is not None else None),
            )
            create_time = float(process.create_time)
            if self.configuration.hide_game_window:
                window_hider_stop = threading.Event()
                window_hider_thread = threading.Thread(
                    target=self._hide_owned_windows_loop,
                    args=(process.pid, create_time, window_hider_stop),
                    name=f"promoter-window-hider-{process.pid}",
                    daemon=True,
                )
                window_hider_thread.start()
            primary_thread_id = (oldest_thread_id(process.pid) if self.configuration.launch_via_steam
                                 else suspended_primary_thread_id(process.pid))
            bridge_log_path = (
                Path(tempfile.gettempdir()) / f"coh2_frame_bridge_{process.pid}.log"
            ).resolve()
            try:
                bridge_log_offset = bridge_log_path.stat().st_size
            except OSError:
                bridge_log_offset = 0
            inject_dll(process.pid, self.configuration.hook_dll.resolve())
            send_bridge_command(
                process.pid,
                {"cmd": "capture", "enabled": bool(request.runtime.capture_frames)},
                attempts=240,
                retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix,
            )
            send_bridge_command(
                process.pid,
                {"cmd": "suppress_present", "enabled": bool(request.runtime.suppress_present)},
                attempts=240,
                retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix,
            )
            # Loading/archive bootstrap can depend on a functioning graphics
            # device.  Keep draw submission enabled until the token-matched
            # in-match observer is ready, then disable it in bootstrap().
            send_bridge_command(
                process.pid,
                {"cmd": "disable_rendering", "enabled": False},
                attempts=240,
                retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix,
            )
            send_bridge_command(
                process.pid,
                # Front-end/archive initialization runs at retail speed unless the
                # caller explicitly opts into bridge clock scaling.
                {"cmd": "speed", "value": float(self.configuration.bridge_time_scale)},
                attempts=240,
                retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix,
            )
            # The direct launch was created suspended. A Steam-created process
            # must keep running so its loader can complete DLL initialization.
            if not self.configuration.launch_via_steam:
                resume_owned_process(process.pid)
            if request.runtime.show_status_console:
                watcher = Path(__file__).resolve().parents[2] / "tools" / "watch_runtime_status.py"
                if not watcher.is_file():
                    raise FileNotFoundError(f"status console watcher is missing: {watcher}")
                status_console = subprocess.Popen(
                    [
                        sys.executable,
                        str(watcher),
                        "--job-dir",
                        str(job_dir.resolve()),
                        "--game-pid",
                        str(process.pid),
                    ],
                    cwd=str(watcher.parent.parent),
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                    close_fds=True,
                )
            state.process = process
            state.create_time = create_time
            state.primary_thread_id = primary_thread_id
            state.steam_gameprocess_log = steam_gameprocess_log
            state.steam_gameprocess_log_offset = steam_gameprocess_log_offset
            state.bridge_log_path = bridge_log_path
            state.bridge_log_offset = bridge_log_offset
            state.window_hider_stop = window_hider_stop
            state.window_hider_thread = window_hider_thread
            state.status_console = status_console
            self._write_backup_manifest(state)
            with self._lock:
                self._sessions[process.pid] = state
            return OwnedRuntimeSession(process.pid, token, create_time)
        except Exception:
            if window_hider_stop is not None:
                window_hider_stop.set()
            if window_hider_thread is not None:
                window_hider_thread.join(timeout=2.0)
            if process is not None:
                try:
                    terminate_owned_process(
                        process.pid,
                        expected_executable=executable,
                        expected_create_time=process.create_time,
                    )
                except Exception:
                    pass
            if state.desktop_lease is not None:
                try:
                    state.desktop_lease.close()
                except OSError:
                    pass
            try:
                self._restore_script(state)
            except OSError:
                pass
            raise

    def authorize(self, session: OwnedRuntimeSession) -> AuthorizationEvidence:
        state = self._state(session)
        if state.process is None:
            raise RuntimeError("owned Steam process was not attached")
        policy = NativeAuthorizationPolicy.load(self.configuration.policy_path.resolve())
        timeout = 0.0 if state.authorization_confirmed else max(0.1, self.configuration.authorization_timeout)
        deadline = time.monotonic() + timeout
        last = inspect_native_authorization(session.pid, policy)
        while not last.native_path_intact and time.monotonic() < deadline:
            if state.process.poll() is not None:
                break
            time.sleep(0.25)
            last = inspect_native_authorization(session.pid, policy)
        state.authorization_confirmed = bool(last.native_path_intact)
        return AuthorizationEvidence(
            native_path_intact=last.native_path_intact,
            details=last.to_dict(),
            failures=list(last.failures),
        )

    def bootstrap(
        self,
        session: OwnedRuntimeSession,
        request: TrainingRequest,
        script_path: Path,
        episode: int,
        *,
        minimum_mtime: float | None = None,
        maximum_status_sequence: int | None = None,
    ) -> BootstrapEvidence:
        state = self._state(session)
        if self.configuration.session_loop:
            if not state.frontend_ready:
                raise RuntimeError("previous world has not acknowledged unloading")
            state.active_episode = int(episode)
            state.episode_started_at = time.time()
            state.samplers.clear()
            state.observer_initial.clear()
            state.saw_in_match.clear()
            state.frontend_ready = False
        self._deploy_script(state, script_path)
        self._deploy_session_scar(state)
        self._deploy_session_config(state, request)
        gate_stop = threading.Event()
        gate_evidence: dict[str, Any] = {"posts": 0, "hwnd": None}

        from .mission_gate import MissionGate
        from .event_sampler import ReadOnlyProcessMemory, module_base, WORLD_STATIC_RVA, WORLD_TICK_OFFSET, WORLD_GAME_STATE_OFFSET
        mission_gate = MissionGate()
        def pass_loading_gate() -> None:
            # A single key is sufficient once the retail load-complete gate
            # exists.  Posting at 20 Hz produced hundreds of queued Space
            # messages on large maps; 4 Hz remains responsive without leaking
            # a burst of stale input into the live match.
            while not gate_stop.wait(0.25):
                if mission_started(self._warnings_log_path(), state.launched_at):
                    # Stop loading keyboard input once a native world exists.
                    # Tick 1/2 can still be start-paused; clock advancement and
                    # observer sequence >=5 are verified separately below.
                    try:
                        import psutil
                        live = psutil.Process(session.pid)
                        if (abs(live.create_time()-state.process.create_time)>0.01
                                or Path(live.exe()).resolve()!=state.executable.resolve()
                                or state.desktop_lease is None):
                            raise RuntimeError("loading gate identity/isolation mismatch")
                        base = module_base(session.pid, state.executable.name)
                        if not base:raise RuntimeError("native module missing")
                        with ReadOnlyProcessMemory(session.pid) as memory:
                            tick=memory.u32(base+WORLD_STATIC_RVA+WORLD_TICK_OFFSET)
                            game_state=memory.u32(base+WORLD_STATIC_RVA+WORLD_GAME_STATE_OFFSET)
                        decision=mission_gate.decide(time.monotonic(),tick,game_state)
                        gate_evidence["post_mission_native"]={"tick":tick,"game_state":game_state,"decision":decision,"attempts":mission_gate.posts}
                    except Exception as error:
                        gate_evidence["post_mission_read_error"]=repr(error)
                        return
                    if tick > 0 or game_state != 0:
                        gate_evidence["keyboard_stopped_at_native_world"] = True
                        return
                    # The isolated desktop does not deliver a WM_PAUSE as an
                    # engine pause transition. Recovery belongs to the exact
                    # main-thread native bootstrap bridge, with native guards.
                    if decision.startswith('stop'):return
                    if decision=='wait':continue
                hwnd = (post_space_to_process(session.pid, state.desktop_lease.handle)
                        if state.desktop_lease is not None
                        else post_space_to_process(session.pid))
                if hwnd is not None:
                    gate_evidence["posts"] += 1
                    gate_evidence["hwnd"] = hwnd

        gate_thread = threading.Thread(
            target=pass_loading_gate,
            name=f"promoter-bootstrap-loading-gate-{session.pid}",
            daemon=True,
        )
        gate_thread.start()
        try:
            # A fresh COH2 window can require a loading-screen acknowledgement
            # before ArchiveManager finishes.  Keep the PID-scoped gate active
            # across both archive readiness and script injection; starting it
            # after the archive wait deadlocks unattended natural sessions.
            archive_evidence = self._wait_for_archive_manager(state)
            result = request_scripted_session(
                session.pid,
                NativeAuthorizationPolicy.load(self.configuration.policy_path.resolve()),
                game_root=state.executable.parent,
                timeout=self.configuration.bootstrap_timeout,
                marker_name=self.configuration.bootstrap_marker_name,
                execution_thread_id=state.primary_thread_id,
                bridge_log=state.bridge_log_path,
                send_command=partial(
                    send_bridge_command,
                    pipe_prefix=self.configuration.control_pipe_prefix,
                    attempts=240,
                    retry_delay=0.05,
                ),
            )
        finally:
            gate_stop.set()
            gate_thread.join(timeout=2.0)
        # Session bootstrap suppresses Present while loading. Restore the
        # collector's requested live rendering before waiting for roster proof.
        observer_id = None
        if result.ok:
            send_bridge_command(session.pid,
                {"cmd": "suppress_present", "enabled": bool(request.runtime.suppress_present)},
                attempts=240, retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix)
            result.render_suppressed = bool(request.runtime.suppress_present)
        observer_evidence: SessionObserverEvidence | None = None
        bootstrap_entry = (
            "NativeCustomLobby" if request.is_spectator else "Game_StartSkirmish"
        )
        if result.ok and self.configuration.capability_session_observer:
            active_count = sum(
                slot.controller in {"training_agent", "computer"}
                or (slot.controller == "player" and slot.human_control_enabled)
                for slot in request.lobby.slots
            )
            observer_ready = False
            observer_deadline = time.monotonic() + max(
                0.0, float(self.configuration.observer_ready_timeout)
            )
            observer_gate_posted_at = 0.0
            while time.monotonic() <= observer_deadline:
                evidence_floor = state.launched_at - 1.0
                if minimum_mtime is not None:
                    evidence_floor = max(evidence_floor, float(minimum_mtime))
                candidate = read_observer_status(
                    expected_token=self._observer_token(state),
                    minimum_mtime=evidence_floor,
                    path=self._observer_path(),
                )
                if candidate is not None:
                    observer_evidence = candidate
                    known_tickers = [
                        value for value in candidate.tickers if value is not None
                    ]
                    spectator = request.is_spectator
                    embedded_observers = [
                        player
                        for player in candidate.players
                        if player.get("embedded_observer_sanitized") is True
                    ]
                    combat_players = [
                        player
                        for player in candidate.players
                        if player.get("embedded_observer_sanitized") is not True
                    ]
                    expected_ai_roster = sorted(
                        (
                            int(slot.team) - 1,
                            self._normalise_faction(slot.faction),
                            {"easy": 0, "standard": 1, "hard": 2, "expert": 3}[
                                slot.difficulty
                            ],
                        )
                        for slot in request.lobby.slots
                        if slot.controller == "computer"
                    )
                    observed_ai_roster = sorted(
                        (
                            int(player.get("team_zero_based", -1)),
                            self._normalise_faction(str(player.get("race", ""))),
                            int(player.get("ai_difficulty", -1)),
                        )
                        for player in combat_players
                    )
                    roster_ready = bool(
                        len(combat_players) == active_count
                        and (
                            not spectator
                            or (
                                len(embedded_observers) == 1
                                and embedded_observers[0].get("human") is True
                                and embedded_observers[0].get("ai_enabled") is False
                                and embedded_observers[0].get("ai_is_ai_player") is False
                                and int(embedded_observers[0].get("squad_count") or 0) == 0
                                and int(embedded_observers[0].get("entity_count") or 0) == 0
                                and all(
                                    player.get("ai_is_ai_player") is True
                                    and player.get("ai_enabled") is True
                                    and player.get("human") is False
                                    for player in combat_players
                                )
                                and observed_ai_roster == expected_ai_roster
                            )
                        )
                    )
                    sequence_reset_ok = (
                        maximum_status_sequence is None
                        or candidate.sequence < int(maximum_status_sequence)
                    )
                    observer_ready = bool(
                        candidate.mode_ready
                        and roster_ready
                        and sequence_reset_ok
                        # A slow map can publish its first few SCAR status
                        # records while still sitting at the retail
                        # load-complete acknowledgement.  Requiring several
                        # advancing records proves that the simulation clock
                        # is live instead of accepting a match frozen at
                        # sequence 2 or 3.
                        and candidate.sequence >= 5
                        and (
                            request.lobby.mode != "victory_point"
                            or len(known_tickers) >= 2
                        )
                    )
                    if observer_ready:
                        break
                # request_scripted_session() returns when Game_StartSkirmish
                # is accepted, which can be tens of seconds before a large
                # map displays its final "press any key" gate.  Continue a
                # low-rate, exact-PID acknowledgement until the token-matched
                # observer proves five live simulation records.  This is a
                # loading action only; it stops before bootstrap succeeds.
                now = time.monotonic()
                if (now - observer_gate_posted_at >= 1.0
                        and not mission_started(self._warnings_log_path(), state.launched_at)):
                    hwnd = (post_space_to_process(session.pid, state.desktop_lease.handle)
                            if state.desktop_lease is not None
                            else post_space_to_process(session.pid))
                    observer_gate_posted_at = now
                    if hwnd is not None:
                        gate_evidence["posts"] += 1
                        gate_evidence["observer_posts"] = int(
                            gate_evidence.get("observer_posts", 0)
                        ) + 1
                        gate_evidence["hwnd"] = hwnd
                time.sleep(0.05)
            if not observer_ready:
                actual_players = (
                    [dict(player) for player in observer_evidence.players]
                    if observer_evidence is not None
                    else []
                )
                if request.is_spectator and actual_players and not roster_ready:
                    roster_failure = (
                        "engine roster rejected for spectator collection: expected exactly "
                        "two true AI combat players and no local human combat player; "
                        f"observed={actual_players!r}"
                    )
                elif actual_players:
                    roster_failure = (
                        "valid roster but simulation did not advance to five observer records; "
                        f"sequence={observer_evidence.sequence if observer_evidence else None}; "
                        f"loading_gate={gate_evidence!r}"
                    )
                else:
                    roster_failure = (
                        "capability SCAR Init did not publish token-matched players "
                        "and win-condition evidence"
                    )
                return BootstrapEvidence(
                    script_loaded=result.script_loaded,
                    start_called=result.start_called,
                    accepted={
                        "map_id": request.lobby.map_id,
                        "scenario": request.lobby.map.scenario if request.lobby.map else "",
                        "entry": bootstrap_entry,
                        "lobby_ui_skipped": True,
                        "render_suppressed": result.render_suppressed,
                        "archive_manager": archive_evidence,
                        "bootstrap_loading_gate": gate_evidence,
                        "session_observer": self._observer_dict(observer_evidence),
                    },
                    failure=roster_failure,
                )
        if result.ok:
            send_bridge_command(
                session.pid,
                {"cmd": "prevent_quit", "enabled": True},
                attempts=240,
                retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix,
            )
            send_bridge_command(
                session.pid,
                {
                    "cmd": "disable_rendering",
                    "enabled": bool(request.runtime.disable_rendering),
                },
                attempts=240,
                retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix,
            )
            # Loading remains at real time, but once the token-matched match
            # observer is ready the WebUI request is the authoritative in-match
            # multiplier.  This native QPC/GetTickCount/Sleep hook is the only
            # mechanism shown by wall-clock/game-clock evidence to affect speed.
            send_bridge_command(
                session.pid,
                {"cmd": "speed", "value": float(request.runtime.speed)},
                attempts=240,
                retry_delay=0.05,
                pipe_prefix=self.configuration.control_pipe_prefix,
            )
            output = state.job_dir / f"episode_{int(episode):04d}"
            from .event_sampler import WorldStateReader
            world_reader = WorldStateReader(session.pid, self.configuration.game_module_name or "RelicCoH2.exe")
            visibility_probe = None
            visibility_enabled, observer_id = self._visibility_settings(observer_evidence)
            if visibility_enabled:
                # One channel per sampler; the sampler polls it once per state
                # sample.  A failing probe leaves the flag unset rather than
                # defaulting to visible, so a bridge without GET_VISIBILITY
                # degrades to "no visibility data", never to leaked information.
                # The capability runtime directory lives under the pinned game
                # root, which is exactly the executable directory.
                channel_options = {"session_token": self._observer_token(state)}
                if self.configuration.user_data_root is not None:
                    channel_options["ack_path"] = self.configuration.user_data_root / "__promoter_capability_ack.txt"
                probe_channel = CapabilityScarChannel(state.executable.parent, **channel_options)
                def world_ended():
                    try:
                        return world_reader.stamp()[0] != 0
                    except (OSError, ValueError):
                        return True
                probe_channel.visibility_cancelled = world_ended

                def visibility_probe(points, _channel=probe_channel, _observer=observer_id):
                    flags = _channel.visibility(points, observer_player_id=_observer)
                    return flags, dict(_channel.last_census), dict(_channel.last_auxiliary)

            sampler_options = {}
            sampler_options["completion_probe"] = world_reader.stamp
            sampler_options["scalar_probe"] = world_reader.snapshot
            sampler_options["terminal_observer_probe"] = lambda: self.observer_status(session)
            if self.configuration.game_module_name is not None:
                sampler_options["module_name"] = self.configuration.game_module_name
            state.samplers[int(episode)] = EventStateSampler(
                session.pid, output, visibility_probe=visibility_probe,
                observer_player_id=observer_id, **sampler_options,
            )
            if observer_evidence is not None:
                state.observer_initial[int(episode)] = observer_evidence
        return BootstrapEvidence(
            script_loaded=result.script_loaded,
            start_called=result.start_called,
            accepted={
                "map_id": request.lobby.map_id,
                "scenario": request.lobby.map.scenario if request.lobby.map else "",
                "entry": bootstrap_entry,
                "lobby_ui_skipped": True,
                "render_suppressed": result.render_suppressed,
                "frame_capture_enabled": bool(request.runtime.capture_frames),
                "render_work_disabled": bool(request.runtime.disable_rendering),
                "native_time_scale_requested": float(request.runtime.speed),
                "archive_manager": archive_evidence,
                "bootstrap_loading_gate": gate_evidence,
                "session_observer": self._observer_dict(observer_evidence),
                "resolved_observer_player_id": observer_id,
                "observer_faction": self.configuration.visibility_observer_faction or _FOW_OBSERVER_FACTION,
            },
            failure=result.failure,
        )

    def set_speed(self, session: OwnedRuntimeSession, value: float) -> None:
        """Change the bridge time-scale for an owned live session."""

        send_bridge_command(
            session.pid,
            {"cmd": "speed", "value": float(value)},
            attempts=240,
            retry_delay=0.05,
            pipe_prefix=self.configuration.control_pipe_prefix,
        )

    def _observer_token(self, state: _NativeSessionState) -> str:
        if self.configuration.session_loop:
            return f"{state.job_dir.name}-e{state.active_episode:08d}"
        return state.job_dir.name

    def observer_status(self, session: OwnedRuntimeSession) -> SessionObserverEvidence | None:
        state = self._state(session)
        return read_observer_status(
            expected_token=self._observer_token(state),
            minimum_mtime=(state.episode_started_at if self.configuration.session_loop else state.launched_at) - 1.0,
            path=self._observer_path(),
        )

    def _observer_path(self) -> Path:
        if self.configuration.user_data_root is not None:
            return self.configuration.user_data_root / "__promoter_session_observer.txt"
        return observer_status_path()

    def restart_to_frontend(
        self,
        session: OwnedRuntimeSession,
        *,
        scenario: str,
        settle_seconds: float = 6.0,
    ) -> None:
        """Ask the running game to leave the match and settle on the front end."""
        state = self._state(session)
        offset = 0
        if self.configuration.session_loop:
            self.set_speed(session, 1.0)
            if not state.bridge_log_path:
                raise RuntimeError("loop bridge acknowledgement log is unavailable")
            offset = state.bridge_log_path.stat().st_size
        send_bridge_command(
            session.pid,
            {"cmd": "restart_match", "scenario": str(scenario)},
            attempts=240,
            retry_delay=0.05,
            pipe_prefix=self.configuration.control_pipe_prefix,
        )
        if self.configuration.session_loop:
            deadline = time.monotonic() + self.configuration.restart_timeout
            while time.monotonic() < deadline:
                if state.process.poll() is not None:
                    raise RuntimeError("owned game exited while unloading the previous world")
                try:
                    with state.bridge_log_path.open("rb") as stream:
                        stream.seek(offset)
                        fresh = stream.read().decode("utf-8", errors="replace")
                except OSError:
                    time.sleep(0.1)
                    continue
                if "restart failed:" in fresh:
                    raise RuntimeError(f"native world unload failed: {fresh[-1500:]}")
                if "restart ready:" in fresh:
                    state.frontend_ready = True
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError("native world unload acknowledgement missing")
        # The bridge executes the request on the next engine frame.  Give the
        # front end a short real-time window to tear the match down before the
        # next session_bootstrap request is sent.
        time.sleep(max(0.0, float(settle_seconds)))
        # Remove stale match evidence so the next bootstrap cannot mistake the
        # previous match's status line for the new match.  The SCAR bridge will
        # recreate the file when the next scenario is live.
        try:
            self._observer_path().unlink()
        except FileNotFoundError:
            pass

    def _wait_for_archive_manager(self, state: _NativeSessionState) -> dict[str, Any]:
        warnings_log = self._warnings_log_path()
        marker = "GlobalInit -- Done load for step: 'ArchiveManager'"
        deadline = time.monotonic() + max(
            0.1, float(self.configuration.archive_ready_timeout)
        )
        while time.monotonic() < deadline:
            if state.process.poll() is not None:
                raise RuntimeError(
                    f"owned RelicCoH2.exe exited with code {state.process.returncode} before archive mount"
                )
            try:
                stat = warnings_log.stat()
                text = warnings_log.read_text(encoding="utf-8", errors="replace")
                if stat.st_mtime >= state.launched_at - 1.0 and marker in text:
                    return {
                        "warnings_log": str(warnings_log),
                        "mtime": stat.st_mtime,
                        "marker": marker,
                    }
            except OSError:
                pass
            time.sleep(0.1)
        try:
            process = psutil.Process(state.process.pid)
            cpu_seconds = sum(process.cpu_times()[:2])
            thread_count = process.num_threads()
        except psutil.Error:
            cpu_seconds = -1.0
            thread_count = -1
        try:
            warnings_mtime = warnings_log.stat().st_mtime
        except OSError:
            warnings_mtime = 0.0
        if warnings_mtime < state.launched_at - 1.0:
            registration = self._steam_registration_evidence(state)
            if registration["status"] == "not_registered":
                remedy = (
                    "Steam did not register the owned project-copy PID; the current "
                    "client requires a Steam-created app process, so restarting Steam "
                    "alone is not a remedy"
                )
            elif registration["status"] == "registered":
                remedy = (
                    "Steam registered the owned PID, but the game still stopped before "
                    "global initialization"
                )
            else:
                remedy = "Steam PID registration could not be verified from gameprocess_log.txt"
            raise RuntimeError(
                "owned RelicCoH2.exe did not enter global initialization: "
                f"warnings.log stayed stale, cpu_seconds={cpu_seconds:.3f}, "
                f"threads={thread_count}; {remedy}"
            )
        raise RuntimeError(
            f"archive manager did not become ready within {self.configuration.archive_ready_timeout:.1f}s"
        )

    @staticmethod
    def _steam_registration_evidence(state: _NativeSessionState) -> dict[str, Any]:
        log_path = state.steam_gameprocess_log
        if log_path is None:
            return {"status": "unavailable", "log": "", "offset": 0}
        try:
            with log_path.open("rb") as stream:
                stream.seek(max(0, int(state.steam_gameprocess_log_offset)))
                fresh_text = stream.read().decode("utf-8", errors="replace")
        except OSError:
            return {
                "status": "unavailable",
                "log": str(log_path),
                "offset": int(state.steam_gameprocess_log_offset),
            }
        needle = f"AppID 231430 adding PID {int(state.process.pid)} "
        return {
            "status": "registered" if needle in fresh_text else "not_registered",
            "log": str(log_path),
            "offset": int(state.steam_gameprocess_log_offset),
        }

    def poll(
        self,
        session: OwnedRuntimeSession,
        request: TrainingRequest,
        episode: int,
        timeout: float,
        stop_event: threading.Event,
    ) -> RuntimePoll:
        state = self._state(session)
        if state.process.poll() is not None:
            return RuntimePoll(
                RuntimeObservation(pid=session.pid, process_alive=False, last_event="process_exited"),
                failure=f"owned RelicCoH2.exe exited with code {state.process.returncode}",
            )
        if stop_event.wait(max(0.0, float(timeout))):
            return RuntimePoll(RuntimeObservation(pid=session.pid, last_event="stop_requested"))
        sampler = state.samplers.get(int(episode))
        if sampler is None:
            return RuntimePoll(
                RuntimeObservation(pid=session.pid, last_event="sampler_missing"),
                failure="event/state sampler was not initialized",
            )
        try:
            observation = sampler.sample()
        except (OSError, RuntimeError, psutil.Error) as exc:
            return RuntimePoll(
                RuntimeObservation(pid=session.pid, process_alive=True, last_event="state_pending"),
                failure=f"read-only state sampler failed: {exc}",
            )
        observer = None
        initial_observer = state.observer_initial.get(int(episode))
        if initial_observer is not None:
            observer = read_observer_status(
                expected_token=self._observer_token(state),
                minimum_mtime=(state.episode_started_at if self.configuration.session_loop else state.launched_at) - 1.0,
                path=self._observer_path(),
            ) or initial_observer
            self._apply_observer(observation, request, initial_observer, observer)
        self._apply_engine_session_evidence(observation, request, state)
        if observation.in_match:
            state.saw_in_match.add(int(episode))
        terminal = bool(int(episode) in state.saw_in_match and sampler.last_game_state == 1)
        if terminal and initial_observer is not None:
            # The simulation callback and read-only memory sampler can cross
            # the terminal boundary on adjacent 100 ms slices.  Give the
            # observer a short chance to serialize its final ticker/winner.
            deadline = time.monotonic() + 0.75
            while time.monotonic() < deadline:
                latest = read_observer_status(
                    expected_token=self._observer_token(state),
                    minimum_mtime=(state.episode_started_at if self.configuration.session_loop else state.launched_at) - 1.0,
                    path=self._observer_path(),
                )
                if latest is not None:
                    observer = latest
                    self._apply_observer(observation, request, initial_observer, latest)
                    if observation.winner_team not in (1, 2):
                        winner, winner_source = latest.winner(
                            allow_annihilation=True
                        )
                        if winner is not None:
                            observation.winner_team = winner
                            observation.winner_source = winner_source
                    if observation.winner_team in (1, 2):
                        break
                time.sleep(0.05)
            # The reviewed build's team+0xA0 byte is a dynamic field, not a
            # dependable winner flag.  A configured observer must provide the
            # authoritative CCM/ticker result or the episode stays invalid.
            if observation.winner_source not in {
                "scar_ccm_winning_team",
                "scar_vp_tickers",
                "scar_surviving_squads",
                "scar_surviving_assets",
            }:
                observation.winner_team = None
                observation.winner_source = ""
        if terminal and request.runtime.save_replays:
            observation.replay = self._archive_latest_replay_after(
                state.episode_started_at if self.configuration.session_loop else state.launched_at,
                state.job_dir / f"episode_{int(episode):04d}" / "terminal.rec",
                diagnostics_path=(state.job_dir / f"episode_{int(episode):04d}" /
                    "terminal_archive_diagnostics.json" if
                    os.environ.get("COH2_TERMINAL_ARCHIVE_DIAGNOSTICS") == "1" else None),
                diagnostics_context={
                    "pid": session.pid, "process_create_time": state.create_time,
                    "job_dir": str(state.job_dir), "episode_index": int(episode),
                    "episode_token": self._observer_token(state),
                    "terminal_world_ticks": observation.world_ticks,
                    "terminal_reason": observation.terminal_reason,
                    "winner_team": observation.winner_team,
                    "winner_source": observation.winner_source,
                    "identity_source": "existing owned session and current terminal poll; diagnostics only",
                } if os.environ.get("COH2_TERMINAL_ARCHIVE_DIAGNOSTICS") == "1" else None,
            )
            if observation.replay and request.runtime.export_replays_to_playback:
                observation.replay_export = self._export_archived_replay(
                    Path(observation.replay),
                    job_id=state.job_dir.name,
                    episode=episode,
                )
        return RuntimePoll(observation, terminal=terminal)

    @staticmethod
    def _observer_dict(evidence: SessionObserverEvidence | None) -> dict[str, Any] | None:
        if evidence is None:
            return None
        winner, winner_source = evidence.winner()
        return {
            "token": evidence.token,
            "sequence": evidence.sequence,
            "mode": evidence.mode,
            "mode_ready": evidence.mode_ready,
            "ticket_target": evidence.ticket_target,
            "initial_tickers": list(evidence.initial_tickers),
            "tickers": list(evidence.tickers),
            "winner_team": winner,
            "winner_source": winner_source,
            "starting_resources": evidence.starting_resources,
            "starting_positions": evidence.starting_positions,
            "fog_of_war": evidence.fog_of_war,
            "players": [dict(player) for player in evidence.players],
            "read_only_observer": evidence.read_only_observer,
            "outbound_query_commands": evidence.outbound_query_commands,
            "outbound_game_command_attempts": evidence.outbound_game_command_attempts,
            "outbound_game_commands_executed": evidence.outbound_game_commands_executed,
            "status_path": evidence.status_path,
            "mtime": evidence.mtime,
        }

    @staticmethod
    def _normalise_faction(race: str) -> str:
        value = race.strip().casefold().replace("-", "_").replace(" ", "_")
        aliases = {
            "aef": "usf",
            "american": "usf",
            "west_german": "west_german",
            "okw": "west_german",
            "british": "british",
        }
        return aliases.get(value, value)

    @classmethod
    def _apply_observer(
        cls,
        observation: RuntimeObservation,
        request: TrainingRequest,
        initial: SessionObserverEvidence,
        latest: SessionObserverEvidence,
    ) -> None:
        active_slots = [
            slot
            for slot in request.lobby.slots
            if slot.controller in {"training_agent", "computer"}
            or (slot.controller == "player" and slot.human_control_enabled)
        ]
        rows: list[dict[str, Any]] = []
        combat_initial_players = [
            player
            for player in initial.players
            if player.get("embedded_observer_sanitized") is not True
        ]
        unmatched = [dict(player) for player in combat_initial_players]
        difficulty_level = {"easy": 0, "standard": 1, "hard": 2, "expert": 3}

        def controller_matches(expected_controller: str, actual: dict[str, Any]) -> bool:
            """Match roster identity before team/faction in shuffled large games."""

            if expected_controller in {"player", "training_agent"}:
                return bool(actual.get("human")) and actual.get("ai_is_ai_player") is not True
            if expected_controller == "computer":
                if actual.get("ai_is_ai_player") is not None:
                    return actual.get("ai_is_ai_player") is True
                return bool(actual.get("ai_enabled")) and not bool(actual.get("human"))
            return False

        for expected in active_slots:
            expected_faction = cls._normalise_faction(expected.faction)
            expected_difficulty = difficulty_level.get(expected.difficulty)

            def identity(actual: dict[str, Any]) -> bool:
                return controller_matches(expected.controller, actual)

            predicates = [
                lambda actual: (
                    identity(actual)
                    and int(actual["team_zero_based"]) + 1 == expected.team
                    and cls._normalise_faction(str(actual["race"])) == expected_faction
                    and (
                        expected.controller != "computer"
                        or actual.get("ai_difficulty") in {None, expected_difficulty}
                    )
                ),
                lambda actual: (
                    identity(actual)
                    and int(actual["team_zero_based"]) + 1 == expected.team
                    and cls._normalise_faction(str(actual["race"])) == expected_faction
                ),
                lambda actual: (
                    identity(actual)
                    and int(actual["team_zero_based"]) + 1 == expected.team
                ),
                identity,
            ]
            match_index = None
            for predicate in predicates:
                match_index = next(
                    (
                        index
                        for index, actual in enumerate(unmatched)
                        if predicate(actual)
                    ),
                    None,
                )
                if match_index is not None:
                    break
            if match_index is None:
                continue
            actual = unmatched.pop(match_index)
            # AI_Enable may make an AI controller run commands for a
            # human-origin player, but it does not turn that roster entry into
            # an AI slot. Prefer the v4 slot-type evidence; otherwise a human
            # observer would be mislabeled as a computer and a false spectator
            # topology could pass the ordinary requested/observed comparison.
            if expected.controller == "player" and actual["human"]:
                controller = "player"
            elif actual.get("ai_is_ai_player") is True:
                controller = "computer"
            elif actual["human"]:
                controller = "training_agent"
            elif (
                actual.get("ai_is_ai_player") is None
                and actual["ai_enabled"]
            ):
                # Legacy v1-v3 evidence has no AI_IsAIPlayer field. Retain
                # compatibility for non-spectator historical observations;
                # the spectator roster gate requires v4 explicit True.
                controller = "computer"
            else:
                controller = "uncontrolled"
            row: dict[str, Any] = {
                "slot": expected.slot,
                "controller": controller,
                "team": int(actual["team_zero_based"]) + 1,
                "faction": cls._normalise_faction(str(actual["race"])),
            }
            if controller == "computer" and actual["difficulty_applied"]:
                actual_difficulty = actual.get("ai_difficulty")
                if actual_difficulty in {0, 1, 2, 3}:
                    row["difficulty"] = {
                        0: "easy",
                        1: "standard",
                        2: "hard",
                        3: "expert",
                    }[int(actual_difficulty)]
                else:
                    row["difficulty"] = expected.difficulty
            rows.append(row)
        if len(combat_initial_players) == len(active_slots):
            rows.extend(
                {"slot": slot.slot, "controller": "closed"}
                for slot in request.lobby.slots
                if slot.controller == "closed"
            )
        observation.slots = rows
        observation.team_tickers = list(latest.tickers)
        observation.observer_players = [dict(player) for player in latest.players]
        observation.read_only_observer = latest.read_only_observer
        observation.outbound_query_commands = latest.outbound_query_commands
        observation.outbound_game_command_attempts = (
            latest.outbound_game_command_attempts
        )
        observation.outbound_game_commands_executed = (
            latest.outbound_game_commands_executed
        )
        if initial.mode_ready:
            observation.mode = request.lobby.mode
            observation.victory_condition = request.lobby.victory_condition
        if initial.starting_resources == request.lobby.starting_resources:
            observation.starting_resources = initial.starting_resources
        if initial.starting_positions == request.lobby.starting_positions:
            observation.starting_positions = initial.starting_positions
        if initial.fog_of_war == request.lobby.fog_of_war:
            observation.fog_of_war = initial.fog_of_war
        known_initial = [value for value in initial.initial_tickers if value is not None]
        known_applied_initial = [
            value for value in latest.initial_tickers if value is not None
        ]
        known_latest = [value for value in latest.tickers if value is not None]
        if (
            request.lobby.mode == "victory_point"
            and (
                (
                    len(known_initial) >= 2
                    and all(
                        value == request.lobby.ticket_count for value in known_initial
                    )
                )
                or (
                    len(known_applied_initial) >= 2
                    and all(
                        value == request.lobby.ticket_count
                        for value in known_applied_initial
                    )
                )
                or (
                    len(known_latest) >= 2
                    and all(value <= request.lobby.ticket_count for value in known_latest)
                    and any(value == request.lobby.ticket_count for value in known_latest)
                )
            )
        ):
            observation.ticket_count = request.lobby.ticket_count
        population_caps = [player["population_cap"] for player in initial.players]
        if (
            population_caps
            and all(player["population_cap_applied"] for player in initial.players)
            and all(value == request.lobby.population_cap for value in population_caps)
        ):
            observation.population_cap = request.lobby.population_cap
        winner, winner_source = latest.winner()
        if winner is not None:
            observation.winner_team = winner
            observation.winner_source = winner_source

    def _warnings_log_path(self) -> Path:
        if self.configuration.user_data_root is not None:
            return self.configuration.user_data_root / "warnings.log"
        return (
            Path.home()
            / "Documents"
            / "My Games"
            / "Company of Heroes 2"
            / "warnings.log"
        )

    def _apply_engine_session_evidence(
        self,
        observation: RuntimeObservation,
        request: TrainingRequest,
        state: _NativeSessionState,
    ) -> None:
        """Publish map fields only from the engine's fresh session log.

        Player rows prove the simulated roster, but they cannot prove which
        scenario the front end actually loaded.  The retail engine writes the
        authoritative qualified scenario and base win-condition names to its
        per-launch warnings log.
        """

        path = self._warnings_log_path()
        try:
            stat = path.stat()
            if stat.st_mtime < state.launched_at - 1.0:
                return
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        scenarios = re.findall(r"GAME -- Scenario:\s*([^\r\n]+)", text)
        win_conditions = re.findall(r"GAME -- Win Condition Name:\s*([^\r\n]+)", text)
        if win_conditions:
            observation.engine_win_condition = win_conditions[-1].strip()
        if not scenarios:
            return
        actual = scenarios[-1].strip()
        observation.engine_scenario = actual
        requested_map = request.lobby.map
        if requested_map is None:
            observation.map_id = actual
            observation.scenario = actual
            return
        canonical_actual = re.sub(r"[^a-z0-9]", "", actual.casefold())
        canonical_requested = re.sub(
            r"[^a-z0-9]", "", requested_map.scenario.casefold()
        )
        expected_marker = canonical_requested
        if expected_marker and expected_marker in canonical_actual:
            observation.map_id = requested_map.id
            observation.scenario = requested_map.scenario
        else:
            # Fail closed with the actual qualified scenario so the normal
            # requested/observed comparison records a concrete mismatch.
            observation.map_id = actual
            observation.scenario = actual

    @staticmethod
    def _archive_bridge_log(state: _NativeSessionState) -> tuple[bool, str]:
        source = state.bridge_log_path
        if source is None or not source.is_file():
            return True, ""
        try:
            with source.open("rb") as stream:
                stream.seek(max(0, int(state.bridge_log_offset)))
                payload = stream.read()
            if payload and f"pid={state.process.pid}".encode("ascii") not in payload:
                return False, "bridge log did not contain the owned PID"
            destination = (
                state.job_dir
                / "native_logs"
                / f"coh2_frame_bridge_{state.process.pid}.log"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            if state.bridge_log_offset == 0:
                source.unlink(missing_ok=True)
            return True, str(destination)
        except OSError as exc:
            return False, str(exc)

    def shutdown(self, session: OwnedRuntimeSession) -> ShutdownEvidence:
        state = self._state(session)
        failures: list[str] = []
        bridge_log_archive = ""
        try:
            try:
                send_bridge_command(
                    session.pid,
                    {"cmd": "prevent_quit", "enabled": False},
                    attempts=2,
                    retry_delay=0.01,
                    pipe_prefix=self.configuration.control_pipe_prefix,
                )
            except OSError:
                pass
            try:
                send_bridge_command(
                    session.pid,
                    {"cmd": "shutdown"},
                    attempts=2,
                    retry_delay=0.01,
                    pipe_prefix=self.configuration.control_pipe_prefix,
                )
            except OSError:
                pass
            try:
                terminate_owned_process(
                    session.pid,
                    expected_executable=state.executable,
                    expected_create_time=state.create_time,
                )
            except Exception as exc:
                failures.append(f"game shutdown failed: {exc}")
        finally:
            if state.window_hider_stop is not None:
                state.window_hider_stop.set()
            if state.window_hider_thread is not None:
                state.window_hider_thread.join(timeout=2.0)
                if state.window_hider_thread.is_alive():
                    failures.append("window hider did not stop")
            if state.desktop_lease is not None:
                try:
                    state.desktop_lease.close()
                except OSError as exc:
                    failures.append(f"isolated desktop close failed: {exc}")
            bridge_log_ok, bridge_log_archive = self._archive_bridge_log(state)
            if not bridge_log_ok:
                failures.append(f"bridge log archival failed: {bridge_log_archive}")
            script_restored = self._restore_script(state)
            scar_restored = self._restore_session_scar(state)
            session_config_restored = self._restore_session_config(state)
            loose_files_restored = (
                script_restored
                and scar_restored
                and session_config_restored
            )
            console = state.status_console
            if console is not None and console.poll() is None:
                try:
                    console.terminate()
                    console.wait(timeout=5.0)
                except Exception as exc:
                    failures.append(f"status console shutdown failed: {exc}")
            with self._lock:
                self._sessions.pop(session.pid, None)
        residual_pids = []
        if psutil.pid_exists(session.pid):
            residual_pids.append(session.pid)
        if state.status_console is not None and state.status_console.poll() is None:
            residual_pids.append(int(state.status_console.pid))
        residual_files: list[str] = []
        if not script_restored:
            residual_files.append(str(state.script_destination or "session_script"))
        if not scar_restored:
            residual_files.append(str(state.scar_destination or "session_scar"))
        if not session_config_restored:
            residual_files.append(
                str(state.session_config_destination or "session_config")
            )
        process_exited = not residual_pids
        return ShutdownEvidence(
            process_exited=process_exited,
            ports_released=process_exited,
            loose_files_restored=loose_files_restored,
            residual_pids=tuple(residual_pids),
            residual_ports=(),
            residual_files=tuple(residual_files),
            details={
                "failures": failures,
                "bridge_log_archive": bridge_log_archive,
                "background_window_hidden": bool(self.configuration.hide_game_window),
                "game_desktop_isolated": bool(self.configuration.isolate_game_desktop),
            },
        )

    def _state(self, session: OwnedRuntimeSession) -> _NativeSessionState:
        with self._lock:
            state = self._sessions.get(int(session.pid))
        if state is None or state.token != session.ownership_token:
            raise RuntimeError("native adapter session ownership token does not match")
        return state

    @staticmethod
    def _atomic_write(path: Path, payload: bytes, token: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{token}.tmp")
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    @staticmethod
    def _write_backup_manifest(state: _NativeSessionState) -> None:
        files: list[dict[str, Any]] = []
        candidates = (
            (
                "session_script",
                state.script_destination,
                state.script_existed,
                state.script_backup,
                state.deployed_hash,
            ),
            (
                "session_scar",
                state.scar_destination,
                state.scar_existed,
                state.scar_backup,
                state.scar_deployed_hash,
            ),
            (
                "session_config",
                state.session_config_destination,
                state.session_config_existed,
                state.session_config_backup,
                state.session_config_deployed_hash,
            ),
        )
        for role, destination, existed, backup, deployed_hash in candidates:
            if destination is None:
                continue
            files.append(
                {
                    "role": role,
                    "destination": str(destination),
                    "existed": bool(existed),
                    "before_sha256": _digest(backup) if existed else None,
                    "deployed_sha256": deployed_hash or None,
                }
            )
        backup_dir = state.job_dir / "game_file_backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        (backup_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "promoter-game-file-backup-v1",
                    "ownership_token": state.token,
                    "files": files,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _deploy_script(self, state: _NativeSessionState, script_path: Path) -> None:
        # The reviewed bridge reads this isolated file through Win32.  The
        # directory is deliberately not mounted as a Relic module.
        destination = (
            state.executable.parent
            / self.configuration.session_store_name
            / "Data"
            / self.configuration.session_script_name
        )
        payload = script_path.read_bytes()
        if state.script_destination is None:
            state.script_destination = destination
            state.script_existed = destination.is_file()
            state.script_backup = destination.read_bytes() if state.script_existed else b""
            backup_dir = state.job_dir / "game_file_backup"
            backup_dir.mkdir(parents=True, exist_ok=True)
            if state.script_existed:
                (backup_dir / f"{destination.name}.before").write_bytes(
                    state.script_backup
                )
        self._atomic_write(destination, payload, state.token)
        state.deployed_hash = _digest(payload)
        self._write_backup_manifest(state)

    def _restore_script(self, state: _NativeSessionState) -> bool:
        destination = state.script_destination
        if destination is None:
            return True
        if not destination.exists():
            return not state.script_existed
        current = destination.read_bytes()
        if _digest(current) != state.deployed_hash:
            return False
        if state.script_existed:
            self._atomic_write(destination, state.script_backup, state.token)
            return destination.read_bytes() == state.script_backup
        else:
            destination.unlink()
            self._remove_empty_session_directories(destination, state.executable.parent)
            return not destination.exists()

    @staticmethod
    def _remove_empty_session_directories(destination: Path, game_root: Path) -> None:
        parent = destination.parent
        stop = game_root.resolve()
        while parent != stop:
            try:
                parent.rmdir()
            except OSError:
                return
            parent = parent.parent

    def _deploy_session_scar(self, state: _NativeSessionState) -> None:
        source = self.configuration.session_scar_path
        if source is None:
            return
        destination = (
            state.executable.parent
            / "CoH2"
            / "Data"
            / "scar"
            / self.configuration.session_scar_name
        )
        payload = source.resolve().read_bytes()
        if state.scar_destination is None:
            state.scar_destination = destination
            state.scar_existed = destination.is_file()
            state.scar_backup = destination.read_bytes() if state.scar_existed else b""
            backup_dir = state.job_dir / "game_file_backup"
            backup_dir.mkdir(parents=True, exist_ok=True)
            if state.scar_existed:
                (backup_dir / f"{destination.name}.before").write_bytes(state.scar_backup)
        self._atomic_write(destination, payload, state.token)
        state.scar_deployed_hash = _digest(payload)
        self._write_backup_manifest(state)

    def _restore_session_scar(self, state: _NativeSessionState) -> bool:
        destination = state.scar_destination
        if destination is None:
            return True
        if not destination.exists():
            return not state.scar_existed
        current = destination.read_bytes()
        if _digest(current) != state.scar_deployed_hash:
            return False
        if state.scar_existed:
            self._atomic_write(destination, state.scar_backup, state.token)
            return destination.read_bytes() == state.scar_backup
        destination.unlink()
        return not destination.exists()

    def _deploy_session_config(
        self, state: _NativeSessionState, request: TrainingRequest
    ) -> None:
        if not self.configuration.capability_session_observer:
            return
        destination = (
            state.executable.parent
            / "promoter_capability_runtime"
            / "session_config.lua"
        )
        payload = render_session_config_lua(
            request, observer_token=self._observer_token(state)
        ).encode("utf-8")
        if state.session_config_destination is None:
            state.session_config_destination = destination
            state.session_config_existed = destination.is_file()
            state.session_config_backup = (
                destination.read_bytes() if state.session_config_existed else b""
            )
            backup_dir = state.job_dir / "game_file_backup"
            backup_dir.mkdir(parents=True, exist_ok=True)
            if state.session_config_existed:
                (backup_dir / "session_config.lua.before").write_bytes(
                    state.session_config_backup
                )
        self._atomic_write(destination, payload, state.token)
        state.session_config_deployed_hash = _digest(payload)
        self._write_backup_manifest(state)

    def _restore_session_config(self, state: _NativeSessionState) -> bool:
        destination = state.session_config_destination
        if destination is None:
            return True
        if not destination.exists():
            return not state.session_config_existed
        current = destination.read_bytes()
        if _digest(current) != state.session_config_deployed_hash:
            return False
        if state.session_config_existed:
            self._atomic_write(destination, state.session_config_backup, state.token)
            return destination.read_bytes() == state.session_config_backup
        destination.unlink()
        return not destination.exists()

    def _archive_latest_replay_after(
        self,
        started_at: float,
        destination: Path,
        *,
        timeout: float = 5.0,
        diagnostics_path: Path | None = None,
        diagnostics_context: dict[str, Any] | None = None,
    ) -> str:
        root = self.configuration.replay_root or (
            Path.home()
            / "Documents"
            / "My Games"
            / "Company of Heroes 2"
            / "playback"
        )
        deadline = time.monotonic() + max(0.1, float(timeout))
        diagnostic = None
        if diagnostics_path is not None:
            diagnostic = {
                "schema": "terminal_replay_archive_diagnostics_v1",
                "source_root": str(root), "destination": str(destination),
                "episode_started_at": started_at, "timeout_seconds": float(timeout),
                "deadline_monotonic": deadline, "started_wall_time": time.time(),
                "binding": dict(diagnostics_context or {}), "events": [],
                "truncated_events": 0,
                "is_save_request_or_completion_receipt": False,
                "changes_acceptance_semantics": False,
            }

        def note(event, **fields):
            if diagnostic is not None:
                if len(diagnostic["events"]) < 512:
                    diagnostic["events"].append(dict(event=event, **fields))
                else:
                    diagnostic["truncated_events"] += 1

        def failure(exc):
            return dict(type=type(exc).__name__, errno=getattr(exc, "errno", None),
                        winerror=getattr(exc, "winerror", None), message=str(exc)[:500])

        def finish(value, reason):
            if diagnostic is not None:
                # Diagnostic publication is best-effort, after the unchanged
                # archive decision; it cannot turn a failed archive into success.
                diagnostic.update(returned_path=value, return_reason=reason,
                                  finished_wall_time=time.time())
                temporary = None
                try:
                    path = Path(diagnostics_path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
                    temporary.write_text(json.dumps(diagnostic, ensure_ascii=False,
                        indent=2, allow_nan=False), encoding="utf-8")
                    os.replace(temporary, path)
                except Exception:
                    pass
                finally:
                    if temporary is not None:
                        try:
                            temporary.unlink(missing_ok=True)
                        except OSError:
                            pass
            return value

        previous: tuple[Path, int, int] | None = None
        attempt = 0
        while True:
            attempt += 1
            current_path = None
            try:
                candidates = []
                for path in root.glob("*.rec"):
                    current_path = path
                    if path.name.casefold().startswith("promoter_"):
                        note("filtered_export", attempt=attempt, path=str(path))
                        continue
                    stat = path.stat()
                    eligible = stat.st_mtime >= started_at - 2.0 and stat.st_size > 0
                    note("candidate_stat", attempt=attempt, path=str(path),
                         size=stat.st_size, mtime=stat.st_mtime, mtime_ns=stat.st_mtime_ns,
                         eligible=eligible, zero_size=stat.st_size <= 0,
                         stale=stat.st_mtime < started_at - 2.0)
                    if eligible:
                        candidates.append((path, stat))
            except OSError as exc:
                note("enumerate_or_stat_error", attempt=attempt,
                     path=str(current_path) if current_path is not None else None,
                     error=failure(exc))
                candidates = []
            if candidates:
                source, stat = max(
                    candidates,
                    key=lambda item: (item[1].st_mtime_ns, item[0].name),
                )
                signature = (source, int(stat.st_size), int(stat.st_mtime_ns))
                note("selected_candidate", attempt=attempt, path=str(source),
                     size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                     stable=signature == previous,
                     previous_signature=([str(previous[0]), previous[1], previous[2]]
                                         if previous is not None else None))
                if signature == previous:
                    destination = destination.resolve()
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_name(
                        f".{destination.name}.{uuid.uuid4().hex}.tmp"
                    )
                    try:
                        shutil.copyfile(source, temporary)
                        copied_size = temporary.stat().st_size
                        if copied_size != stat.st_size:
                            note("copied_size_mismatch", attempt=attempt,
                                 source=str(source), expected_size=stat.st_size,
                                 actual_size=copied_size)
                            previous = None
                        else:
                            os.replace(temporary, destination)
                            note("archive_committed", attempt=attempt,
                                 source=str(source), destination=str(destination), size=copied_size)
                            return finish(str(destination), "stable_file_archived")
                    except OSError as exc:
                        note("copy_or_commit_error", attempt=attempt, source=str(source),
                             destination=str(destination), error=failure(exc))
                        previous = None
                    finally:
                        try:
                            temporary.unlink(missing_ok=True)
                        except OSError as exc:
                            note("temporary_cleanup_error", attempt=attempt,
                                 path=str(temporary), error=failure(exc))
                else:
                    previous = signature
            if time.monotonic() >= deadline:
                note("deadline_reached", attempt=attempt)
                return finish("", "deadline_without_archive")
            time.sleep(0.1)

    def _export_archived_replay(
        self,
        archived: Path,
        *,
        job_id: str,
        episode: int,
    ) -> str:
        """Copy a stable native replay artifact into the playback directory.

        The retail replay can be opened by the game, but direct commands from
        the runtime-injected SCAR bridge are not part of its native player
        input stream.  Callers must not treat this byte-for-byte export check
        as visual policy-fidelity evidence.
        """

        root = self.configuration.replay_export_root or self.configuration.replay_root or (
            Path.home()
            / "Documents"
            / "My Games"
            / "Company of Heroes 2"
            / "playback"
        )
        source = archived.resolve()
        if not source.is_file() or source.stat().st_size <= 0:
            return ""
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        safe_job = "".join(
            char for char in str(job_id) if char.isascii() and (char.isalnum() or char in "-_")
        ) or "job"
        destination = root / f"Promoter_{safe_job}_episode_{int(episode):04d}.rec"
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(source, temporary)
            if temporary.stat().st_size != source.stat().st_size:
                return ""
            os.replace(temporary, destination)
            return str(destination)
        except OSError:
            return ""
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
