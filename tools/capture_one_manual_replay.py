"""Read-only, one-match COH2 replay watcher for an already-running human game.

This process never sends input to the game, changes focus, or starts training.
The player should save the replay from the post-game screen.  A stable temp.rec
is retained as a fallback, but is not asserted to be a complete replay.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path


kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME)]
kernel32.GetProcessTimes.restype = wintypes.BOOL
kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
kernel32.GetExitCodeProcess.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


def process_identity(pid: int) -> tuple[float, bool] | None:
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        exit_code = wintypes.DWORD()
        if not kernel32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return None
        filetime = (created.dwHighDateTime << 32) | created.dwLowDateTime
        return filetime / 10_000_000 - 11_644_473_600, exit_code.value == 259
    finally:
        kernel32.CloseHandle(handle)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_stable(source: Path, destination_root: Path) -> dict:
    before = source.stat()
    digest = sha256(source)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("replay changed during hash")
    destination = destination_root / f"{source.stem}_{digest[:16]}{source.suffix}"
    if not destination.exists():
        shutil.copy2(source, destination)
    if destination.stat().st_size != before.st_size or sha256(destination) != digest:
        raise RuntimeError("copied replay failed SHA256 verification")
    return {
        "source": str(source),
        "copy": str(destination),
        "bytes": before.st_size,
        "source_mtime_ns": before.st_mtime_ns,
        "sha256": digest,
        "kind": "temporary_partial_unverified" if source.name.lower() == "temp.rec" else "player_saved_replay_unverified",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--started-unix", type=float, required=True)
    parser.add_argument("--playback", type=Path, required=True)
    parser.add_argument("--game-user", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    replays = args.out / "replays"
    replays.mkdir()
    identity = process_identity(args.pid)
    if identity is None or abs(identity[0] - args.started_unix) > 2 or not identity[1]:
        raise SystemExit("game PID identity changed before capture")
    baseline = {}
    for replay in args.playback.glob("*.rec"):
        try:
            info = replay.stat()
            baseline[str(replay)] = (info.st_size, info.st_mtime_ns)
        except OSError:
            pass
    warnings = args.game_user / "warnings.log"
    try:
        warnings_offset = warnings.stat().st_size
    except OSError:
        warnings_offset = 0
    session_started = False
    state = {
        "schema": "coh2-human-manual-replay-capture-v1",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "game_pid": args.pid,
        "game_process_created_unix": args.started_unix,
        "playback_directory": str(args.playback),
        "status": "armed_waiting_for_new_match",
        "source_read_only": True,
        "no_game_input_or_training": True,
        "replays": [],
        "replay_playback_verified": False,
        "existing_replays_excluded": len(baseline),
    }
    write_json(args.out / "status.json", state)
    seen: set[tuple[str, int, int]] = set()
    unchanged: dict[str, tuple[int, int, float]] = {}
    process_gone_at: float | None = None
    while True:
        now = time.time()
        identity = process_identity(args.pid)
        still_running = identity is not None and abs(identity[0] - args.started_unix) <= 2 and identity[1]
        if not still_running and process_gone_at is None:
            process_gone_at = now
        try:
            current_length = warnings.stat().st_size
            if current_length < warnings_offset:
                warnings_offset = 0
            if current_length > warnings_offset:
                with warnings.open("rb") as stream:
                    stream.seek(warnings_offset)
                    added = stream.read(current_length - warnings_offset)
                warnings_offset = current_length
                if not session_started and b"GAME -- Recording game" in added:
                    session_started = True
                    state["status"] = "match_recording"
                    state["match_recording_seen_utc"] = datetime.now(timezone.utc).isoformat()
                    shutil.copy2(warnings, args.out / "warnings_at_match_start.log")
                if session_started and b"MOD -- Game Over at frame" in added:
                    state["game_over_seen_utc"] = datetime.now(timezone.utc).isoformat()
        except OSError as exc:
            state["last_warning_log_error"] = str(exc)
        if not session_started:
            state["heartbeat_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(args.out / "status.json", state)
            if (args.out / "STOP").exists():
                state["status"] = "stopped_by_operator"
                break
            if process_gone_at is not None and now - process_gone_at > 35:
                state["status"] = "game_exited_before_next_match"
                break
            time.sleep(3)
            continue
        for source in args.playback.glob("*.rec"):
            try:
                info = source.stat()
            except OSError:
                continue
            if info.st_size <= 0 or info.st_mtime < args.started_unix - 5:
                continue
            key = str(source)
            signature = (key, info.st_size, info.st_mtime_ns)
            if baseline.get(key) == (info.st_size, info.st_mtime_ns):
                continue
            if signature in seen:
                continue
            prior = unchanged.get(key)
            if prior is None or prior[:2] != (info.st_size, info.st_mtime_ns):
                unchanged[key] = (info.st_size, info.st_mtime_ns, now)
                continue
            if now - prior[2] < 15:
                continue
            try:
                artifact = copy_stable(source, replays)
            except (OSError, RuntimeError) as exc:
                state["last_copy_error"] = str(exc)
                continue
            seen.add(signature)
            state["replays"].append(artifact)
            state["last_copy_error"] = None
            state["status"] = "saved_replay_captured" if artifact["kind"] == "player_saved_replay_unverified" else "temporary_replay_captured"
            write_json(args.out / "status.json", state)
        state["heartbeat_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.out / "status.json", state)
        if any(item["kind"] == "player_saved_replay_unverified" for item in state["replays"]):
            break
        if (args.out / "STOP").exists():
            state["status"] = "stopped_by_operator"
            break
        if process_gone_at is not None and now - process_gone_at > 35:
            state["status"] = "game_exited"
            break
        time.sleep(3)
    for name in ("warnings.log", "loading.log"):
        source = args.game_user / name
        if source.is_file():
            target = args.out / name
            shutil.copy2(source, target)
            state.setdefault("logs", []).append({"path": str(target), "sha256": sha256(target)})
    state["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(args.out / "status.json", state)


if __name__ == "__main__":
    main()
