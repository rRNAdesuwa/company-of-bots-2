"""Preserve the closed native replay before the next bootstrap or stage cleanup."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time


def playback_directory() -> Path:
    import ctypes
    documents = ctypes.create_unicode_buffer(32768)
    # CSIDL_PERSONAL includes redirected Windows Documents folders.
    if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, documents) != 0 or not documents.value:
        raise OSError("Cannot locate the Windows Documents folder")
    return Path(documents.value) / "My Games" / "Company of Heroes 2" / "playback"


def _publish(folder: Path, stem: str, data: bytes, digest: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(1000):
        name = stem if index == 0 else f"{stem}_{index:03d}"
        target = folder / (name + ".rec")
        try:
            stream = target.open("xb")
        except FileExistsError:
            continue
        try:
            with stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise OSError(f"Replay copy differs: {target}")
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target
    raise FileExistsError(f"Too many copies of {stem} in {folder}")


def archive_replay(user: Path, output: Path, *, faction: str, started: float,
                   winner: int | None, tickers, own_team: int = 1,
                   export: bool = False, timeout: float = 3.0) -> dict:
    """One-based teams. Only ever read this session's temp.rec, never a retail fallback."""
    if faction not in ("soviet", "german") or own_team not in (1, 2) or winner not in (1, 2, None):
        raise ValueError("Invalid duel")
    source = user / "playback" / "temp.rec"
    deadline = time.monotonic() + timeout
    while True:
        try:
            before = source.stat()
            if not before.st_size or before.st_mtime < started - 1:
                raise OSError("empty or stale temp.rec")
            data = source.read_bytes()
            time.sleep(0.15)
            after = source.stat()
            if (before.st_mtime_ns == after.st_mtime_ns and
                    before.st_size == len(data) == after.st_size):
                break
            raise OSError("temp.rec still changing")
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise OSError(f"Could not archive {source}: {exc}") from exc
            time.sleep(0.1)
    result = "interrupted" if winner is None else "win" if winner == own_team else "loss"
    vp = list(tickers or ()) + [None, None]
    scores = "-".join(str(int(vp[i])) if vp[i] is not None else "NA"
                      for i in (own_team - 1, 2 - own_team))
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(started))
    stem = f"{stamp}_{faction}_{result}_VP{scores}"
    digest = hashlib.sha256(data).hexdigest()
    target = _publish(output, stem, data, digest)
    receipt = dict(path=str(target), bytes=len(data), sha256=digest, result=result)
    if export and winner is not None:
        try:
            receipt["export"] = str(_publish(playback_directory(), target.stem, data, digest))
        except OSError as exc:
            receipt["export_error"] = str(exc)
            print(f"[REPLAY] Documents export failed: {exc}", flush=True)
    print(f"[REPLAY] {target} bytes={len(data)} sha256={digest}", flush=True)
    return receipt
