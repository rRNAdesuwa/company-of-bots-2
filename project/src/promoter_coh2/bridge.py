from __future__ import annotations

import json
import os
from pathlib import Path

ALLOWED = {"noop", "move", "attack", "attack_move", "capture", "retreat", "build", "ability"}


def emit_command(path: Path, command: dict) -> Path:
    action = command.get("action")
    if action not in ALLOWED:
        raise ValueError(f"Action is not allowed: {action!r}")
    clean = {"version": 1, "action": action, "actor_ids": list(command.get("actor_ids", [])),
             "target": command.get("target"), "goal": command.get("goal"), "parameters": command.get("parameters", {})}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(clean, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)
    return path
