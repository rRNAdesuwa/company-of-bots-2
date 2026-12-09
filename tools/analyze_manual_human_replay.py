"""Decode human COH2 orders; refuse ambiguous owner mapping in model replays.

All counts are decoded orders, never inferred kills, ownership, or unit spawns.
Model-bridge orders may be absent from native replays, so comparing their replay
streams requires both sides to have independently resolved owner buckets.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "moved/C/Users/rRNA/Documents/ChatGPT/Promoter"
sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "tools")]

from ai_command_probe import probe_replay  # noqa: E402
from promoter_coh2.replay_decoder import decode_replay  # noqa: E402

OPCODES = (
    "SCMD_Move", "SCMD_Stop", "SCMD_Attack", "SCMD_AttackMove", "SCMD_Capture",
    "SCMD_Retreat", "SCMD_Ability", "SCMD_Load", "SCMD_Unload",
    "SCMD_ReinforceUnit", "CMD_BuildSquad", "PCMD_ConstructStructure",
    "CMD_Upgrade", "PCMD_SetCommander",
)


def inspect(path: Path) -> dict:
    probe = probe_replay(path, header_samples=0, dump_commands=0)
    replay = decode_replay(path)
    human_rows = [row for row in probe["mapping"]["rows"]
                  if row["controller_flag"] == 1 and row["faction"] == "soviet"]
    if len(human_rows) != 1 or human_rows[0]["bucket_id"] is None:
        raise ValueError(f"ambiguous Soviet human command owner: {path}")
    bucket = human_rows[0]["bucket_id"]
    commands = [command for command in replay.commands if command.player_id == bucket]
    stages = {}
    for name, low, high in (
        ("first_180s", 0, 180 * 8),
        ("first_600s", 0, 600 * 8),
        ("middle_600s", 600 * 8, 1200 * 8),
        ("after_1200s", 1200 * 8, replay.duration + 1),
        ("full", 0, replay.duration + 1),
    ):
        rows = [command for command in commands if low <= command.tick < high]
        counts = Counter(command.cmd_type_name for command in rows)
        stages[name] = {"commands": len(rows), "opcodes": dict(counts),
                        "tracked": {opcode: counts[opcode] for opcode in OPCODES}}
    first_tick = {}
    for opcode in OPCODES:
        matches = [command.tick for command in commands if command.cmd_type_name == opcode]
        first_tick[opcode] = min(matches) if matches else None
    queue = [{"time_seconds": round(command.tick / 8, 3),
              "opcode": command.cmd_type_name,
              "pbgid": command.entity_id,
              "producer_or_player_subject": command.subject_id}
             for command in commands if command.cmd_type_name in
             ("CMD_BuildSquad", "PCMD_ConstructStructure", "CMD_Upgrade", "PCMD_SetCommander")]
    return {
        "path": str(path), "sha256": probe["sha256"],
        "map": replay.map_info.file, "duration_seconds": replay.duration_seconds,
        "duration_ticks": replay.duration, "human_bucket": bucket,
        "human_commands": len(commands), "first_human_command_tick": commands[0].tick if commands else None,
        "roles": [{key: row.get(key) for key in
                   ("name", "faction", "controller_flag", "bucket_id", "binding")}
                  for row in probe["mapping"]["rows"]],
        "guards_accepted": probe["guards"]["accepted"],
        "stages": stages, "first_tick_by_opcode": first_tick,
        "production_and_tech_orders": queue,
    }


def aggregate(games: list[dict]) -> dict:
    aggregate_counts = Counter()
    aggregate_early = Counter()
    for game in games:
        aggregate_counts.update(game["stages"]["full"]["opcodes"])
        aggregate_early.update(game["stages"]["first_600s"]["opcodes"])
    total_minutes = sum(game["duration_seconds"] for game in games) / 60
    return {
        "games": len(games),
        "maps": dict(Counter(game["map"] for game in games)),
        "median_duration_seconds": statistics.median(game["duration_seconds"] for game in games),
        "total_minutes": total_minutes,
        "human_orders": sum(game["human_commands"] for game in games),
        "opcodes": dict(aggregate_counts),
        "first_600s_opcodes": dict(aggregate_early),
        "opcodes_per_game_minute": {
            opcode: round(aggregate_counts[opcode] / total_minutes, 4)
            for opcode in OPCODES
        },
        "first_time_seconds_median": {
            opcode: (round(statistics.median(values) / 8, 3) if values else None)
            for opcode in OPCODES
            for values in [[game["first_tick_by_opcode"][opcode] for game in games
                            if game["first_tick_by_opcode"][opcode] is not None]]
        },
        "production_pbgid_counts": dict(Counter(str(item["pbgid"])
                                         for game in games
                                         for item in game["production_and_tech_orders"]
                                         if item["opcode"] == "CMD_BuildSquad")),
        "construct_pbgid_counts": dict(Counter(str(item["pbgid"])
                                        for game in games
                                        for item in game["production_and_tech_orders"]
                                        if item["opcode"] == "PCMD_ConstructStructure")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-replay", type=Path, required=True)
    parser.add_argument("--model-window", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    human = inspect(args.human_replay)
    if args.model_window is None:
        result = {
            "schema": "coh2-manual-human-replay-orders-v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "replay_only": True,
            "gradient_eligible": False,
            "human": human,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.exists():
            raise FileExistsError(args.out)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"human_commands": human["human_commands"]}))
        return
    model_paths = sorted(args.model_window.glob("seed_*/run_*/episode_0001/terminal.rec"))
    if len(model_paths) != 16:
        raise ValueError(f"expected 16 frozen-window model replays, got {len(model_paths)}")
    models = [inspect(path) for path in model_paths]
    for model in models:
        unresolved = [row for row in model["roles"] if row["bucket_id"] is None]
        if unresolved:
            raise ValueError(
                f"ambiguous model replay owner mapping: {model['path']}; "
                "use model_actions.jsonl for model-issued commands instead"
            )
    result = {
        "schema": "coh2-manual-human-replay-comparison-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "replay_only": True,
        "model_window": str(args.model_window),
        "noncausal_comparison": "Map, AI difficulty, time, and agents differ; rates are descriptive, not treatment effects.",
        "human": human,
        "model_aggregate": aggregate(models),
        "model_games": models,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"human_commands": human["human_commands"],
                      "model_games": len(models), "model_orders": result["model_aggregate"]["human_orders"]}))


if __name__ == "__main__":
    main()
