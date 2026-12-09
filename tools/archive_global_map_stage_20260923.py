"""Freeze the global-map live experiments, including failed attempts, by SHA.

This is an experiment-specific inventory. It never changes source runs and does
not treat a replay file as proof that playback was tested.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import archive_coh2_live as archive

WS = Path(__file__).resolve().parents[1]
REPO = WS / "moved/C/Users/rRNA/Documents/ChatGPT/Promoter"
RUNTIME = Path("D:/data/coh2training/runtime")
OUT = WS / "archives/coh2_online/online_global_map_20260923"
RUNS = (
    "map_readiness_diagnostic_20260923_1733",
    "map_global_owner_live_20260923",
    "map_global_owner_castcheck_20260923",
    "map_global_owner_v2_live_20260923",
    "map_global_owner_v2_sampled_live_20260923",
    "map_global_owner_v2_train_game_20260923",
    "map_global_owner_v2_ppo1_validation_20260923",
    "map_global_owner_v2_ppo1_validation_b_20260923",
)
SOURCES = (
    "src/promoter_coh2/bound_policy.py",
    "src/promoter_coh2/full_policy_inference.py",
    "src/promoter_coh2/live_command_readiness.py",
    "src/promoter_coh2/scar_channel.py",
    "src/promoter_coh2/online_learner.py",
    "tools/run_full_policy_live.py",
    "tools/upgrade_map_readiness_checkpoint.py",
    "tools/update_online_policy.py",
    "tools/verify_release_sources.py",
    "game_overlay/CoH2/Data/scar/promoter_capability_command_bridge.scar",
    "game_overlay/CoH2/Data/scar/promoter_full_action_extension.scar",
)


def plan():
    records, runs, model_paths = [], [], {}
    processes = archive.active_live_processes()
    for name in RUNS:
        root = archive.safe_chain(RUNTIME / name / "worker_00")
        if archive.root_is_active(root, processes):
            raise archive.ArchiveError(f"live run must finish before archive: {root}")
        report = archive.read_json(root / "report.json")
        if not report.get("shutdown", {}).get("process_exited"):
            raise archive.ArchiveError(f"run cleanup not proved: {root}")
        replay_paths = []
        for source in sorted(root.rglob("*")):
            if source.is_dir():
                if archive.is_reparse(source):
                    raise archive.ArchiveError(f"reparse directory in run: {source}")
                continue
            if not source.is_file():
                continue
            relative = source.relative_to(root).as_posix()
            records.append(archive.file_record(source, f"runs/{name}/{relative}", "run_evidence"))
            if source.suffix == ".rec":
                replay_paths.append(f"runs/{name}/{relative}")
        checkpoint = archive.safe_chain(Path(report["checkpoint"]))
        digest, _ = archive.stable_hash(checkpoint)
        if digest != report["checkpoint_sha256"]:
            raise archive.ArchiveError(f"run checkpoint SHA mismatch: {name}")
        model_paths[digest] = checkpoint
        terminal = report.get("terminal") or {}
        runs.append({"name": name, "report_ok": report.get("ok"),
                     "failure": report.get("failure"),
                     "terminal_reason": terminal.get("terminal_reason"),
                     "winner_team": terminal.get("winner_team"),
                     "team_tickers": terminal.get("team_tickers"),
                     "checkpoint_sha256": digest,
                     "replays": replay_paths,
                     "replay_playback_verified": False})
    ppo = RUNTIME / "map_global_owner_v2_ppo1_reset_20260923"
    for name in ("policy.pt", "critic.pt", "update_report.json"):
        source = archive.safe_chain(ppo / name)
        records.append(archive.file_record(source, f"training/ppo1/{name}", "training_artifact"))
    updated = archive.read_json(ppo / "update_report.json")
    if updated.get("status") != "updated" or updated.get("device") != "cuda":
        raise archive.ArchiveError("CUDA PPO update is not proved")
    for digest, source in sorted(model_paths.items()):
        records.append(archive.file_record(source, f"models/{digest}.pt", "executed_checkpoint"))
    for relative in SOURCES:
        records.append(archive.file_record(REPO / relative, f"source/{relative}", "source_snapshot"))
    records.append(archive.file_record(
        WS / "tools/archive_global_map_stage_20260923.py",
        "source/archive_global_map_stage_20260923.py", "archive_recipe"))
    records.append(archive.file_record(
        WS / "docs/COH2_GLOBAL_MAP_COMMAND_READINESS_2026-09-23.md",
        "evidence/COH2_GLOBAL_MAP_COMMAND_READINESS_2026-09-23.md", "experiment_report"))
    records.append(archive.file_record(
        RUNTIME / "online_manual_20260923_141622_528b96b8/iteration_00/training_config.json",
        "training/training_config.json", "frozen_training_config"))
    manifest = {"schema": "coh2-global-map-fixed-evidence-v1",
                "runs": runs, "files": records,
                "replay_playback_verified": False,
                "note": "Completeness is file retention, not victory or successful replay playback."}
    return manifest


def verify(out):
    manifest = archive.read_json(out / "manifest.json")
    if manifest.get("schema") != "coh2-global-map-fixed-evidence-v1":
        raise archive.ArchiveError("wrong global-map archive schema")
    for record in manifest["files"]:
        if not archive.check_existing(out, record):
            raise archive.ArchiveError("missing archived file: " + record["destination"])
    return {"ok": True, "runs": len(manifest["runs"]),
            "files": len(manifest["files"]),
            "replays": sum(len(run["replays"]) for run in manifest["runs"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = archive.safe_chain(args.out)
    if args.verify:
        result = verify(out)
    else:
        manifest = plan()
        result = {"runs": len(manifest["runs"]), "files": len(manifest["files"]),
                  "replays": sum(len(run["replays"]) for run in manifest["runs"]),
                  "bytes": sum(record["size_bytes"] for record in manifest["files"])}
        if args.copy:
            if out.exists() and any(out.iterdir()):
                raise archive.ArchiveError(f"nonempty destination; refusing overwrite: {out}")
            for record in manifest["files"]:
                archive.copy_verified(record, out)
            archive.write_new_verified(out / "manifest.json", archive.json_bytes(manifest))
            result = verify(out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
