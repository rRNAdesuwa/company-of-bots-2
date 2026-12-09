"""Copy the completed Standard-AI training stage to an immutable SHA-verified archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import archive_coh2_live as archive

WS = Path(__file__).resolve().parents[1]
REPO = WS / "moved/C/Users/rRNA/Documents/ChatGPT/Promoter"
RUNTIME = Path("D:/data/coh2training/runtime")
OUT = WS / "archives/coh2_online/online_global_map_20260923/addenda/standard_training_stage2"
ROOTS = (
    "map_global_target_train_20260923",
    "map_global_target_ppo2_20260923",
    "map_global_target_ppo2_validation_20260923",
    "map_global_reward_train_20260923",
    "map_global_reward_train_b_20260923",
    "global_reward_config_20260923",
    "global_reward_managed_20260923_01",
    "global_reward_ppo3_validation_20260923",
    "native_placement_diagnostic_20260923",
    "builder_protection_validation_20260923",
)
SOURCES = (
    "src/promoter_coh2/action_targets.py",
    "src/promoter_coh2/full_policy_inference.py",
    "src/promoter_coh2/online_learner.py",
    "src/promoter_coh2/online_reward.py",
    "src/promoter_coh2/online_training_config.py",
    "tools/run_full_policy_live.py",
    "tools/run_online_training.py",
    "tools/update_online_policy.py",
    "coh2_train/online_dashboard.py",
)


def plan():
    records, games, models = [], [], {}
    processes = archive.active_live_processes()
    for name in ROOTS:
        root = archive.safe_chain(RUNTIME / name)
        if not root.is_dir():
            raise archive.ArchiveError(f"missing evidence root: {root}")
        if archive.root_is_active(root, processes):
            raise archive.ArchiveError(f"root still active: {root}")
        reports = sorted(root.rglob("report.json"))
        for path in reports:
            report = archive.read_json(path)
            if not report.get("shutdown", {}).get("process_exited") or not report.get("terminal"):
                raise archive.ArchiveError(f"live game not naturally finalized and cleaned: {path}")
            checkpoint = archive.safe_chain(Path(report["checkpoint"]))
            digest, _ = archive.stable_hash(checkpoint)
            if digest != report.get("checkpoint_sha256"):
                raise archive.ArchiveError(f"checkpoint SHA mismatch: {path}")
            models[digest] = checkpoint
            terminal = report["terminal"]
            games.append({"source_report": str(path), "ok": report.get("ok"),
                          "failure": report.get("failure"),
                          "terminal_reason": terminal.get("terminal_reason"),
                          "team_tickers": terminal.get("team_tickers"),
                          "winner_team": terminal.get("winner_team"),
                          "checkpoint_sha256": digest,
                          "replays": [f"roots/{name}/{p.relative_to(root).as_posix()}"
                                      for p in sorted(path.parent.rglob("*.rec"))]})
        for source in sorted(root.rglob("*")):
            if source.is_dir():
                if archive.is_reparse(source):
                    raise archive.ArchiveError(f"reparse directory: {source}")
            elif source.is_file():
                records.append(archive.file_record(source,
                    f"roots/{name}/{source.relative_to(root).as_posix()}", "original_evidence"))
    for digest, source in sorted(models.items()):
        records.append(archive.file_record(source, f"models/{digest}.pt", "executed_checkpoint"))
    for relative in SOURCES:
        records.append(archive.file_record(REPO / relative, f"source/{relative}", "source_snapshot"))
    records.append(archive.file_record(WS / "tools/archive_standard_training_stage_20260923.py",
                                      "source/archive_standard_training_stage_20260923.py", "archive_recipe"))
    records.append(archive.file_record(WS / "docs/COH2_STABLE_STANDARD_TRAINING_2026-09-23.md",
                                      "evidence/COH2_STABLE_STANDARD_TRAINING_2026-09-23.md", "experiment_report"))
    return {"schema": "coh2-standard-training-stage2-fixed-v1", "games": games,
            "files": records, "replay_playback_verified": False,
            "note": "ACK and replay retention do not prove command effect, playback, or stable victory."}


def verify(out):
    manifest = archive.read_json(out / "manifest.json")
    if manifest.get("schema") != "coh2-standard-training-stage2-fixed-v1":
        raise archive.ArchiveError("wrong archive schema")
    for record in manifest["files"]:
        if not archive.check_existing(out, record):
            raise archive.ArchiveError("missing archived file: " + record["destination"])
    return {"ok": True, "games": len(manifest["games"]),
            "files": len(manifest["files"]),
            "replays": sum(len(game["replays"]) for game in manifest["games"])}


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
        result = {"games": len(manifest["games"]), "files": len(manifest["files"]),
                  "replays": sum(len(game["replays"]) for game in manifest["games"]),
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
