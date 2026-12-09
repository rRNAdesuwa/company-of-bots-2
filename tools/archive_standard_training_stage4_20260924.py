"""Freeze tech-chain curriculum, failed diagnostics, models and original replays."""
from pathlib import Path
import argparse
import json

import archive_coh2_live as archive

WS = Path(__file__).resolve().parents[1]
REPO = WS / "moved/C/Users/rRNA/Documents/ChatGPT/Promoter"
RUNTIME = Path("D:/data/coh2training/runtime")
OUT = WS / "archives/coh2_online/online_global_map_20260923/addenda/tech_chain_stage4"
ROOTS = (
    "tech_chain_mask_validation_20260923",
    "tech_chain_rollout_20260923",
    "tech_argument_curriculum_20260923",
    "tech_argument_live_validation_20260923",
    "tech_timing_curriculum_20260923",
    "tech_scalar_v3_migration_20260924",
    "tech_context_v3_curriculum_20260924",
    "tech_context_v3_live_20260924",
    "tech_v3_rollout_20260924",
    "tech_v3_tactical_ppo_20260924",
    "tech_v3_tactical_validation_20260924",
    "tech_v3_paired_baseline_20260924",
)
SOURCES = (
    "src/promoter_coh2/bound_policy.py",
    "src/promoter_coh2/full_policy_inference.py",
    "src/promoter_coh2/live_command_readiness.py",
    "src/promoter_coh2/online_learner.py",
    "tools/run_full_policy_live.py",
    "tools/run_online_training.py",
    "tools/update_online_policy.py",
    "tools/train_tech_argument_module.py",
    "tools/train_tech_timing_module.py",
    "tools/train_tech_context_module.py",
    "tools/upgrade_tech_scalar_checkpoint.py",
    "tests/test_map_command_readiness.py",
)
RGD = (
    "motorpool_mp.rgd", "tank_depot_mp.rgd",
)
RGD_ROOT = (WS / "coh2_ai_lab/data/sga_extracted_attrib/AttribArchive/attrib/ebps/races/soviet"
            / "buildings/base_building")


def plan():
    records, games, models = [], [], {}
    processes = archive.active_live_processes()
    for name in ROOTS:
        root = archive.safe_chain(RUNTIME / name)
        if not root.is_dir() or archive.root_is_active(root, processes):
            raise archive.ArchiveError(f"missing or active evidence root: {root}")
        for path in sorted(root.rglob("report.json")):
            report = archive.read_json(path)
            if report.get("schema") == "typed-policy-human-vs-standard-ai-v1":
                if not report.get("shutdown", {}).get("process_exited"):
                    raise archive.ArchiveError(f"unfinished live game: {path}")
                checkpoint = archive.safe_chain(Path(report["checkpoint"]))
                digest, _ = archive.stable_hash(checkpoint)
                if digest != report.get("checkpoint_sha256"):
                    raise archive.ArchiveError(f"checkpoint SHA mismatch: {path}")
                models[digest] = checkpoint
                terminal = report.get("terminal") or {}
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
    for name in RGD:
        records.append(archive.file_record(RGD_ROOT / name, f"installed_rgd/{name}", "tech_prerequisite_source"))
    records.append(archive.file_record(Path(__file__),
                                      "source/archive_standard_training_stage4_20260924.py", "archive_recipe"))
    records.append(archive.file_record(WS / "docs/COH2_STABLE_STANDARD_TRAINING_2026-09-23.md",
                                      "evidence/COH2_STABLE_STANDARD_TRAINING_2026-09-23.md", "experiment_report"))
    return {"schema": "coh2-tech-chain-stage4-fixed-v1", "games": games,
            "files": records, "replay_playback_verified": False,
            "note": "Failed or incomplete games are retained and never counted as natural-terminal wins."}


def verify(out):
    manifest = archive.read_json(out / "manifest.json")
    if manifest.get("schema") != "coh2-tech-chain-stage4-fixed-v1":
        raise archive.ArchiveError("wrong archive schema")
    for record in manifest["files"]:
        if not archive.check_existing(out, record):
            raise archive.ArchiveError("missing archived file: " + record["destination"])
    return {"ok": True, "games": len(manifest["games"]),
            "natural_games": sum(g["terminal_reason"] == "natural" for g in manifest["games"]),
            "files": len(manifest["files"]),
            "replays": sum(len(game["replays"]) for game in manifest["games"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify(OUT)
    else:
        manifest = plan()
        result = {"games": len(manifest["games"]), "files": len(manifest["files"]),
                  "bytes": sum(record["size_bytes"] for record in manifest["files"])}
        if args.copy:
            if OUT.exists() and any(OUT.iterdir()):
                raise archive.ArchiveError(f"nonempty destination; refusing overwrite: {OUT}")
            for record in manifest["files"]:
                archive.copy_verified(record, OUT)
            archive.write_new_verified(OUT / "manifest.json", archive.json_bytes(manifest))
            result = verify(OUT)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
