"""Freeze the four-game CUDA update and eight paired live validations."""
from pathlib import Path
import argparse
import json

import archive_coh2_live as archive
import archive_standard_training_stage_20260923 as stage

stage.ROOTS = (
    "global_reward_config_20260923_b",
    "global_reward_managed_20260923_02",
    "global_reward_ppo3b_validation_20260923",
    "map_global_ppo2_paired_validation_20260923",
)
# The managed run contains the exact source snapshot used by all twelve games.
# Current source has since changed and must not be mislabeled as their source.
stage.SOURCES = ()
OUT = stage.WS / "archives/coh2_online/online_global_map_20260923/addenda/standard_training_stage3"
SCHEMA = "coh2-standard-training-stage3-fixed-v1"


def plan():
    manifest = stage.plan()
    manifest["schema"] = SCHEMA
    manifest["files"].extend((
        archive.file_record(stage.RUNTIME / "global_reward_managed_20260923_02_request.json",
                            "training/request.json", "frozen_request"),
        archive.file_record(Path(__file__), "source/archive_standard_training_stage3_20260923.py",
                            "archive_recipe"),
    ))
    return manifest


def verify(out):
    manifest = archive.read_json(out / "manifest.json")
    if manifest.get("schema") != SCHEMA:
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
    args = parser.parse_args()
    if args.verify:
        result = verify(OUT)
    else:
        manifest = plan()
        result = {"games": len(manifest["games"]), "files": len(manifest["files"]),
                  "replays": sum(len(game["replays"]) for game in manifest["games"]),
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
