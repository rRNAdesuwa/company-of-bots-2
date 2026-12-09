"""Run one new Standard versus Standard demonstration in a private game instance."""
import argparse
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

from .corpus import save_json


def capture(run_dir, episode):
    from .. import collection_storage_policy_v20261026 as policy
    run_dir = Path(run_dir).resolve()
    if not re.fullmatch(r"lnn_live_[0-9]{8}_[0-9]{2}", run_dir.name) or not 1 <= episode <= 999:
        raise ValueError("Choose a fresh LNN pilot name and an episode between 1 and 999")
    # The existing collector binds its private namespace when imported. This worker
    # is a separate process and uses the existing verified game adapter unchanged.
    policy.ROOT = policy.DATA / "diagnostics" / run_dir.name
    from ..collect_storage_v20261027 import previous
    from ..collect_base_epoch import collection
    if previous.ROOT != policy.ROOT or previous.runtime.ROOT != policy.ROOT:
        raise ValueError("Collector private path binding differs")
    lane = policy.ROOT / "lane_00"
    output = lane / f"episode_{episode:03d}"
    if output.exists():
        raise FileExistsError(str(output))
    if any((p / "STOP").exists() for p in (run_dir, lane, policy.ROOT, policy.DATA)):
        raise RuntimeError("Current capture stop requested")
    if any((p / "STOP_AFTER_CURRENT").exists() for p in (run_dir, lane, policy.ROOT)):
        raise RuntimeError("This pilot was stopped at its game boundary")
    native = collection.candidate(policy.READY, policy.READY_SHA)
    options = SimpleNamespace(output=lane, ready=policy.READY, ready_sha256=policy.READY_SHA,
                              lane=0, menu_refresh_game_seconds=.125, max_age_ticks=128)
    report_file = run_dir / f"capture_{episode:03d}.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    record = dict(episode=episode, raw=str(output), started=time.time(), phase="launching_game")
    save_json(report_file, record)
    report = collection.collect(options, episode, None, native)
    success = bool(report.get("raw_capture_closed") and report.get("natural_terminal")
                   and not report.get("failure") and all((report.get("cleanup") or {}).values()))
    record.update(phase="closed" if success else "failed", finished=time.time(), success=success,
                  failure=report.get("failure"), journal_records=report.get("journal_records"),
                  result=str(output / ("RAW_COLLECTION_RESULT.json" if success else "COLLECTION_RESULT.json")))
    save_json(report_file, record)
    print(json.dumps(record), flush=True)
    if not success:
        raise RuntimeError(report.get("failure") or "Unverified game closure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    args = parser.parse_args()
    capture(args.run_dir, args.episode)
