"""Single-lane Standard-AI demonstration collection and asynchronous LTC updates."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from .corpus import WINDOWS_BUSY, digest, replace_when_ready, save_json
from ..collection_storage_policy_v20261026 import DATA
from ..collection_resource_gate_v20261028 import resource_gate


WORKSPACE = Path(__file__).resolve().parents[2]
MODULES = dict(capture="combat_rebuild.lnn.live_capture", features="combat_rebuild.lnn.live_features",
               train="combat_rebuild.lnn.incremental")


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def running_worker(module, root, episode):
    for p in psutil.process_iter(["name", "cmdline"]):
        if (p.info["name"] or "").lower() != "python.exe":
            continue
        argv = p.info["cmdline"] or []
        if module not in argv or "--run-dir" not in argv or "--episode" not in argv:
            continue
        try:
            same_run = (Path(p.cwd()) / argv[argv.index("--run-dir")+1]).resolve() == root
            if same_run and int(argv[argv.index("--episode")+1]) == episode:
                return p
        except (IndexError, ValueError, psutil.Error):
            continue
    return None


def supervise(root, baseline, games, device):
    import msvcrt
    root, baseline = root.resolve(), baseline.resolve()
    if games < 1 or games > 999:
        raise ValueError("Pilot requires 1 to 999 games")
    root.mkdir(parents=True, exist_ok=True)
    with (root/"coordinator.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        state = dict(phase="starting", pid=os.getpid(), started_at=time.time(), games_requested=games,
                     max_simultaneous_games=1, baseline=str(baseline), stop_at_boundary=str(root/"STOP_AFTER_CURRENT"))
        jobs, limit = {}, games
        latest_digest = None

        def completed(stage, episode):
            if stage == "capture":
                return read(root/f"capture_{episode:03d}.json").get("success") is True
            if stage == "features":
                return (root/f"game_{episode:03d}/source.json").is_file()
            directory = root/(f"update_{episode:03d}" if episode else "warmup")
            return (directory/"result.json").is_file()

        def worker(stage, episode):
            if completed(stage, episode):
                return
            key = (stage, episode)
            if key not in jobs:
                module = MODULES[stage]
                process = running_worker(module, root, episode)
                if process is None:
                    if completed(stage, episode):
                        return
                    name = f"{stage}_{episode:03d}"
                    args = [sys.executable, "-X", "utf8", "-B", "-u", "-m", module,
                            "--run-dir", str(root), "--episode", str(episode)]
                    if stage == "train":
                        args += ["--baseline", str(baseline), "--device", device]
                    # A completed capture cannot be reopened into its old private instance.
                    if stage=="capture" and (root/f"capture_{episode:03d}.json").exists():
                        saved = read(root/f"capture_{episode:03d}.json")
                        if saved.get("success") is True:
                            return
                        raise RuntimeError(f"Capture worker exited before closure: {saved}")
                    with (root/f"{name}.stdout.log").open("ab") as out, (root/f"{name}.stderr.log").open("ab") as err:
                        child = subprocess.Popen(args, cwd=WORKSPACE, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                                 creationflags=subprocess.CREATE_NO_WINDOW)
                    process = psutil.Process(child.pid)
                jobs[key] = process
            if not jobs[key].is_running() and not completed(stage, episode):
                raise RuntimeError(f"{stage} worker for episode {episode} exited without a completed receipt")

        def publish(directory, receipt):
            nonlocal latest_digest
            expected = receipt["checkpoint_sha256"]
            if expected == latest_digest:
                return
            temp = root / "latest.pending"
            shutil.copyfile(directory/"checkpoint.pt", temp)
            if digest(temp) != expected:
                raise ValueError("Checkpoint publication checksum differs")
            try:
                replace_when_ready(temp, root/"latest.pt")
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in WINDOWS_BUSY:
                    raise
                # The immutable checkpoint is committed. Publish it once the reader releases the alias.
                return
            latest_digest = expected
            state.update(latest_checkpoint=str(root/"latest.pt"), latest_sha256=expected,
                         latest_immutable_checkpoint=str(directory/"checkpoint.pt"))

        try:
            while True:
                captures = [read(root/f"capture_{i:03d}.json") for i in range(1, games+1)]
                if (root/"STOP_AFTER_CURRENT").exists() or (DATA/"diagnostics"/root.name/"STOP_AFTER_CURRENT").exists():
                    started = [i for i,c in enumerate(captures, 1) if c] + [i for s,i in jobs if s == "capture"]
                    limit = min(limit, max(started, default=0))
                warmup = read(root/"warmup/result.json")
                if not warmup:
                    worker("train", 0)
                receipts = [read(root/f"update_{i:03d}/result.json") for i in range(1, limit+1)]
                committed = 0
                for receipt in receipts:
                    if not receipt:
                        break
                    committed += 1
                if committed:
                    publish(root/f"update_{committed:03d}", receipts[committed-1])
                elif warmup:
                    publish(root/"warmup", warmup)
                counts = dict(closed_games=0, labelled_games=0, trained_new_games=committed,
                              trained_fresh_actions=sum(r.get("fresh_actions", 0) for r in receipts),
                              historical_actions=sum(r.get("historical_actions", 0) for r in [warmup, *receipts]),
                              pilot_optimizer_steps=sum(r.get("update_steps", 0) for r in [warmup, *receipts]))
                detail = []
                for i in range(1, limit+1):
                    c = captures[i-1]
                    source = read(root/f"game_{i:03d}/source.json")
                    update = receipts[i-1]
                    if c.get("phase") == "failed":
                        raise RuntimeError(f"Capture {i} failed: {c.get('failure')}")
                    if not c:
                        # Permit one following match while the prior replay is being trained.
                        if i > committed+2 or (i>1 and not captures[i-2].get("success")):
                            break
                        gate = resource_gate(shutil.disk_usage(DATA).free, psutil.virtual_memory().available, 0)
                        if not gate["can_launch"]:
                            state["resource_wait"] = gate
                            break
                        state.pop("resource_wait", None)
                        worker("capture", i)
                        detail.append(dict(episode=i, capture="starting"))
                        break
                    raw = Path(c["raw"])
                    cp = read(raw/"COLLECTION_PROGRESS.json")
                    fp = read(root/f"game_{i:03d}/progress.json")
                    if not c.get("success"):
                        worker("capture", i)
                    else:
                        counts["closed_games"] += 1
                    if not source and (raw/"JOURNAL_START_V94.json").is_file():
                        worker("features", i)
                    if source:
                        counts["labelled_games"] += 1
                        if not update and i == committed+1 and warmup:
                            worker("train", i)
                    detail.append(dict(episode=i, capture="closed" if c.get("success") else cp.get("phase", "starting"),
                                       captured_observations=cp.get("journal_records", 0),
                                       projected_observations=fp.get("frames", 0),
                                       labels=source.get("used_unique_actions"), training_steps=update.get("update_steps")))
                newest = receipts[committed-1] if committed else warmup
                done = bool(newest) and committed == limit and latest_digest == newest["checkpoint_sha256"]
                state.update(counts, phase="finished" if done else "running", effective_limit=limit,
                             episodes=detail, updated_at=time.time())
                try:
                    save_json(root/"STATUS.json", state)
                except PermissionError as exc:
                    if getattr(exc, "winerror", None) not in WINDOWS_BUSY:
                        raise
                    # An advisory status reader must not terminate collection or model updates.
                    time.sleep(1)
                    continue
                if done:
                    return
                time.sleep(3)
        except BaseException as exc:
            state.update(phase="failed", error=f"{type(exc).__name__}: {exc}", updated_at=time.time())
            save_json(root/"STATUS.json", state)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--games", required=True, type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    supervise(args.run_dir, args.baseline, args.games, args.device)
