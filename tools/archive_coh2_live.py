"""Freeze CoH2 live evidence without changing sources. Default: read-only plan.

Archive completeness describes retained artifacts, never victory, replay playback,
or natural game completion. A failed/partial experiment can still be archived.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import uuid
from pathlib import Path, PurePosixPath


WS = Path(__file__).absolute().parents[1]
MIN_RESERVE = 12 * 1024**3
SKIP_DIRS = {"battle", "game", "bin", "checkpoint", "checkpoints", "cache",
             "__pycache__", ".git", "engine", "game_file_backup"}
EVIDENCE_SUFFIXES = {".json", ".jsonl", ".log", ".txt", ".md", ".lua", ".scar",
                     ".toml", ".ini", ".csv", ".png", ".jpg", ".jpeg", ".webp",
                     ".bmp", ".gif", ".tif", ".tiff", ".svg", ".html", ".pdf",
                     ".mp4", ".mkv", ".webm", ".avi", ".mov"}


class ArchiveError(RuntimeError):
    pass


def absolute(path):
    return Path(os.path.abspath(os.fspath(path)))


def is_reparse(path):
    info = Path(path).lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def safe_chain(path):
    """Do not resolve paths: resolving first would hide junctions/symlinks."""
    path = absolute(path)
    for part in reversed((path, *path.parents)):
        if os.path.lexists(part) and is_reparse(part):
            raise ArchiveError(f"reparse path refused: {part}")
    return path


def fingerprint(path):
    safe_chain(path)
    info = Path(path).stat()
    if not stat.S_ISREG(info.st_mode):
        raise ArchiveError(f"not a regular file: {path}")
    return {"size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "device": info.st_dev, "inode": info.st_ino}


def stable_hash(path):
    path = safe_chain(path)
    before = fingerprint(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = fingerprint(path)
    if before != after:
        raise ArchiveError(f"source changed while hashing: {path}")
    return digest.hexdigest(), before


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def read_json(path):
    safe_chain(path)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def destination(out, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise ArchiveError(f"unsafe archive relative path: {relative!r}")
    rel = PurePosixPath(relative)
    if rel.is_absolute() or not rel.parts or any(x in {"..", "."} for x in rel.parts):
        raise ArchiveError(f"unsafe archive relative path: {relative!r}")
    return safe_chain(absolute(out).joinpath(*rel.parts))


def stable_id(run):
    root = absolute(run["root"])
    identity = str(root).replace("\\", "/").casefold() + "\n" + str(run.get("report_path") or "").replace("\\", "/").casefold()
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(run.get("run_id") or root.name)).strip("_-")[:96] or "run"
    # The fixed prefix also avoids Windows reserved filenames.
    return "run_" + name + "_" + hashlib.sha256(identity.encode()).hexdigest()[:12]


def active_live_processes():
    try:
        import psutil
    except ImportError as exc:
        raise ArchiveError("psutil is required to rule out active live evaluations") from exc
    found = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            command = process.info.get("cmdline") or []
            joined = " ".join(command).casefold().replace("\\", "/")
            if any(marker in joined for marker in ("run_full_policy_live", "run_bound_policy_live", "model-live-smoke", "model_live_smoke", "--evaluate-model")):
                found.append({"pid": process.pid, "cmdline": command})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def root_is_active(root, processes):
    def identity(path, *, resolved=False):
        path = absolute(path)
        if resolved:
            # Identity comparison only: a live process may use a runtime junction.
            # Evidence traversal/copy still uses safe_chain and refuses reparse paths.
            path = path.resolve()
        return str(path).casefold().replace("\\", "/").rstrip("/")
    roots = {identity(root), identity(root, resolved=True)}
    for process in processes:
        for arg in process.get("cmdline", []):
            value = str(arg).casefold().replace("\\", "/").strip('"')
            # Accept --out=PATH as well as a separate path argument.
            value = value.split("=", 1)[-1] if value.startswith("--") and "=" in value else value
            values = {value.rstrip("/")}
            if Path(value).is_absolute():
                try:
                    values.add(identity(value, resolved=True))
                except (OSError, RuntimeError):
                    pass
            if any(value == root or value.startswith(root + "/") for root in roots for value in values):
                return True
    return False


def walk_evidence(root):
    root = safe_chain(root)
    files, skipped = [], []
    pending = [root]
    while pending:
        folder = safe_chain(pending.pop())
        for entry in sorted(os.scandir(folder), key=lambda e: e.name.casefold()):
            path = Path(entry.path)
            if is_reparse(path):
                skipped.append({"path": str(path), "reason": "reparse"})
            elif entry.is_dir(follow_symlinks=False):
                if entry.name.casefold() in SKIP_DIRS:
                    skipped.append({"path": str(path), "reason": "excluded_directory"})
                else:
                    pending.append(path)
            elif entry.is_file(follow_symlinks=False) and path.suffix.casefold() in EVIDENCE_SUFFIXES | {".rec"}:
                files.append(path)
    return sorted(files, key=lambda p: str(p).casefold()), skipped


def file_record(source, relative, role):
    source = safe_chain(source)
    digest, info = stable_hash(source)
    return {"source": str(source), "destination": relative, "sha256": digest,
            "size_bytes": info["size_bytes"], "source_stat": info, "role": role}


def resolve_checkpoint(run, checkpoints):
    expected = run.get("checkpoint_sha256")
    expected = expected.lower() if isinstance(expected, str) else expected
    result = {"expected_sha256": expected, "status": "missing", "candidate_rejections": []}
    if expected and not re.fullmatch(r"[0-9a-f]{64}", expected):
        result["reason"] = "invalid_expected_sha256"
        return result, None
    rows = checkpoints.get("checkpoint_candidates", [])
    if expected:
        paths = list(checkpoints.get("expected_sha_to_sources", {}).get(expected, []))
        paths += [r["path"] for r in sorted(rows, key=lambda r: not r.get("immutable_snapshot_hint", False)) if r.get("sha256", "").lower() == expected]
        if run.get("checkpoint_path"):
            paths.append(run["checkpoint_path"])
    else:
        # Without an expected digest only the explicitly associated source is eligible.
        paths = [run["checkpoint_path"]] if run.get("checkpoint_path") else []
    seen = set()
    for path in paths:
        key = str(absolute(path)).casefold()
        if key in seen:
            continue
        seen.add(key)
        try:
            record = file_record(path, "unused", "checkpoint")
            if expected and record["sha256"] != expected:
                result["candidate_rejections"].append({"path": str(path), "reason": "sha256_mismatch", "actual_sha256": record["sha256"]})
                continue
            record["destination"] = f"models/{record['sha256']}.pt"
            result.update(status="confirmed" if expected else "unverified", actual_sha256=record["sha256"],
                          path=f"../../{record['destination']}", source=record["source"])
            return result, record
        except (OSError, ArchiveError) as exc:
            result["candidate_rejections"].append({"path": str(path), "reason": str(exc)})
    result["reason"] = "no_matching_checkpoint" if expected else "no_associated_checkpoint"
    return result, None


def manifest_relative(run_id):
    return f"runs/{run_id}/manifest.json"


def check_existing(out, record):
    target = destination(out, record["destination"])
    if not os.path.lexists(target):
        return False
    digest, info = stable_hash(target)
    if digest != record["sha256"] or info["size_bytes"] != record["size_bytes"]:
        raise ArchiveError(f"archive conflict; existing evidence will not be overwritten: {target}")
    return True


def build_plan(inventory, checkpoints, out, *, processes=None):
    out = safe_chain(out)
    processes = active_live_processes() if processes is None else processes
    manifests, skipped = [], []
    for run in inventory.get("runs", []):
        root = absolute(run["root"])
        run_id = stable_id(run)
        if run.get("run_status") == "prepared_or_active" or root_is_active(root, processes):
            skipped.append({"run_id": run_id, "source_root": str(root), "reason": "prepared_or_active"})
            continue
        if run.get("archive_eligible") is False:
            skipped.append({"run_id": run_id, "source_root": str(root), "reason": "inventory_ineligible"})
            continue
        if out == root or root in out.parents:
            raise ArchiveError(f"archive output must not be inside source run: {root}")
        base = f"runs/{run_id}"
        manifest = {"schema": "coh2-live-evidence-manifest-v1", "run_id": run_id,
                    "inventory_run_id": run.get("run_id"), "source_root": str(root),
                    "original_report_path": run.get("report_path"), "report_schema": run.get("schema"),
                    "finished_at": run.get("finished_at"), "run_status": run.get("run_status"),
                    "experiment_kind": run.get("experiment_kind"), "failure": run.get("failure"),
                    "outcome_evidence": run.get("outcome_evidence"),
                    "terminal_tickers": run.get("terminal_tickers"), "files": [], "errors": [],
                    "replay_playback_verified": False}
        report_path = absolute(run["report_path"]) if run.get("report_path") else None
        if report_path:
            try:
                report_record = file_record(report_path, f"{base}/report.json", "report")
            except (OSError, ArchiveError) as exc:
                manifest["errors"].append({"source": str(report_path), "reason": str(exc)})
            else:
                inventory_sha = (run.get("report_identity") or {}).get("sha256")
                if inventory_sha and report_record["sha256"] != inventory_sha.lower():
                    raise ArchiveError(f"report changed since inventory; rediscover before archiving: {report_path}")
                manifest["files"].append(report_record)
        else:
            manifest["errors"].append({"reason": "missing_report_path"})
        try:
            if "evidence_paths" in run:
                sources, exclusions = [], []
                for selected in run["evidence_paths"]:
                    selected = safe_chain(selected)
                    selected.relative_to(root)  # Explicit evidence must belong to this run.
                    if selected.is_dir():
                        selected_files, selected_exclusions = walk_evidence(selected)
                        sources.extend(selected_files)
                        exclusions.extend(selected_exclusions)
                    elif selected.suffix.casefold() in EVIDENCE_SUFFIXES | {".rec"}:
                        sources.append(selected)
                sources = sorted(set(sources), key=lambda p: str(p).casefold())
            else:
                sources, exclusions = walk_evidence(root)
        except (OSError, ArchiveError, ValueError) as exc:
            sources, exclusions = [], []
            manifest["errors"].append({"source": str(root), "reason": str(exc)})
        manifest["excluded_paths"] = exclusions
        replay_sources = [p for p in sources if p.suffix.casefold() == ".rec"]
        replay_sources += [absolute(p) for p in run.get("replay_paths", [])]
        for source in sources:
            if source == report_path or source.suffix.casefold() == ".rec":
                continue
            try:
                relative = source.relative_to(root).as_posix()
                manifest["files"].append(file_record(source, f"{base}/evidence/{relative}", "evidence"))
            except (OSError, ArchiveError) as exc:
                manifest["errors"].append({"source": str(source), "reason": str(exc)})
        replay_hashes = {}
        for source in sorted(set(replay_sources), key=lambda p: str(p).casefold()):
            try:
                record = file_record(source, "unused", "replay")
                if record["sha256"] in replay_hashes:
                    replay_hashes[record["sha256"]]["duplicate_sources"].append(record["source"])
                else:
                    record["destination"] = f"{base}/replays/{record['sha256']}.rec"
                    record["duplicate_sources"] = []
                    replay_hashes[record["sha256"]] = record
            except (OSError, ArchiveError) as exc:
                manifest["errors"].append({"source": str(source), "reason": str(exc)})
        manifest["files"] += list(replay_hashes.values())
        checkpoint, record = resolve_checkpoint(run, checkpoints)
        manifest["checkpoint"] = checkpoint
        if record:
            manifest["files"].append(record)
        manifest["files"].sort(key=lambda f: f["destination"])
        report_present = any(f["role"] == "report" for f in manifest["files"])
        manifest["completeness"] = {"report_present": report_present, "checkpoint_confirmed": checkpoint["status"] == "confirmed",
                                    "replay_present": bool(replay_hashes), "failed_experiment": run.get("run_status") == "failed" or bool(run.get("failure")),
                                    "diagnostic_partial": run.get("run_status") == "diagnostic_partial"}
        manifest["archive_status"] = "complete" if report_present and checkpoint["status"] == "confirmed" and replay_hashes and not manifest["errors"] else "incomplete"
        existing_manifest = destination(out, manifest_relative(run_id))
        if existing_manifest.exists() and existing_manifest.read_bytes() != json_bytes(manifest):
            raise ArchiveError(f"immutable run manifest differs; use a separate archive root for a revised snapshot: {existing_manifest}")
        manifests.append(manifest)
    all_files = {}
    for manifest in manifests:
        for record in manifest["files"]:
            key = record["destination"]
            if key in all_files and (all_files[key]["sha256"], all_files[key]["size_bytes"]) != (record["sha256"], record["size_bytes"]):
                raise ArchiveError(f"duplicate destination conflict: {key}")
            all_files.setdefault(key, record)
    pending = [record for record in all_files.values() if not check_existing(out, record)]
    return {"schema": "coh2-live-archive-plan-v1", "out": str(out), "manifests": manifests,
            "skipped_runs": skipped, "files": list(all_files.values()), "pending_files": pending,
            "summary": {"eligible_runs": len(manifests), "skipped_active_runs": sum(r["reason"] == "prepared_or_active" for r in skipped),
                        "skipped_ineligible_runs": sum(r["reason"] == "inventory_ineligible" for r in skipped),
                        "complete_runs": sum(m["archive_status"] == "complete" for m in manifests),
                        "missing_checkpoint_runs": sum(m["checkpoint"]["status"] == "missing" for m in manifests),
                        "unverified_checkpoint_runs": sum(m["checkpoint"]["status"] == "unverified" for m in manifests),
                        "no_replay_runs": sum(not m["completeness"]["replay_present"] for m in manifests),
                        "failed_experiments": sum(m["completeness"]["failed_experiment"] for m in manifests),
                        "diagnostic_partial_runs": sum(m["completeness"]["diagnostic_partial"] for m in manifests),
                        "unique_files": len(all_files), "pending_files": len(pending),
                        "pending_bytes": sum(r["size_bytes"] for r in pending), "reserve_bytes": MIN_RESERVE}}


def require_space(out, required):
    ancestor = safe_chain(out)
    while not ancestor.exists():
        ancestor = ancestor.parent
    available = shutil.disk_usage(ancestor).free
    if available - required < MIN_RESERVE:
        raise ArchiveError(f"insufficient space: free={available}, required={required}; must retain {MIN_RESERVE} bytes (12 GiB)")


def publish_no_replace(partial, target):
    """Atomically publish without replacing another writer's file."""
    if os.name == "nt":
        os.rename(partial, target)  # Windows rename fails if target exists.
    else:
        os.link(partial, target)
        os.unlink(partial)


def copy_verified(record, out):
    target = destination(out, record["destination"])
    if check_existing(out, record):
        return False
    source = safe_chain(record["source"])
    digest, before = stable_hash(source)
    if digest != record["sha256"] or before != record["source_stat"]:
        raise ArchiveError(f"source changed after plan: {source}")
    require_space(out, record["size_bytes"])
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_chain(target.parent)
    partial = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
    # Any failed partial remains available for diagnosis; it is never published.
    with source.open("rb") as src, partial.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())
    after_digest, after = stable_hash(source)
    copied_digest, copied = stable_hash(partial)
    if before != after or after_digest != digest or copied_digest != digest or copied["size_bytes"] != before["size_bytes"]:
        raise ArchiveError(f"copy integrity/stability failure; partial retained: {partial}")
    safe_chain(target)
    publish_no_replace(partial, target)
    if not check_existing(out, record):
        raise ArchiveError(f"published file disappeared: {target}")
    return True


def write_new_verified(target, payload):
    target = safe_chain(target)
    if target.exists():
        if target.read_bytes() != payload:
            raise ArchiveError(f"immutable metadata conflict: {target}")
        return
    require_space(target.parent, len(payload))
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
    with partial.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if partial.read_bytes() != payload:
        raise ArchiveError(f"metadata verification failed: {partial}")
    publish_no_replace(partial, target)


def archived_manifests(out):
    runs_dir = safe_chain(absolute(out) / "runs")
    if not runs_dir.exists():
        return []
    result = []
    for entry in sorted(runs_dir.iterdir()):
        safe_chain(entry)
        if entry.is_dir() and (entry / "manifest.json").exists():
            result.append((entry / "manifest.json", read_json(entry / "manifest.json")))
    return result


def rebuild_views(out):
    rows = []
    for path, manifest in archived_manifests(out):
        rows.append({key: manifest.get(key) for key in ("run_id", "inventory_run_id", "run_status", "archive_status", "finished_at", "failure", "terminal_tickers", "completeness")}
                    | {"manifest": path.relative_to(out).as_posix(), "checkpoint": manifest["checkpoint"]})
    index = {"schema": "coh2-live-archive-index-v1", "runs": rows,
             "note": "Completeness is artifact retention; replay playback and natural match completion are not asserted."}
    lines = ["# CoH2 live evidence archive", "", "Sources are copied, never moved. Models are shared by SHA-256. Each run has an immutable manifest.",
             "Replay presence does not certify playback. Status preserves failed and diagnostic experiments; complete means artifact retention, not a completed match or victory.",
             "", "| Run | Experiment status | Archive | Checkpoint | Replay |", "|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| [{row['run_id']}]({row['manifest']}) | {row['run_status']} | {row['archive_status']} | {row['checkpoint']['status']} | {'present' if row['completeness']['replay_present'] else 'missing'} |")
    for name, payload in (("INDEX.json", json_bytes(index)), ("README.md", ("\n".join(lines) + "\n").encode())):
        target = safe_chain(out / name)
        require_space(out, len(payload))
        partial = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
        with partial.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(partial, target)  # Only these two explicitly rebuildable views may change.


def execute_copy(plan, *, processes=None):
    out = safe_chain(plan["out"])
    # Metadata allowance keeps the reserve intact even for many small manifests.
    require_space(out, plan["summary"]["pending_bytes"] + (len(plan["manifests"]) + 1) * 1024 * 1024)
    refresh_processes = processes is None
    processes = active_live_processes() if refresh_processes else processes
    for manifest in plan["manifests"]:
        if root_is_active(manifest["source_root"], processes):
            raise ArchiveError(f"evaluation became active after planning: {manifest['source_root']}")
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".archive.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ArchiveError(f"archive lock exists; inspect before retrying: {lock}") from exc
    try:
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
        copied = 0
        for manifest in plan["manifests"]:
            current_processes = active_live_processes() if refresh_processes else processes
            if root_is_active(manifest["source_root"], current_processes):
                raise ArchiveError(f"evaluation is active: {manifest['source_root']}")
            target = destination(out, manifest_relative(manifest["run_id"]))
            if target.exists() and target.read_bytes() != json_bytes(manifest):
                raise ArchiveError(f"immutable metadata conflict: {target}")
            for record in manifest["files"]:
                copied += int(copy_verified(record, out))
            write_new_verified(target, json_bytes(manifest))
        rebuild_views(out)
        return plan["summary"] | {"copied_files": copied}
    finally:
        lock.unlink()


def verify_archive(out):
    out = safe_chain(out)
    checked, errors = {}, []
    manifests = archived_manifests(out)
    for path, manifest in manifests:
        try:
            if manifest.get("schema") != "coh2-live-evidence-manifest-v1" or path.parent.name != manifest.get("run_id"):
                raise ArchiveError(f"invalid run manifest identity: {path}")
            for record in manifest["files"]:
                relative = record["destination"]
                allowed = relative.startswith(f"runs/{manifest['run_id']}/") or relative == f"models/{record['sha256']}.pt"
                if not allowed:
                    raise ArchiveError(f"unexpected evidence destination: {relative}")
                identity = (record["sha256"], record["size_bytes"])
                if relative in checked and checked[relative] != identity:
                    raise ArchiveError(f"conflicting manifest digest: {relative}")
                if relative not in checked:
                    if not check_existing(out, record):
                        raise ArchiveError(f"archived file missing: {relative}")
                    checked[relative] = identity
            checkpoint = manifest["checkpoint"]
            if checkpoint["status"] in {"confirmed", "unverified"}:
                sha = checkpoint["actual_sha256"]
                if checkpoint["path"] != f"../../models/{sha}.pt" or f"models/{sha}.pt" not in checked:
                    raise ArchiveError(f"invalid checkpoint reference: {path}")
                if checkpoint["status"] == "confirmed" and checkpoint.get("expected_sha256") != sha:
                    raise ArchiveError(f"checkpoint does not match expected digest: {path}")
        except (OSError, ArchiveError, KeyError, TypeError) as exc:
            errors.append({"manifest": str(path), "reason": str(exc)})
    if not manifests:
        errors.append({"reason": "no archived manifests"})
    # Interrupted copies must remain visible even if earlier runs verify correctly.
    if out.exists():
        for folder, dirs, files in os.walk(out, followlinks=False):
            for name in dirs + files:
                entry = Path(folder) / name
                if is_reparse(entry):
                    errors.append({"path": str(entry), "reason": "reparse in archive"})
                    if name in dirs:
                        dirs.remove(name)
            for name in files:
                if name.endswith(".partial") or name == ".archive.lock":
                    errors.append({"path": str(Path(folder) / name), "reason": "unfinished archive write"})
        runs = out / "runs"
        if runs.exists():
            for entry in runs.iterdir():
                if not is_reparse(entry) and entry.is_dir() and not (entry / "manifest.json").exists():
                    errors.append({"path": str(entry), "reason": "run directory has no manifest"})
        models = out / "models"
        if models.exists():
            safe_chain(models)
            for entry in models.glob("*.pt"):
                if entry.relative_to(out).as_posix() not in checked:
                    errors.append({"path": str(entry), "reason": "model has no verified manifest reference"})
    return {"ok": not errors, "verified_runs": len(manifests), "verified_unique_files": len(checked), "errors": errors,
            "source_files_required": False, "replay_playback_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=WS / "experimental/live_archive_inventory_20260922.json")
    parser.add_argument("--checkpoints", type=Path, default=WS / "experimental/live_checkpoint_inventory_20260922.json")
    parser.add_argument("--out", type=Path, default=WS / "archives/coh2_live")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--copy", action="store_true", help="explicitly copy and verify evidence; retain at least 12 GiB")
    mode.add_argument("--verify", action="store_true", help="verify archived manifests and files without reading any source")
    args = parser.parse_args(argv)
    try:
        if args.verify:
            result = verify_archive(args.out)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["ok"] else 2
        plan = build_plan(read_json(args.inventory), read_json(args.checkpoints), args.out)
        if args.copy:
            result = {"mode": "copy", **execute_copy(plan)}
        else:
            result = {"mode": "plan", **plan["summary"], "skipped_runs": plan["skipped_runs"],
                      "runs": [{"run_id": m["run_id"], "run_status": m["run_status"], "archive_status": m["archive_status"],
                                "checkpoint_status": m["checkpoint"]["status"], "completeness": m["completeness"], "errors": m["errors"]} for m in plan["manifests"]]}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ArchiveError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
