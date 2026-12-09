"""Read-only storage inventory. Never follows directory reparse points."""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import os
import shutil
import stat
import time
from collections import defaultdict
from pathlib import Path

REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
PROJECT_MARKERS = {
    ".git", "pyproject.toml", "package.json", "Cargo.toml", "go.mod",
    "CMakeLists.txt", "requirements.txt", "environment.yml", "README.md",
}


def scan(root: Path, output: Path, *, detail: bool, max_depth: int = 5) -> dict:
    root = root.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(lambda: {"files": 0, "bytes": 0, "dirs": 0})
    extensions = defaultdict(lambda: {"files": 0, "bytes": 0})
    markers: list[dict] = []
    reparse: list[dict] = []
    errors: list[dict] = []
    largest: list[tuple[int, str]] = []
    files = dirs = bytes_total = 0
    started = time.time()
    csv_handle = None
    writer = None
    if detail:
        csv_handle = (output / f"{root.drive[0].lower()}_files.csv").open(
            "w", encoding="utf-8-sig", newline="")
        writer = csv.writer(csv_handle)
        writer.writerow(("path", "project_group", "size_bytes", "modified_utc", "extension"))
    try:
        stack = [(root, ())]
        while stack:
            directory, parts = stack.pop()
            try:
                children = list(os.scandir(directory))
            except OSError as exc:
                errors.append({"path": str(directory), "error": str(exc)})
                continue
            for entry in children:
                relative = parts + (entry.name,)
                path = Path(entry.path)
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError as exc:
                    errors.append({"path": str(path), "error": str(exc)})
                    continue
                if info.st_file_attributes & REPARSE:
                    reparse.append({"path": str(path), "is_directory": bool(info.st_mode & stat.S_IFDIR)})
                    continue
                if stat.S_ISDIR(info.st_mode):
                    dirs += 1
                    for depth in range(1, min(len(relative), max_depth) + 1):
                        groups["/".join(relative[:depth])]["dirs"] += 1
                    stack.append((path, relative))
                    continue
                if not stat.S_ISREG(info.st_mode):
                    continue
                files += 1
                size = info.st_size
                bytes_total += size
                for depth in range(1, min(len(relative), max_depth) + 1):
                    item = groups["/".join(relative[:depth])]
                    item["files"] += 1
                    item["bytes"] += size
                suffix = path.suffix.lower() or "(none)"
                extensions[suffix]["files"] += 1
                extensions[suffix]["bytes"] += size
                if entry.name in PROJECT_MARKERS or suffix in (".sln", ".uproject", ".godot"):
                    markers.append({"path": str(path), "name": entry.name})
                if len(largest) < 100:
                    heapq.heappush(largest, (size, str(path)))
                elif size > largest[0][0]:
                    heapq.heapreplace(largest, (size, str(path)))
                if writer is not None:
                    project = "/".join(relative[:2]) if len(relative) > 1 else "(root)"
                    writer.writerow((str(path), project, size, int(info.st_mtime), suffix))
                if files % 100000 == 0:
                    print(f"{root}: {files} files, {bytes_total / 2**30:.1f} GiB logical", flush=True)
    finally:
        if csv_handle is not None:
            csv_handle.close()
    disk = shutil.disk_usage(root)
    result = {
        "root": str(root), "started_at": started, "finished_at": time.time(),
        "files": files, "directories": dirs, "logical_bytes": bytes_total,
        "drive_total_bytes": disk.total, "drive_used_bytes": disk.used,
        "drive_free_bytes": disk.free,
        "groups": [{"relative": name, **value} for name, value in groups.items()],
        "extensions": [{"extension": name, **value} for name, value in extensions.items()],
        "markers": markers, "reparse_points": reparse, "errors": errors,
        "largest_files": [{"path": path, "bytes": size}
                          for size, path in sorted(largest, reverse=True)],
        "counts_are_logical_not_unique_disk_allocation": True,
    }
    target = output / f"{root.drive[0].lower()}_summary.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE {root}: files={files} dirs={dirs} logical_GiB={bytes_total / 2**30:.2f} errors={len(errors)} reparse={len(reparse)}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    scan(args.root, args.output, detail=args.detail)


if __name__ == "__main__":
    main()
