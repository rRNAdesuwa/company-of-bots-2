"""Audit the retained compact demonstrations and freeze a replay-disjoint split."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time

from ..inventory_training_games_20261026 import check_game


BASE = Path(__file__).resolve().parents[1]
INVENTORY = BASE / "train_cycle_20261101" / "INVENTORY.json"
HISTORICAL_SPLIT = BASE / "information_run_011" / "MANIFEST.json"
SEED = 20261119
WINDOWS_BUSY = {5, 32, 33, 1224}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_when_ready(temp, destination):
    # Windows readers can briefly deny a rename, including a status-file viewer.
    deadline = time.monotonic() + 6
    delay = .025
    while True:
        try:
            temp.replace(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in WINDOWS_BUSY or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(.4, delay * 2)


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    replace_when_ready(temp, path)


def audit_game(game):
    row = check_game(Path(game["raw"]), Path(game["compact"]), set())
    for field in ("whole_game_split_key", "index_sha256", "label_sha256", "observations",
                  "eligible_labels", "usable_unique_labels", "globally_complete_observations"):
        if row[field] != game[field]:
            raise ValueError(f"{game['compact']}: inventory changed for {field}")
    if not row["passed_current_loader_record_checks"]:
        raise ValueError(f"{game['compact']}: {row['errors']}")
    return row


def audit(source, output, workers, steps, windows):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    inventory = json.loads(source.read_bytes())
    games = inventory["games"]
    historical = set(json.loads(HISTORICAL_SPLIT.read_bytes())["holdout_games"])
    keys = sorted(g["whole_game_split_key"] for g in games)
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated replay identity")
    # Allocate by replay before inspecting features or choosing windows.
    pool = [k for k in keys if k not in historical]
    random.Random(SEED).shuffle(pool)
    n = max(1, round(len(keys) * .10))
    test = (historical & set(keys)) | set(pool[:max(0, n - len(historical & set(keys)))])
    remaining = [k for k in pool if k not in test]
    valid = set(remaining[:n])
    rows, totals, opcodes = [], Counter(), Counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for g in executor.map(audit_game, games, chunksize=1):
            key = g["whole_game_split_key"]
            split = "test" if key in test else "validation" if key in valid else "train"
            total = g["observations"]
            if total < steps * windows:
                raise ValueError(f"Insufficient distinct observations in {key}")
            rng = random.Random(f"{SEED}/{key}/windows")
            starts = [rng.randint(i * total // windows, (i + 1) * total // windows - steps)
                      for i in range(windows)]
            rows.append(dict(key=key, compact=g["compact"], split=split, window_starts=starts,
                             index_sha256=g["index_sha256"], labels_sha256=g["label_sha256"]))
            opcodes.update(g["opcode_counts"])
            for field in ("observations", "globally_complete_observations", "eligible_labels",
                          "usable_unique_labels", "duplicate_labels", "globally_complete_unique_labels"):
                totals[field] += g[field]
            if len(rows) % 100 == 0:
                print(f"Audited {len(rows)}/{len(keys)} games", flush=True)
    summary = dict(inventory=str(source.resolve()), inventory_sha256=digest(source),
                   seed=SEED, sequence_length=steps, windows_per_game=windows,
                   historical_holdouts_in_test=sorted(historical & set(keys)),
                   split_games=dict(Counter(r["split"] for r in rows)),
                   audited_games=len(rows), **totals, unique_by_opcode=dict(opcodes),
                   pending_in_source_inventory=len(inventory["pending"]),
                   scope="Natural Standard vs Standard, closure and roles, replay or retirement receipts, "
                         "terrain checksum, all index/label rows, frame sizes and causal label links. "
                         "Selected frame contents are additionally verified during feature extraction.",
                   games=rows)
    save_json(output / "corpus.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "games"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--windows", type=int, default=3)
    args = parser.parse_args()
    audit(args.inventory, args.output, args.workers, args.steps, args.windows)
