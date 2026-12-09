"""Prepare complete openings and chronological capture, retreat and production sequences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import random
import time

from .corpus import digest, save_json
from .features import TICKS_PER_SECOND, extract_game, loads

SEED = 20261120


def prepare_game(job):
    row, directory = job
    key = row["key"]
    file = directory/(key + ".npz")
    receipt = directory/(key + ".json")
    if receipt.is_file():
        saved = loads(receipt.read_bytes())
        if saved["sha256"] != digest(file):
            raise ValueError(f"Feature shard changed: {key}")
        return saved
    source = Path(row["compact"])
    index = [loads(line) for line in (source/"INDEX.jsonl").read_bytes().splitlines()]
    opening = {i for i,r in enumerate(index) if r["completed_tick"] <= 300*TICKS_PER_SECOND}
    # Choose the event anchors from this replay only, independently of its outcome.
    candidates = {42:set(), 47:set(), 3:set()}
    with (source/"LABELS.jsonl").open("rb") as stream:
        for line in stream:
            lab = loads(line)
            if lab["eligible"] and lab["observation_index"] not in opening:
                op = lab["decision"]["opcode"]
                if op in candidates:
                    candidates[op].add(lab["observation_index"])
    selected = set(opening)
    rng = random.Random(f"{SEED}/{key}")
    anchors = {}
    for op, choices in candidates.items():
        if choices:
            center = rng.choice(sorted(choices))
            anchors[str(op)] = center
            selected.update(range(max(0, center-16), min(len(index), center+24)))
    if not selected:
        raise ValueError(f"No usable opening or event in {key}")
    args = dict(row, window_starts=sorted(selected), keep_frame_identities=True)
    info = extract_game((args, 1, directory))
    info.update(opening_frames=len(opening), anchors=anchors, first_tick=index[min(selected)]["completed_tick"],
                source_index_sha256=row["index_sha256"], source_labels_sha256=row["labels_sha256"])
    save_json(receipt, info)
    return info


def prepare(baseline, run, workers, train_games, val_games):
    import msvcrt
    run.mkdir(parents=True, exist_ok=True)
    with (run/"prepare.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        data = run/"features"
        data.mkdir(exist_ok=True)
        corpus_path = baseline/"corpus.json"
        old = loads(corpus_path.read_bytes())["games"]
        rng = random.Random(SEED)
        splits = {}
        for split,limit in (("train",train_games),("validation",val_games)):
            rows = [r for r in old if r["split"] == split]
            rng.shuffle(rows)
            splits[split] = rows[:limit]
        if not all(splits.values()):
            raise ValueError("Training and validation matches are required")
        manifest = dict(baseline=str(baseline.resolve()), corpus_sha256=digest(corpus_path), seed=SEED,
                        opening_seconds=300, event_ops=[42,47,3], context_frames_before=16, context_frames_after_including_event=24,
                        splits={k:[r["key"] for r in v] for k,v in splits.items()})
        manifest_path = run/"MANIFEST.json"
        if manifest_path.exists() and loads(manifest_path.read_bytes()) != manifest:
            raise ValueError("Resume requires the same replay split and extraction settings")
        save_json(manifest_path, manifest)
        # Interleave the independent validation games so the first cohort can train during extraction.
        order = []
        tr, val = splits["train"], splits["validation"]
        for i in range(max((len(tr)+3)//4,len(val))):
            order.extend(tr[4*i:4*i+4])
            order.extend(val[i:i+1])
        stats = dict(phase="preparing", requested=len(order), committed=0, train=0, validation=0,
                     frames=0, opening_frames=0, labels=0, started=time.time())
        status = run/"PREPARATION.json"
        save_json(status,stats)
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
                for info in executor.map(prepare_game, ((row,data) for row in order), chunksize=1):
                    stats[info["split"]] += 1
                    stats["committed"] += 1
                    stats["frames"] += info["frames"]
                    stats["opening_frames"] += info["opening_frames"]
                    stats["labels"] += info["used"]
                    stats["updated"] = time.time()
                    save_json(status,stats)
            stats["phase"] = "finished"
        except BaseException as exc:
            stats.update(phase="failed", error=repr(exc))
            raise
        finally:
            save_json(status,stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train-games", type=int, default=1211)
    parser.add_argument("--validation-games", type=int, default=152)
    args = parser.parse_args()
    prepare(args.baseline, args.run.resolve(), args.workers, args.train_games, args.validation_games)
