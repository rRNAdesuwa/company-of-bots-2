"""Numeric player-view projection and replay-window extraction for an LTC policy."""
import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from ..actions import DECODER
from ..alignment import REQUIRED_DOMAINS
from ..bindings import FrameReader
from ..catalogue import ArmyCatalogue
from ..policy_v4 import ACTOR_FIELDS, GLOBAL_FIELDS, known_number
from .corpus import digest, save_json

try:
    from orjson import loads
except ImportError:
    loads = json.loads
try:
    from isal.igzip import decompress
except ImportError:
    from gzip import decompress


KINDS = ("entity", "squad", "point")
RELATIONS = ("own", "visible_foreign", "public_point")
POINT_KINDS = ("territory", "victory", "munition", "fuel")
OWNERS = ("own_team", "opposing_team", "neutral")
WORLD_SCALE = 256.
TICKS_PER_SECOND = 8.
EXTRA_BP_BUCKETS = 512
ADMISSION = "full_schema_explicit_unknowns_action_relevant_identity_v1"
UNIT_FIELDS = (*ACTOR_FIELDS, ("unit_orders", "destination.x", WORLD_SCALE),
               ("unit_orders", "destination.z", WORLD_SCALE),
               ("objectives_supply", "capture_progress", 1.))
GLOBAL_EXTRA = (("objectives_supply", "public_vp:own_team", "victory_points", 500.),
                ("objectives_supply", "public_vp:opposing_team", "victory_points", 500.),
                ("technology_commander", "own_commander", "command_points", 10.))
GLOBAL_NAMES = [v for name, _ in GLOBAL_FIELDS for v in (name, name + ".known")]
GLOBAL_NAMES += [v for _, s, name, _ in GLOBAL_EXTRA for v in (s + "/" + name, s + "/" + name + ".known")]
GLOBAL_NAMES += ["count/" + r for r in RELATIONS] + ["verified/" + d for d in REQUIRED_DOMAINS] + ["input_complete"]
CANDIDATE_NAMES = ["x", "z", "position.known", *KINDS, *RELATIONS]
CANDIDATE_NAMES += [v for domain, field, _ in UNIT_FIELDS
                    for v in (domain + "/" + field, domain + "/" + field + ".known")]
CANDIDATE_NAMES += list(POINT_KINDS) + list(OWNERS)


@lru_cache(maxsize=1)
def catalogue():
    army = ArmyCatalogue()
    paths = sorted(army.data["entries"])
    return army, {p:i for i, p in enumerate(paths, start=1)}


def blueprint_id(name):
    if not name:
        return 0
    _, paths = catalogue()
    if name in paths:
        return paths[name]
    return 1 + len(paths) + zlib.crc32(name.encode()) % EXTRA_BP_BUCKETS


def project(frame):
    """Use current admitted facts and authenticated candidates. IDs only resolve pointers."""
    facts = {(f["domain"], f["subject"], f["field"]):f["value"]
             for f in frame["facts"] if f["knowledge"] == "current"}
    binding = frame["bindings"]
    candidates = binding["candidates"]
    global_values = []
    for name, scale in GLOBAL_FIELDS:
        global_values.extend(known_number(facts.get(("economy_population", "own_hud", name)), scale))
    for domain, subject, field, scale in GLOBAL_EXTRA:
        global_values.extend(known_number(facts.get((domain, subject, field)), scale))
    counts = Counter(c["known_relation"] for c in candidates)
    global_values.extend(counts[r] / 20. for r in RELATIONS)
    coverage = frame["admission"]["coverage_statuses"]
    if set(coverage) != set(REQUIRED_DOMAINS):
        raise ValueError("Player-view domain schema changed")
    global_values.extend(coverage[d] == "verified" for d in REQUIRED_DOMAINS)
    global_values.append(frame["input_complete"])
    units, blueprints, keys = [], [], []
    for c in candidates:
        subject, kind, relation = c["subject"], c["kind"], c["known_relation"]
        if kind not in KINDS or relation not in RELATIONS:
            raise ValueError(f"Unrecognized player-view candidate {kind}/{relation}")
        pos = c.get("position")
        values = [pos[0] / WORLD_SCALE, pos[1] / WORLD_SCALE, 1.] if pos is not None else [0., 0., 0.]
        values.extend(kind == k for k in KINDS)
        values.extend(relation == r for r in RELATIONS)
        for domain, name, scale in UNIT_FIELDS:
            values.extend(known_number(facts.get((domain, subject, name)), scale))
        pt = facts.get(("objectives_supply", subject, "kind"))
        owner = facts.get(("objectives_supply", subject, "owner_team_relation"))
        values.extend(pt == k for k in POINT_KINDS)
        values.extend(owner == r for r in OWNERS)
        bp = binding["static_blueprints"].get(subject, {}).get("canonical_blueprint") or c.get("blueprint")
        keys.append((kind, c["runtime_id"]))
        blueprints.append(blueprint_id(bp))
        units.append(values)
    x = np.asarray(units, dtype=np.float32).reshape(-1, len(CANDIDATE_NAMES))
    g = np.asarray(global_values, dtype=np.float32)
    if not (np.isfinite(x).all() and np.isfinite(g).all()) or len(set(keys)) != len(keys):
        raise ValueError("Non-finite feature or ambiguous candidate identity")
    return g, x, np.asarray(blueprints, dtype=np.int32), keys


def template(decision):
    fields = {k:v for k,v in decision.items() if k not in ("actor_id", "target_id", "position", "direction_bin")}
    fields["has_direction"] = "direction_bin" in decision
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


def read_observation(reader, entry):
    stored = (reader.root / entry["file"]).read_bytes()
    if len(stored) != entry["stored_bytes"]:
        raise ValueError("Compressed frame length differs from index")
    raw = decompress(stored)
    if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("Frame payload differs from the audited index")
    frame = loads(raw)
    if (frame["schema"] != "compact_admitted_facts_v1"
            or any(frame[k] != entry[k] for k in ("index", "completed_tick", "native_sequence", "input_complete"))
            or len(frame["facts"]) != entry["fact_count"]):
        raise ValueError("Frame/index schema or identity mismatch")
    return reader.augment_frame(frame)


def extract_game(job):
    game, steps, folder = job
    root, key = Path(game["compact"]), game["key"]
    index_bytes = (root / "INDEX.jsonl").read_bytes()
    if hashlib.sha256(index_bytes).hexdigest() != game["index_sha256"]:
        raise ValueError("Changed source index")
    index = [loads(line) for line in index_bytes.splitlines()]
    ticks = [r["completed_tick"] for r in index]
    selected = [i for start in game["window_starts"] for i in range(start, start + steps)]
    groups = {i:{} for i in selected}
    label_hash = hashlib.sha256()
    with (root / "LABELS.jsonl").open("rb") as stream:
        for line in stream:
            label_hash.update(line)
            label = loads(line)
            i = label["observation_index"]
            if not label["eligible"] or i not in groups:
                continue
            action_tick = label["action_tick"]
            if (label["whole_game_split_key"] != key or label["admission_contract"] != ADMISSION
                    or label["reasons"] or not label["native_action_intent_not_execution_success"]
                    or i != bisect_left(ticks, action_tick) - 1 or not 0 < action_tick - ticks[i] <= 128):
                raise ValueError(f"Invalid causal label in {root} at {i}")
            d = label["decision"]
            groups[i][json.dumps(d, sort_keys=True)] = d
    if label_hash.hexdigest() != game["labels_sha256"]:
        raise ValueError("Changed action labels")
    reader = FrameReader(root)
    global_rows, unit_rows, bp_rows, labels, positions, events = [], [], [], [], [], []
    offsets, variants, excluded = [0], {}, Counter()
    runtime_ids = [] if game.get("keep_frame_identities", False) else None
    for t, i in enumerate(selected):
        frame = read_observation(reader, index[i])
        g, units, bps, keys = project(frame)
        if runtime_ids is not None:
            runtime_ids.extend(identity for _, identity in keys)
        lookup = {k:j for j,k in enumerate(keys)}
        global_rows.append(g)
        unit_rows.append(units)
        bp_rows.append(bps)
        offsets.append(offsets[-1] + len(bps))
        events.append(bool(groups[i]))
        for d in groups[i].values():
            op, kind = d["opcode"], d["target_kind"]
            actor = lookup.get((DECODER.actor_kind_for_opcode(op), d["actor_id"]))
            if actor is None or not units[actor, CANDIDATE_NAMES.index("own")]:
                raise ValueError("Eligible label lacks its bound own actor")
            target = -1
            if kind in ("squad", "entity"):
                target = lookup.get(("point" if op == 42 else kind, d["target_id"]), -1)
                if target < 0:
                    excluded["missing_typed_target"] += 1
                    continue
                own = bool(units[target, CANDIDATE_NAMES.index("own")])
                if (op == 43 and own) or (op == 49 and kind == "squad" and not own):
                    excluded["target_relation"] += 1
                    continue
            variant = template(d)
            labels.append((t, actor, variants.setdefault(variant, len(variants)), target, d.get("direction_bin", -1)))
            positions.append(d["position"] if kind == "position" else [0., 0., 0.])
    path = folder / (key + ".npz")
    arrays = dict(global_x=np.stack(global_rows), units=np.concatenate(unit_rows), bp=np.concatenate(bp_rows),
                  offsets=np.asarray(offsets, dtype=np.int32), ticks=np.asarray([ticks[i] for i in selected], dtype=np.int32),
                  labels=np.asarray(labels, dtype=np.int32).reshape(-1, 5),
                  positions=np.asarray(positions, dtype=np.float32).reshape(-1, 3) / WORLD_SCALE,
                  events=np.asarray(events, dtype=bool), templates=np.asarray(list(variants), dtype=str))
    if runtime_ids is not None:
        # Only for linking a demonstrated squad/point across time for supervision.
        arrays.update(runtime_ids=np.asarray(runtime_ids, dtype=np.int64),
                      source_frames=np.asarray(selected, dtype=np.int32))
    if not np.isfinite(arrays["positions"]).all():
        raise ValueError("Non-finite world-space action target")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)
    return dict(key=key, split=game["split"], frames=len(selected), candidate_rows=offsets[-1],
                unique_labels=sum(map(len, groups.values())), used=len(labels), excluded=dict(excluded),
                complete_frames=int(sum(index[i]["input_complete"] for i in selected)),
                event_frames=sum(events), max_candidates=int(np.diff(offsets).max()), sha256=digest(path))


def extract(run, workers):
    source = json.loads((run / "corpus.json").read_bytes())
    folder = run / "features"
    folder.mkdir(exist_ok=True)
    jobs = [(game, source["sequence_length"], folder) for game in source["games"]]
    records = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for r in executor.map(extract_game, jobs, chunksize=1):
            records.append(r)
            if len(records) % 50 == 0:
                print(f"Verified and encoded windows from {len(records)}/{len(jobs)} games", flush=True)
    totals = {}
    for split in ("train", "validation", "test"):
        rows = [r for r in records if r["split"] == split]
        totals[split] = {k:sum(r[k] for r in rows) for k in (
            "frames", "candidate_rows", "unique_labels", "used", "complete_frames", "event_frames")}
        totals[split]["excluded"] = dict(sum((Counter(r["excluded"]) for r in rows), Counter()))
    save_json(run / "features.json", dict(corpus_sha256=digest(run / "corpus.json"), splits=totals,
              global_features=GLOBAL_NAMES, candidate_features=CANDIDATE_NAMES,
              bp_table_sha256=digest(Path(__file__).resolve().parents[1] / "PUBLIC_ARMY_CATALOGUE.json"),
              game_tick_seconds=1/TICKS_PER_SECOND, records=records))
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    extract(args.run, args.workers)
