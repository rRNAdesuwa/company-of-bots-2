"""Reduce a growing game journal to LTC inputs and label it from the sealed replay."""
import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ..actions import DECODER
from ..alignment import admit_label, load_wire_parser
from ..bindings import augment
from ..compact import W, canonical, require
from ..compact_fast_v2 import CompactLedger, FactSource
from .corpus import digest, replace_when_ready, save_json
from .features import ADMISSION, CANDIDATE_NAMES, WORLD_SCALE, catalogue, project, template
from ai_collect_v86 import CATALOGUE, CATALOGUE_SHA
from ai_live_ui_replayer_v102 import decode, digest as object_digest, read_callback
from fresh_start_20261006_trial.evaluation.human_static_mechanics_v66 import StaticMechanicsCatalogue
from promoter_coh2.replay_decoder import decode_replay


def read_json(path):
    return json.loads(path.read_bytes())


def waiting(raw):
    failed = raw / "COLLECTION_RESULT.json"
    if failed.exists():
        raise RuntimeError(f"Game collection failed: {read_json(failed).get('failure')}")
    if (raw / "STOP").exists() or (raw.parent.parent / "STOP").exists():
        raise RuntimeError("Game collection stopped")
    time.sleep(.3)


def live_brackets(raw, pid):
    """Read only newline-committed bracket entries. A seal closes the live iterator."""
    trace_path = raw / "native_logs" / f"coh2_player_render_semantic_{pid}.jsonl"
    journal_path = raw / "BRACKET_JOURNAL_V94.jsonl"
    while not journal_path.is_file():
        waiting(raw)
    chain = hashlib.sha256(b"").hexdigest()
    sequence, index, previous = 0, 0, None
    with journal_path.open("rb") as journal, trace_path.open("rb") as trace, (raw/"CALLBACKS_V90.jsonl").open("rb") as callbacks:
        while True:
            pos = journal.tell()
            line = journal.readline()
            if not line.endswith(b"\n"):
                journal.seek(pos)
                if not (raw / "RAW_JOURNAL_CLOSED_V94.json").is_file():
                    waiting(raw)
                    continue
                seal = read_json(raw / "RAW_JOURNAL_CLOSED_V94.json")
                # A final append can race the first read and publication of the seal.
                line = journal.readline()
                if not line.endswith(b"\n"):
                    require(not line and seal["journal_records"] == index and
                            seal["journal_chain_sha256"] == chain, "final live bracket chain differs")
                    return
            row = decode(line)
            row_hash = row.pop("entry_sha256")
            reported = row.pop("chain_sha256")
            require(row["schema"] == "actual_live_bracket_v94" and row["index"] == index
                    and row["previous_chain_sha256"] == chain and object_digest(row) == row_hash,
                    "invalid live journal entry")
            chain = hashlib.sha256(bytes.fromhex(chain) + bytes.fromhex(row_hash)).hexdigest()
            require(chain == reported, "live journal digest mismatch")
            target = row["native_sequence"]
            require(previous is None or target == previous + 1, "gap in the owner view")
            frame = None
            while sequence < target:
                payload = trace.readline()
                require(payload.endswith(b"\n"), "journal references an incomplete native record")
                frame = decode(payload)
                sequence += 1
                require(frame["sequence"] == sequence and frame["pid"] == pid and
                        frame["schema"] == "native_display_tree_semantic_v88_candidate", "wrong live game frame")
            require(frame is not None and object_digest(frame) == row["native_ordered_object_sha256"],
                    "recorded native frame digest differs")
            before, after = (read_callback(callbacks, row[k]) for k in ("before_ref", "after_ref"))
            require(before["row"]["seq"] == row["before_callback_sequence"] and
                    after["row"]["seq"] == row["after_callback_sequence"] and
                    before["after"] == row["before_wall"] and after["before"] == row["after_wall"] and
                    before["row"]["sample_completed_world_ticks"] == row["before_completed_tick"] and
                    after["row"]["world_ticks"] == row["after_start_tick"] and
                    frame["native_world_clock_v87"] == row["native_clock"], "live observation bracket differs")
            yield index, frame, before, after, chain
            index, previous = index+1, target


@dataclass
class Observation:
    context: dict
    global_x: np.ndarray
    units: np.ndarray
    bp: np.ndarray
    lookup: dict


def reduce_frame(index, source):
    _, receipt, facts, admission = source.admitted()
    frame = dict(index=index, completed_tick=receipt["completed_tick"], facts=facts, admission=admission,
                 input_complete=admission["input_complete"],
                 bindings=dict(candidates=source.candidate_bindings(), static_blueprints=source.static_blueprint_bindings()),
                 observer_row_sha256=hashlib.sha256(canonical(source.observer_row)).hexdigest())
    frame = augment(frame, source.observer_row)
    g, units, bp, keys = project(frame)
    # Retain precisely the dynamic evidence used by alignment.relevant_input_gaps.
    # The full admitted view above supplies project(); identities are only lookup keys.
    needed = {("economy_population", k) for k in ("manpower", "munition", "fuel")}
    needed.update({("unit_health", "health_fraction"), ("unit_members", "remaining_models")})
    frame["facts"] = [{k:f[k] for k in ("domain", "subject", "field", "knowledge", "value")}
                      for f in facts if f["knowledge"] == "current" and (f["domain"], f["field"]) in needed]
    frame["admission"] = dict(coverage_statuses=admission["coverage_statuses"])
    bindings = frame["bindings"]
    bindings["candidates"] = [{k:c.get(k) for k in ("subject", "kind", "runtime_id", "known_relation", "blueprint")}
                              for c in bindings["candidates"]]
    bindings["static_blueprints"] = {s:{"canonical_blueprint":b["canonical_blueprint"]}
                                     for s,b in bindings["static_blueprints"].items() if "canonical_blueprint" in b}
    frame.pop("target_binding_receipt", None)
    return Observation(frame, g, units, bp, {key:i for i,key in enumerate(keys)})


def verify_seal(raw, binding):
    while not (raw / "RAW_COLLECTION_RESULT.json").is_file():
        waiting(raw)
    report = read_json(raw / "RAW_COLLECTION_RESULT.json")
    seal = read_json(raw / "RAW_JOURNAL_CLOSED_V94.json")
    require(report["raw_capture_closed"] and report["natural_terminal"] and not report.get("failure")
            and seal["verified"] and all(report["cleanup"].get(k) is True for k in
            ("private_native_gone", "ports_released", "loose_files_restored")), "unverified game closure")
    for file, field in [("JOURNAL_START_V94.json", "start_sha256"), ("BRACKET_JOURNAL_V94.jsonl", "journal_sha256"),
                        ("CALLBACKS_V90.jsonl", "callbacks_sha256")]:
        require(digest(raw/file) == seal[field], "sealed input file differs: " + file)
    start = read_json(raw / "JOURNAL_START_V94.json")
    require(start["binding"] == binding and start["source_pins"] and
            all(digest(path) == expected for path, expected in start["source_pins"].items()),
            "recorded capture source or original player view changed")
    trace = seal["closed_trace"]
    require(trace["verified"] and trace["pid"] == binding["pid"] and
            trace["create_time"] == binding["process_create_time"] and digest(Path(trace["path"])) == trace["sha256"],
            "closed native lifetime differs")
    lifecycle = read_json(raw / "LIVE_AI_LIFECYCLE_V90.json")
    require(lifecycle["roles"] == binding["roles"] and lifecycle["natural_terminal"]
            and lifecycle["authorization"]["native_path_intact"], "unverified native owner or lifetime")
    for f in (raw/"COLLECTOR_UI_OPERATIONS_V90.jsonl").read_bytes().splitlines():
        op = json.loads(f)
        require(op.get("tactical_label") is False and
                (op["kind"] != "ordinary_ui_selection" or op.get("simulation_commands_sent") == 0),
                "collector issued a tactical action")
    replay = lifecycle["terminal_replay"]
    path = Path(replay["path"])
    require(digest(path) == replay["sha256"], "original terminal replay digest changed")
    return path, replay["sha256"], seal


def pack_labels(observations, owner, replay_path):
    replay = decode_replay(replay_path, command_bytes=True)
    require(not replay.error and replay.payload_error_count == 0 and replay.unknown_record_count == 0,
            "terminal replay command decode incomplete")
    validate, no_target, _ = load_wire_parser(W)
    army, _ = catalogue()
    contexts = [o.context for o in observations]
    ticks = [c["completed_tick"] for c in contexts]
    seen = [set() for _ in observations]
    statistics, reasons, templates = Counter(), Counter(), {}
    actions, positions = [], []
    for ordinal, cmd in enumerate(replay.commands):
        if cmd.player_id + 1000 != owner:
            continue
        statistics["owner_commands"] += 1
        command = dict(ordinal=ordinal, tick=cmd.tick, player_id=cmd.player_id, cmd_type=cmd.cmd_type,
                       cmd_sub_id=cmd.cmd_sub_id, subject_kind=cmd.subject_kind, subject_id=cmd.subject_id,
                       raw_command_hex=cmd.bytes.hex())
        i = bisect_left(ticks, cmd.tick) - 1
        frame = contexts[i] if i >= 0 else None
        label = admit_label(command, contexts, frame, owner=owner, validate=validate, no_target=no_target, catalogue=army)
        if not label["eligible"]:
            statistics["ineligible"] += 1
            reasons.update(label["reasons"])
            continue
        require(label["admission_contract"] == ADMISSION and label["observation_index"] == i and
                label["native_action_intent_not_execution_success"] and 0 < cmd.tick - ticks[i] <= 128,
                "causal training link differs")
        statistics["eligible"] += 1
        d = label["decision"]
        signature = json.dumps(d, sort_keys=True)
        if signature in seen[i]:
            statistics["duplicate"] += 1
            continue
        seen[i].add(signature)
        obs = observations[i]
        op, kind = d["opcode"], d["target_kind"]
        actor = obs.lookup[DECODER.actor_kind_for_opcode(op), d["actor_id"]]
        require(bool(obs.units[actor, CANDIDATE_NAMES.index("own")]), "unbound owner action")
        target = -1
        if kind in ("entity", "squad"):
            target = obs.lookup.get(("point" if op == 42 else kind, d["target_id"]), -1)
            if target < 0:
                statistics["typed_target_excluded"] += 1
                continue
            own = bool(obs.units[target, CANDIDATE_NAMES.index("own")])
            if (op == 43 and own) or (op == 49 and kind == "squad" and not own):
                statistics["target_relation_excluded"] += 1
                continue
        name = template(d)
        actions.append((i, actor, templates.setdefault(name, len(templates)), target, d.get("direction_bin", -1)))
        positions.append(d["position"] if kind == "position" else [0., 0., 0.])
    assert statistics["owner_commands"] == statistics["eligible"] + statistics["ineligible"]
    assert statistics["eligible"] == (len(actions) + statistics["duplicate"] + statistics["typed_target_excluded"]
                                      + statistics["target_relation_excluded"])
    packed = dict(global_x=np.stack([o.global_x for o in observations]), units=np.concatenate([o.units for o in observations]),
                  bp=np.concatenate([o.bp for o in observations]), offsets=np.cumsum([0, *(len(o.bp) for o in observations)], dtype=np.int32),
                  ticks=np.asarray(ticks, dtype=np.int32), events=np.array([bool(s) for s in seen]),
                  labels=np.asarray(actions, dtype=np.int32).reshape(-1, 5),
                  positions=np.asarray(positions, dtype=np.float32).reshape(-1, 3) / WORLD_SCALE,
                  templates=np.asarray(list(templates), dtype=str))
    require(bool(actions) and np.isfinite(packed["positions"]).all(), "missing or invalid fresh command targets")
    return packed, dict(statistics), dict(reasons)


def run(run_dir, episode):
    run_dir = run_dir.resolve()
    raw = Path(read_json(run_dir/f"capture_{episode:03d}.json")["raw"])
    folder = run_dir/f"game_{episode:03d}"
    folder.mkdir(exist_ok=True)
    if (folder / "source.json").is_file():
        committed = read_json(folder / "source.json")
        require(Path(committed["raw"]).resolve() == raw.resolve() and
                digest(Path(committed["shard"])) == committed["shard_sha256"], "cached game shard differs")
        return
    started = time.time()
    while not (raw / "JOURNAL_START_V94.json").is_file():
        waiting(raw)
    binding = read_json(raw / "JOURNAL_START_V94.json")["binding"]
    roles = binding["roles"]
    for side in ("own_role", "enemy_role"):
        role = roles[side]
        require(role["ai_enabled"] is True and role["ai_is_ai_player"] is True and role["human"] is False
                and role["ai_difficulty"] == 1, "game is not Standard AI versus Standard AI")
    owner = binding["observer"]
    require(owner == roles["own_role"]["player_id"] == roles["observer_player_id"]
            and not roles["third_human_HUD_used"], "wrong player view")
    static = StaticMechanicsCatalogue(CATALOGUE, expected_sha256=CATALOGUE_SHA)
    ledger = CompactLedger(episode=binding["episode"], observer=owner, static_catalogue=static)
    observations = []
    chain = None
    for i, frame, before, after, chain in live_brackets(raw, binding["pid"]):
        source = FactSource(frame, before, after, pid=binding["pid"], observer=owner, episode=binding["episode"],
                            view_evidence=binding["view_evidence"], static_catalogue=static, ledger=ledger)
        obs = reduce_frame(i, source)
        tick = obs.context["completed_tick"]
        require(not observations or tick >= observations[-1].context["completed_tick"], "regressing game clock")
        observations.append(obs)
        if i == 0 or (i + 1) % 20 == 0:
            save_json(folder / "progress.json", dict(phase="reducing_player_view", frames=i+1, completed_tick=tick,
                      started=started, updated=time.time(), pid=binding["pid"], steady_owner=owner))
    replay, replay_key, seal = verify_seal(raw, binding)
    require(chain == seal["journal_chain_sha256"] and len(observations) == seal["journal_records"],
            "stream does not cover the closed match")
    save_json(folder / "progress.json", dict(phase="aligning_terminal_replay", frames=len(observations),
              replay_sha256=replay_key, updated=time.time()))
    arrays, stats, reasons = pack_labels(observations, owner, replay)
    require(digest(replay) == replay_key, "replay changed during alignment")
    shard = folder / "training.npz"
    temp = folder / "training.pending"
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    with np.load(temp, allow_pickle=False) as reread:
        require(all(np.array_equal(a, reread[k]) for k,a in arrays.items()), "fresh feature round-trip mismatch")
    replace_when_ready(temp, shard)
    result = dict(raw=str(raw), replay=str(replay), replay_sha256=replay_key, shard=str(shard), shard_sha256=digest(shard),
                  shard_bytes=shard.stat().st_size, frames=len(observations), used_unique_actions=len(arrays["labels"]),
                  natural_standard_demo_verified=True, closed_chain_verified=True, journal_chain_sha256=chain,
                  first_tick=int(arrays["ticks"][0]), last_tick=int(arrays["ticks"][-1]), roles=roles,
                  frame_complete=sum(bool(o.context["input_complete"]) for o in observations),
                  action_counts=stats, ineligible_reasons=reasons, raw_audit_preserved=True,
                  full_converted_frame_files_written=0, started=started, finished=time.time())
    save_json(folder / "source.json", result)
    save_json(folder / "progress.json", dict(phase="labels_ready", frames=len(observations),
              used_unique_actions=result["used_unique_actions"], updated=time.time()))
    print(json.dumps({k:result[k] for k in ("frames", "used_unique_actions", "shard_bytes", "replay_sha256")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    args = parser.parse_args()
    run(args.run_dir, args.episode)
