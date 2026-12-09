"""Warm-start an LTC checkpoint, then commit each newly labelled game once."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from ..actions import OPS
from .corpus import SEED, digest, replace_when_ready, save_json
from .features import CANDIDATE_NAMES, TICKS_PER_SECOND
from .policy import load_checkpoint
from .train import Window, batch_pass, collate, evaluate, load_data


def live_windows(path, templates, length=8):
    vocabulary = {s:i for i,s in enumerate(templates)}
    with np.load(path, allow_pickle=False) as z:
        g, units, bp, offsets, ticks, events = [z[k] for k in ("global_x", "units", "bp", "offsets", "ticks", "events")]
        raw, positions, local = z["labels"], z["positions"], z["templates"].tolist()
    ops = np.array([OPS.index(json.loads(s)["opcode"]) for s in local], dtype=np.int64)
    ids = np.array([vocabulary.get(s, -1) for s in local], dtype=np.int64)
    known = ids[raw[:, 2]] >= 0
    unknown = Counter(local[i] for i in raw[~known, 2])
    raw, positions = raw[known], positions[known]
    labels = np.column_stack((raw[:, :2], ops[raw[:, 2]], ids[raw[:, 2]], raw[:, 3:])).astype(np.int64)
    windows = []
    if len(ticks) != len(g) or np.any(np.diff(ticks) < 0) or offsets[-1] != len(units):
        raise ValueError("Broken chronological feature shard")
    for start in range(0, len(g), length):
        end = min(start + length, len(g))
        n = int(np.diff(offsets[start:end+1]).max())
        u = np.zeros((end-start, n, len(CANDIDATE_NAMES)), dtype=np.float32)
        b = np.zeros((end-start, n), dtype=np.int32)
        for j in range(start, end):
            lo, hi = offsets[j:j+2]
            u[j-start, :hi-lo], b[j-start, :hi-lo] = units[lo:hi], bp[lo:hi]
        take = (labels[:, 0] >= start) & (labels[:, 0] < end)
        y = labels[take].copy()
        y[:, 0] -= start
        dt = np.diff(ticks[start:end], prepend=ticks[start]).astype(np.float32) / TICKS_PER_SECOND
        windows.append(Window(g[start:end], u, b, dt, events[start:end], y, positions[take]))
    return windows, dict(unknown)


def run(baseline, run_dir, episode, device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    seed = SEED + episode
    torch.manual_seed(seed)
    rng = random.Random(seed)
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / ("warmup" if episode == 0 else f"update_{episode:03d}")
    parent = baseline / "model/best.pt" if episode == 0 else (
        run_dir / ("warmup" if episode == 1 else f"update_{episode-1:03d}") / "checkpoint.pt")
    parent_sha = digest(parent)
    if episode == 0:
        expected_parent = json.loads((baseline / "model/metrics.json").read_bytes())["best_sha256"]
    else:
        expected_parent = json.loads((parent.parent / "result.json").read_bytes())["checkpoint_sha256"]
    if parent_sha != expected_parent:
        raise ValueError("Parent weights differ from their committed receipt")
    source = None
    if episode:
        source = json.loads((run_dir / f"game_{episode:03d}" / "source.json").read_bytes())
        if (not source["natural_standard_demo_verified"] or not source["closed_chain_verified"]
                or digest(Path(source["shard"])) != source["shard_sha256"]):
            raise ValueError("Unverified live training source")
    if (out / "result.json").is_file():
        receipt = json.loads((out / "result.json").read_bytes())
        if (receipt["parent_sha256"] != parent_sha or digest(out / "checkpoint.pt") != receipt["checkpoint_sha256"]
                or (source and receipt["replay_sha256"] != source["replay_sha256"])):
            raise ValueError("Conflicting completed update")
        print("This source update is already committed.", flush=True)
        return
    out.mkdir(exist_ok=True)
    # One trainer owns a stage at a time; the OS releases the lease on exit or crash.
    import msvcrt
    with (out / "writer.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if (out / "result.json").exists():
            raise RuntimeError("Another trainer just committed this update")
        state = torch.load(parent, map_location="cpu", weights_only=True)
        if source and source["replay_sha256"] in set(state.get("pilot_replays", [])):
            raise ValueError("This demonstration was already consumed")
        if source:
            old_games = json.loads((baseline / "corpus.json").read_bytes())["games"]
            if source["replay_sha256"] in {g["key"] for g in old_games}:
                raise ValueError("Live replay duplicates an archived game or holdout")
        model = load_checkpoint(parent, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        if episode:
            optimizer.load_state_dict(state["pilot_optimizer"])
        splits, templates = load_data(baseline)
        if state["templates"] != templates:
            raise ValueError("Base feature vocabulary changed")
        training = splits["train"]
        counts = np.bincount(np.concatenate([w.labels[:, 2] for w in training]), minlength=len(OPS))
        weights = np.minimum(3., (max(counts) / np.maximum(counts, 1)) ** .20)
        op_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        priors = (counts + .5) / (sum(counts) + .5 * len(OPS))
        live, unknown = live_windows(Path(source["shard"]), templates) if source else ([], {})
        if source and not any(len(w.labels) for w in live):
            raise ValueError("No registered actions in new game")
        historical = rng.sample(training, min(len(training), len(live) if source else 320))
        groups = defaultdict(list)
        for w in [*live, *historical]:
            groups[len(w.g)].append(w)
        batches = []
        for rows in groups.values():
            rng.shuffle(rows)
            batches.extend(rows[i:i+16] for i in range(0, len(rows), 16))
        rng.shuffle(batches)
        model.train()
        old_liquid = {k:v.detach().cpu().clone() for k,v in model.liquid.named_parameters()}
        last_loss = None
        def progress(phase, steps):
            save_json(out / "progress.json", dict(phase=phase, episode=episode, updated=time.time(),
                      committed_steps=0 if phase=="updating" else steps, optimizer_steps_this_process=steps,
                      total_batches=len(batches), last_loss=last_loss))
        progress("updating", 0)
        for step, batch in enumerate(batches, start=1):
            data = collate(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss, _, parts = batch_pass(model, data, op_weights)
            if parts and not parts["known"].all():
                raise ValueError("Command incompatible with current input/typed action mask")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            last_loss = loss.item()
            if not math.isfinite(last_loss):
                raise ValueError("Nonfinite incremental loss")
            if step == 1 or step % 10 == 0:
                progress("updating", step)
        changes = {k:(v.detach().cpu()-old_liquid[k]).abs().max().item()
                   for k,v in model.liquid.named_parameters()}
        if not all(math.isfinite(v) for v in changes.values()) or max(changes.values()) <= 0:
            raise ValueError("Liquid parameters did not update")
        total_steps = state.get("pilot_steps", 0) + len(batches)
        replays = [*state.get("pilot_replays", []), *([source["replay_sha256"]] if source else [])]
        state.update(model=model.state_dict(), pilot_optimizer=optimizer.state_dict(), pilot_steps=total_steps,
                     pilot_replays=replays, pilot_parent_sha256=parent_sha, pilot_lr=1e-4,
                     optimizer_steps=state.get("optimizer_steps", 0)+len(batches))
        temp = out / "checkpoint.pending"
        torch.save(state, temp)
        restored = load_checkpoint(temp, "cpu")
        if any(not torch.equal(v.detach().cpu(), restored.state_dict()[k]) for k,v in model.state_dict().items()):
            raise ValueError("Reloaded weights differ from updated network")
        saved_state = torch.load(temp, map_location="cpu", weights_only=True)
        if not saved_state["pilot_optimizer"]["state"]:
            raise ValueError("Missing optimizer continuation state")
        validation = evaluate(model, splits["validation"], 32, op_weights, priors, device)
        if not math.isfinite(validation["selection_loss"]):
            raise ValueError("Nonfinite post-update validation")
        replace_when_ready(temp, out / "checkpoint.pt")
        receipt = dict(finished=time.time(), episode=episode, parent_sha256=parent_sha,
                       replay_sha256=source["replay_sha256"] if source else None,
                       old_optimizer_restored=bool(episode), update_steps=len(batches), total_pilot_steps=total_steps,
                       historical_windows=len(historical), historical_actions=sum(len(w.labels) for w in historical),
                       fresh_frames=sum(len(w.g) for w in live), fresh_actions=sum(len(w.labels) for w in live),
                       unknown_live_templates=unknown, last_loss=last_loss, liquid_tensor_max_changes=changes,
                       validation=validation, weights_reloaded_exact=True, checkpoint_sha256=digest(out / "checkpoint.pt"),
                       stopping_point="one pass over registered windows", device=str(device))
        save_json(out / "result.json", receipt)
        progress("checkpoint_committed", len(batches))
        print(json.dumps({k:v for k,v in receipt.items() if k not in ("validation", "liquid_tensor_max_changes")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--episode", required=True, type=int, help="0 warms up on archived training windows")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run(args.baseline, args.run_dir, args.episode, torch.device(args.device))
