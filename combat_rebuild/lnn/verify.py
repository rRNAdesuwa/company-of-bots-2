"""Check a frozen LTC checkpoint against complete held-out observation windows."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from ..actions import DECODER, OPS
from ..bindings import FrameReader
from .corpus import SEED, digest, save_json
from .features import read_observation
from .policy import ReplayPolicy, load_checkpoint
from .train import collate, load_data


def average_precision(truth, scores):
    """Integrate the precision/recall staircase, grouping tied scores."""
    order = np.argsort(-scores, kind="stable")
    y, s = truth[order], scores[order]
    end = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    hits = np.cumsum(y)[end]
    return float(np.sum(np.diff(hits, prepend=0) * hits / (end+1)) / hits[-1])


def check_decision(d, frame, owner):
    if d is None:
        return
    keys = {(c["kind"], c["runtime_id"]):c for c in frame["bindings"]["candidates"]}
    op, kind = d["opcode"], d["target_kind"]
    actor_kind = DECODER.actor_kind_for_opcode(op)
    if keys[actor_kind, d["actor_id"]]["known_relation"] != "own":
        raise ValueError("Unbound actor")
    if kind in ("entity", "squad"):
        target = keys["point" if op == 42 else kind, d["target_id"]]
        if target["known_relation"] not in ("own", "visible_foreign", "public_point"):
            raise ValueError("Unbound target")
    if kind == "position" and not np.isfinite(d["position"]).all():
        raise ValueError("Non-finite target position")
    DECODER.decode_policy_action(opcode=op, player_id=owner, actor_kind=actor_kind, actor_id=d["actor_id"],
        target_kind=kind, target_id=d["target_id"], position=d["position"], blueprint_symbol=d["argument_symbol"],
        direction_bin=d.get("direction_bin"), queued=d["queued"], count=d.get("count", 1),
        queue_index=d.get("queue_index"), movement_variant=d.get("movement_variant", "move"))


@torch.inference_mode()
def verify(run, directory):
    torch.set_num_threads(2)
    checkpoint = directory / "best.pt"
    metrics = json.loads((directory / "metrics.json").read_bytes())
    if digest(checkpoint) != metrics["best_sha256"]:
        raise ValueError("Weight digest changed")
    model = load_checkpoint(checkpoint)
    corpus = json.loads((run / "corpus.json").read_bytes())
    data, _ = load_data(run)
    test = data["test"]
    test_games = [g for g in corpus["games"] if g["split"] == "test"]
    # Several different commands can follow the very same observed state.
    presence, scores = [], []
    for first in range(0, len(test), 32):
        g, u, bp, dt, _, y, _ = collate(test[first:first+32], "cpu")
        x = model.encode(g, u, bp, dt)
        prob, _, _ = model.choices(x)
        present = torch.zeros_like(prob, dtype=torch.bool)
        present[y[:, 0], y[:, 2]] = True
        presence.append(present.numpy())
        scores.append((x["event"].sigmoid()[:, None] * prob).numpy())
    presence, scores = np.concatenate(presence), np.concatenate(scores)
    ranked = {str(op):dict(positive_frames=int(presence[:,i].sum()),
                           prevalence=float(presence[:,i].mean()),
                           average_precision=average_precision(presence[:,i], scores[:,i]))
              for i,op in enumerate(OPS) if presence[:,i].any()}
    greedy, sampled, example = Counter(), Counter(), []
    max_state_error, max_probability_error, max_time_effect = 0., 0., 0.
    # Re-read the signed original frames, passing each new observation to the deployed policy method.
    for j, game in enumerate(test_games[:3]):
        root = Path(game["compact"])
        reader = FrameReader(root)
        index = [json.loads(line) for line in (root / "INDEX.jsonl").read_bytes().splitlines()]
        owner = reader.start["binding"]["observer"]
        for w, start in enumerate(game["window_starts"]):
            t = corpus["sequence_length"]
            record = test[j * corpus["windows_per_game"] + w]
            g, u, bp, dt, *_ = collate([record], "cpu")
            x = model.encode(g, u, bp, dt)
            expected_events = x["event"].sigmoid()
            _, expected_op, expected_actor = model.choices(x)
            no_time = model.encode(g, u, bp, torch.zeros_like(dt))["last"]
            max_time_effect = max(max_time_effect, (x["last"] - no_time).abs().max().item())
            prefix = model.encode(g[:, :-1], u[:, :-1], bp[:, :-1], dt[:, :-1])
            torch.testing.assert_close(prefix["actor"], x["actor"][:-1], atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(prefix["opcode"], x["opcode"][:-1], atol=2e-5, rtol=1e-5)
            policy = ReplayPolicy(model)
            draw = ReplayPolicy(model, 1., SEED + j * corpus["windows_per_game"] + w)
            for t_idx, entry in enumerate(index[start:start+t]):
                frame = read_observation(reader, entry)
                result = policy.observe(frame, game["key"])
                proposal = draw.observe(frame, game["key"])
                for item, counts in [(result, greedy), (proposal, sampled)]:
                    d = item["decision"]
                    check_decision(d, frame, owner)
                    counts[str(d["opcode"]) if d else "no_command"] += 1
                max_probability_error = max(max_probability_error,
                                            abs(result["action_probability"] - expected_events[t_idx].item()))
                d = result["decision"]
                if d:
                    candidate = frame["bindings"]["candidates"][expected_actor[t_idx]]
                    if d["opcode"] != OPS[expected_op[t_idx]] or d["actor_id"] != candidate["runtime_id"]:
                        raise ValueError("Offline batch and streaming choices differ")
                if len(example) < 8:
                    example.append(dict(game=game["key"], frame_index=entry["index"], **proposal))
            max_state_error = max(max_state_error, (policy.state - x["last"]).abs().max().item())
    if max_state_error > 2e-5 or max_probability_error > 2e-5 or max_time_effect <= 1e-5:
        raise ValueError("Continuous-time or streaming checkpoint check failed")
    out = dict(checkpoint_sha256=digest(checkpoint), cpu_reloaded=True,
               tested_games=3, original_frames_replayed=sum(greedy.values()), greedy_decodes=dict(greedy),
               seeded_sample_decodes=dict(sampled), example_sampled_decisions=example, no_game_commands_sent=True,
               streaming_vs_batch_event_max_abs=max_probability_error, streaming_vs_batch_state_max_abs=max_state_error,
               zeroing_intervals_state_max_abs_change=max_time_effect, prefix_causality_test_passed=True,
               multi_opcode_test_frames=int((presence.sum(1) > 1).sum()), test_frames=len(presence),
               macro_frame_average_precision=float(np.mean([v["average_precision"] for v in ranked.values()])),
               macro_constant_score_average_precision=float(np.mean([v["prevalence"] for v in ranked.values()])),
               frame_opcode_ranking=ranked,
               source_sha256={p.name:digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    save_json(directory / "verification.json", out)
    print(json.dumps({k:v for k,v in out.items() if k not in
          ("example_sampled_decisions", "frame_opcode_ranking", "source_sha256")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    verify(args.run, args.model)
