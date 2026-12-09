"""Train and evaluate a liquid RTS policy on disjoint replay sequences."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..actions import OPS
from .corpus import SEED, digest, save_json
from .features import CANDIDATE_NAMES, GLOBAL_NAMES, TICKS_PER_SECOND, WORLD_SCALE
from .policy import CATALOGUE_PATH, SCHEMA, LiquidPolicy, load_checkpoint


@dataclass
class Window:
    g: np.ndarray
    units: np.ndarray
    bp: np.ndarray
    seconds: np.ndarray
    events: np.ndarray
    labels: np.ndarray
    positions: np.ndarray


def load_data(run):
    meta = json.loads((run / "features.json").read_bytes())
    corpus = json.loads((run / "corpus.json").read_bytes())
    if (meta["corpus_sha256"] != digest(run / "corpus.json") or
            meta["bp_table_sha256"] != digest(CATALOGUE_PATH)):
        raise ValueError("Source manifest or public blueprint vocabulary changed")
    records = meta["records"]
    if [(r["key"], r["split"]) for r in records] != [(g["key"], g["split"]) for g in corpus["games"]]:
        raise ValueError("Encoded games differ from the registered split")
    names = set()
    for record in records:
        if record["split"] == "train":
            with np.load(run / "features" / (record["key"] + ".npz"), allow_pickle=False) as payload:
                names.update(payload["templates"].tolist())
    templates = sorted(names)
    vocabulary = {s:i for i,s in enumerate(templates)}
    splits = {name:[] for name in ("train", "validation", "test")}
    length = corpus["sequence_length"]
    for record in records:
        path = run / "features" / (record["key"] + ".npz")
        if digest(path) != record["sha256"]:
            raise ValueError("Feature shard changed: " + str(path))
        with np.load(path, allow_pickle=False) as z:
            g, units, bp, offsets, ticks, events = [z[k] for k in ("global_x", "units", "bp", "offsets", "ticks", "events")]
            raw, positions, local = z["labels"], z["positions"], z["templates"].tolist()
        op = np.asarray([OPS.index(json.loads(s)["opcode"]) for s in local], dtype=np.int64)
        var = np.asarray([vocabulary.get(s, -1) for s in local], dtype=np.int64)
        # Unknown held-out variants still contribute to opcode and actor evaluation.
        labels = np.column_stack((raw[:, :2], op[raw[:, 2]], var[raw[:, 2]], raw[:, 3:])).astype(np.int64)
        for start in range(0, len(g), length):
            end = start + length
            n = int(np.diff(offsets[start:end+1]).max())
            u = np.zeros((length, n, units.shape[-1]), dtype=np.float32)
            b = np.zeros((length, n), dtype=np.int32)
            for j in range(length):
                lo, hi = offsets[start+j:start+j+2]
                u[j, :hi-lo] = units[lo:hi]
                b[j, :hi-lo] = bp[lo:hi]
            take = (labels[:, 0] >= start) & (labels[:, 0] < end)
            y = labels[take].copy()
            y[:, 0] -= start
            dt = np.diff(ticks[start:end], prepend=ticks[start]).astype(np.float32) / TICKS_PER_SECOND
            if len(dt) != length or np.any(dt < 0):
                raise ValueError("Broken sequence boundary")
            splits[record["split"]].append(Window(g[start:end], u, b, dt, events[start:end], y, positions[take]))
    return splits, templates


def collate(windows, device):
    b, t = len(windows), len(windows[0].g)
    c = max(w.units.shape[1] for w in windows)
    units = np.zeros((b, t, c, len(CANDIDATE_NAMES)), dtype=np.float32)
    bp = np.zeros((b, t, c), dtype=np.int32)
    labels = []
    for i, w in enumerate(windows):
        n = w.units.shape[1]
        units[i, :, :n], bp[i, :, :n] = w.units, w.bp
        row = w.labels.copy()
        row[:, 0] += i*t
        labels.append(row)
    def tensor(value):
        return torch.from_numpy(value).to(device)
    return (tensor(np.stack([w.g for w in windows])), tensor(units), tensor(bp).long(),
            tensor(np.stack([w.seconds for w in windows])), tensor(np.stack([w.events for w in windows])).flatten().float(),
            tensor(np.concatenate(labels)), tensor(np.concatenate([w.positions for w in windows])))


def masked_mean(values):
    return values.sum() / max(1, values.numel())


def batch_pass(model, data, op_weights):
    global_x, units, bp, dt, events, y, positions = data
    x = model.encode(global_x, units, bp, dt)
    event_loss = F.binary_cross_entropy_with_logits(x["event"], events)
    if not len(y):
        return event_loss, x, {}
    frame, actor, op, variant, target, direction = y.T
    actor_loss = F.cross_entropy(x["actor"][frame], actor, reduction="none")
    op_logits = x["opcode"][frame, actor]
    op_loss = F.cross_entropy(op_logits, op, reduction="none")
    # Validation/test can contain typed argument combinations absent from the training vocabulary.
    known = (variant >= 0) & x["variant_ok"][frame, actor, variant.clamp_min(0)]
    f, a, o, v, dest, angle = (z[known] for z in (frame, actor, op, variant, target, direction))
    variant_logits = model.variant_logits(x, f, a, o)
    variant_loss = F.cross_entropy(variant_logits, v, reduction="none")
    goal = model.goal_features(x, f, a, v)
    pointer = dest >= 0
    target_logits = model.target_logits(x, f[pointer], a[pointer], v[pointer], goal[pointer])
    target_loss = F.cross_entropy(target_logits, dest[pointer], reduction="none")
    ground = model.variant_route[v] == 1
    pos_hat = model.position(x, f[ground], a[ground], goal[ground])
    truth_pos = positions[known][ground]
    pos_loss = F.smooth_l1_loss(pos_hat, truth_pos, beta=.08, reduction="none").sum(-1)
    oriented = angle >= 0
    direction_logits = model.direction(goal[oriented])
    direction_loss = F.cross_entropy(direction_logits, angle[oriented], reduction="none")
    weighted_op = (op_loss * op_weights[op]).sum() / op_weights[op].sum()
    loss = (event_loss + actor_loss.mean() + weighted_op + masked_mean(variant_loss)
            + .65 * masked_mean(target_loss) + 2 * masked_mean(pos_loss) + .25 * masked_mean(direction_loss))
    part = dict(known=known, teacher_op=op_logits.argmax(-1), actor_nll=actor_loss, op_nll=op_loss,
                v_correct=variant_logits.argmax(-1) == v, v_nll=variant_loss,
                target_correct=target_logits.argmax(-1) == dest[pointer], target_nll=target_loss,
                direction_correct=direction_logits.argmax(-1) == angle[oriented], direction_nll=direction_loss,
                pos_error=(pos_hat[:, [0,2]] - truth_pos[:, [0,2]]).norm(dim=-1) * WORLD_SCALE,
                origin_error=(x["units"][f[ground], a[ground], :2] - truth_pos[:, [0,2]]).norm(dim=-1) * WORLD_SCALE,
                pos_loss=pos_loss)
    return loss, x, part


def classification(cm):
    support = cm.sum(1)
    pred = cm.sum(0)
    hits = np.diag(cm)
    recall = hits / np.maximum(support, 1)
    f1 = 2 * hits / np.maximum(support + pred, 1)
    present = support > 0
    return dict(opcode_accuracy=float(hits.sum() / support.sum()), macro_recall=float(recall[present].mean()),
                macro_f1=float(f1[present].mean()), represented_opcodes=int(present.sum()),
                by_opcode={str(op):dict(n=int(n), predicted=int(p), recall=float(r), f1=float(s))
                           for op,n,p,r,s in zip(OPS, support, pred, recall, f1) if n or p})


@torch.inference_mode()
def evaluate(model, windows, batch_size, op_weights, priors, device):
    model.eval()
    cm = np.zeros((len(OPS), len(OPS)), dtype=np.int64)
    totals = Counter()
    sums = Counter()
    for start in range(0, len(windows), batch_size):
        data = collate(windows[start:start+batch_size], device)
        _, x, p = batch_pass(model, data, op_weights)
        events, y = data[4:6]
        totals["frames"] += len(events)
        sums["event_correct"] += ((x["event"] >= 0) == events.bool()).sum().item()
        sums["event_nll"] += F.binary_cross_entropy_with_logits(x["event"], events, reduction="sum").item()
        if not len(y):
            continue
        f, a, op = y[:, :3].T
        op_prob, op_hat, actor_hat = model.choices(x)
        cm += torch.bincount(op * len(OPS) + op_hat[f], minlength=len(OPS)**2).reshape(len(OPS), -1).cpu().numpy()
        totals["labels"] += len(y)
        totals["known"] += p["v_correct"].numel()
        totals["pointer"] += p["target_correct"].numel()
        totals["oriented"] += p["direction_correct"].numel()
        totals["ground"] += p["pos_error"].numel()
        values = dict(marginal_nll=-op_prob[f, op].clamp_min(1e-10).log(), actor_correct=actor_hat[f]==a,
                      joint_correct=(actor_hat[f]==a) & (op_hat[f]==op), teacher_op_correct=p["teacher_op"]==op)
        values.update({k:v for k,v in p.items() if k not in ("known", "teacher_op")})
        names = list(values)
        sums.update(dict(zip(names, torch.stack([v.sum() for v in values.values()]).double().cpu().tolist())))
    n, m = totals["labels"], totals["frames"]
    if not n:
        raise ValueError("No command labels in evaluation partition")
    def mean(key, count):
        return sums[key] / totals[count] if totals[count] else None
    base = np.zeros_like(cm)
    base[:, np.argmax(priors)] = cm.sum(1)
    majority = classification(base)
    selection = ((sums["actor_nll"] + sums["op_nll"] + sums["v_nll"] + sums["target_nll"]
                  + sums["direction_nll"] + 2 * sums["pos_loss"]) / n + sums["event_nll"] / m)
    return dict(**classification(cm), counts=dict(totals), selection_loss=selection,
                opcode_nll=sums["marginal_nll"]/n, majority_opcode=OPS[int(np.argmax(priors))],
                majority_accuracy=majority["opcode_accuracy"], majority_macro_recall=majority["macro_recall"],
                majority_macro_f1=majority["macro_f1"], frequency_baseline_nll=float(-cm.sum(1) @ np.log(priors) / n),
                actor_accuracy=sums["actor_correct"]/n, joint_actor_opcode_accuracy=sums["joint_correct"]/n,
                opcode_accuracy_given_actor=sums["teacher_op_correct"]/n,
                variant_accuracy_given_actor_opcode=mean("v_correct", "known"),
                target_accuracy_given_actor_variant=mean("target_correct", "pointer"),
                xz_mean_error_world_units_given_actor_variant=mean("pos_error", "ground"),
                actor_location_baseline_xz_mean_error=mean("origin_error", "ground"),
                direction_accuracy_given_actor_variant=mean("direction_correct", "oriented"),
                event_accuracy=sums["event_correct"]/m, unseen_or_unbound_variants=n-totals["known"])


def train(run, output, epochs, batch_size, width, lr, patience, device, seed):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(seed)
    splits, templates = load_data(run)
    training = splits["train"]
    counts = np.bincount(np.concatenate([w.labels[:, 2] for w in training]), minlength=len(OPS))
    priors = (counts + .5) / (sum(counts) + .5 * len(OPS))
    weights = np.minimum(3., (max(counts) / np.maximum(counts, 1)) ** .20)
    op_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    model = LiquidPolicy(templates, width).to(device)
    first = {k:v.detach().cpu().clone() for k,v in model.liquid.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    initial = evaluate(model, splits["validation"], batch_size, op_weights, priors, device)
    best, best_epoch, steps, log = math.inf, 0, 0, []
    best_path = output / "best.pt"
    settings = dict(schema=SCHEMA, seed=seed, width=width, batch_size=batch_size, epochs=epochs,
                    patience=patience, learning_rate=lr, device=str(device), torch_version=str(torch.__version__),
                    train_windows=len(training), initialized_from_scratch=True, templates_from="train_only",
                    number_of_templates=len(templates), parameter_count=sum(p.numel() for p in model.parameters()),
                    corpus_sha256=digest(run / "corpus.json"), features_sha256=digest(run / "features.json"),
                    source_path=str(run.resolve()), selection_metric="validation joint NLL plus position and event loss",
                    gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    save_json(output / "settings.json", settings)
    print(f"Training on {len(training)} sequences with {int(sum(counts))} commands", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(training)))
        rng.shuffle(order)
        start_time = time.monotonic()
        total_loss, label_count = 0., 0
        for i in range(0, len(order), batch_size):
            data = collate([training[j] for j in order[i:i+batch_size]], device)
            optimizer.zero_grad(set_to_none=True)
            loss, _, parts = batch_pass(model, data, op_weights)
            if parts and not parts["known"].all():
                raise ValueError("A training action is outside its player-view pointer or template mask")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total_loss += loss.item()
            label_count += len(data[5])
        validation = evaluate(model, splits["validation"], batch_size, op_weights, priors, device)
        log.append(dict(epoch=epoch, train_minibatch_loss=total_loss/math.ceil(len(order)/batch_size),
                        training_labels=label_count, validation=validation, seconds=time.monotonic()-start_time))
        if not math.isfinite(validation["selection_loss"]):
            raise ArithmeticError("Non-finite validation loss")
        if validation["selection_loss"] < best:
            best, best_epoch = validation["selection_loss"], epoch
            state = dict(schema=SCHEMA, width=width, templates=templates, model=model.state_dict(),
                         global_features=GLOBAL_NAMES, candidate_features=CANDIDATE_NAMES,
                         catalogue_sha256=digest(CATALOGUE_PATH), settings=settings, epoch=epoch, optimizer_steps=steps)
            temp = best_path.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(best_path)
        save_json(output / "history.json", dict(initial_validation=initial, epochs=log, best_epoch=best_epoch))
        print(f"Epoch {epoch}: validation loss {validation['selection_loss']:.4f}, "
              f"opcode {validation['opcode_accuracy']:.3%}, actor+opcode {validation['joint_actor_opcode_accuracy']:.3%}, "
              f"{log[-1]['seconds']:.1f}s", flush=True)
        if epoch - best_epoch >= patience:
            break
    selected = load_checkpoint(best_path, device)
    liquid_changes = {k:float((v.detach().cpu() - first[k]).abs().max()) for k,v in selected.liquid.named_parameters()}
    if not all(v > 0 and math.isfinite(v) for v in liquid_changes.values()):
        raise ArithmeticError("A liquid cell parameter tensor did not update")
    check = evaluate(selected, splits["validation"], batch_size, op_weights, priors, device)
    if not math.isclose(check["selection_loss"], best, abs_tol=1e-5, rel_tol=1e-5):
        raise ValueError("Reloaded validation score differs from selected weights")
    test = evaluate(selected, splits["test"], batch_size, op_weights, priors, device)
    result = dict(completed=True, epochs_run=len(log), optimizer_steps=steps, selected_epoch=best_epoch,
                  selected_checkpoint_steps=best_epoch*math.ceil(len(training)/batch_size), best_sha256=digest(best_path),
                  validation_reproduced_on_reload=True, liquid_parameter_max_changes=liquid_changes,
                  validation=check, test=test, live_model_vs_game_ai_matches=0)
    save_json(output / "metrics.json", result)
    print(f"Selected epoch {best_epoch}. Test opcode {test['opcode_accuracy']:.3%}, "
          f"train-majority baseline {test['majority_accuracy']:.3%}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.run, args.output, args.epochs, args.batch_size, args.width, args.lr, args.patience,
          torch.device(args.device), args.seed)
