"""Held-out metrics. No test-time action sampling or search."""
from time import perf_counter_ns
import numpy as np
import torch

import data
from model import pack, intents
from sadl import geometry, sadl
from train import distributions, current, actor_args, prepare


def mean(x):
    return float(x.float().mean()) if x.numel() else None


def accuracy(out, d):
    logits, gates = distributions(out, d)
    result = {}
    joint = []
    valid = d["choice"] >= 0
    for i, (name, key) in enumerate(zip(("macro", "micro", "point"), ("m", "s", "p"))):
        correct = logits[i].argmax(1) == d["choice"][:, i]
        joint.append(correct)
        multi = d[key+"mask"].sum(1) > 1
        result[name] = mean(correct[valid[:, i]])
        result[name+"_multi"] = mean(correct[multi])
        result[name+"_n"] = int(valid[:, i].sum())
        result[name+"_multi_n"] = int(multi.sum())
    result["joint"] = mean(torch.stack(joint, 1).all(1)[valid.all(1)])
    result["joint_n"] = int(valid.all(1).sum())
    result["gate"] = mean(((gates >= 0) == d["gates"])[d["gmask"].bool()])
    return result


@torch.no_grad()
def evaluate(net, d):
    seq = net.online.sequence(d["field"], d["dt"])
    z = seq.z[:, 0]
    tgt = net.target.sequence(d["field"][:, :2], d["dt"][:, :2]).z[:, 1]
    pred = net.predict(z, d["action"])
    wrong = net.predict(z, d["action"].roll(1, 0))
    local, goal = intents(z, seq.z[:, 1], seq.z[:, 2])
    a = actor_args(net, d)
    _, penalty, stats = sadl(seq.h[:, 0], z)
    var = tgt.var(0, correction=0).mean()
    loss = (pred-tgt).square().mean()
    result = dict(h=geometry(seq.h[:, 0]), z=geometry(z),
                  balance={k: float(v) for k, v in stats.items()}, S=float(penalty),
                  mse=float(loss), normalized_mse=float(loss / var.clamp_min(1e-8)),
                  copy_mse=float((z-tgt).square().mean()),
                  permuted_action_mse=float((wrong-tgt).square().mean()))
    for key, delta in (("local", local), ("goal2", goal), ("no_goal", torch.zeros_like(z)),
                       ("permuted_goal", seq.z[:, 2].roll(1, 0)-z)):
        result[key] = accuracy(net.actor(z, delta, *a), d)
    return result


@torch.no_grad()
def fusion(net, n=32, variant=0, seed=19007):
    result = {}
    for lang in ("zh",):
        parts = [data.synthetic(n, seed, fixed_code=i, variant=variant)
                 for i in range(8)]
        d = prepare(net, data.combine(*parts))
        for key in ("mx", "sx", "pf", "previous", "pmask", "mmask", "smask"):
            rows = (d[key][:, 0] if key in ("mx", "sx") else d[key]).unflatten(0, (8, n))
            assert (rows == rows[:1]).all(), key
        for key in ("prior", "point_prior"):
            d[key] = d[key][:n].repeat(8, 1)
        base = net.online.observe(d["field"][:n, 0], d["dt"][:n, 0])
        state = type(base)(*(x.repeat(8, 1) for x in base))
        heard = net.online.listen(state, d["command"])
        out = net.actor(state.z, heard.z-state.z, *actor_args(net, d))
        lp, _ = distributions(out, d)
        shifts = {}
        # Toggle exactly one request, compare probability of the originally requested action.
        for i, name in enumerate(("macro", "micro", "point")):
            prob = lp[i].exp().unflatten(0, (8, n))
            target = d["choice"][:, i].view(8, n, 1)
            other = prob[torch.arange(8) ^ (4 >> i)]
            diff = (prob-other).gather(-1, target)
            shifts[name] = {"prob_delta": mean(diff), "right_direction": mean(diff > 0)}
        pred = net.generate(state, d["command"], 40)
        refs = [data.confirmation(code).encode() for code in range(8) for _ in range(n)]
        result[lang] = dict(accuracy=accuracy(out, d), shifts=shifts,
                            confirmation_exact=sum(x == y for x, y in zip(pred, refs))/len(pred),
                            first_confirmation=pred[0].decode(errors="replace"),
                            dz_rms=float((heard.z-state.z).square().mean().sqrt()),
                            example=[data.instruction(i, variant) for i in (0, 7)])
    return result


@torch.no_grad()
def answers(net, d, count=128):
    d = data.select(d, slice(0, count))
    result = {}
    state = net.online.observe(d["field"][:, 0], d["dt"][:, 0])
    for lang in ("zh",):
        for vp, alt in ((False, False), (True, False), (False, True), (True, True)):
            pairs = [data.dialogue(x, vp, alt) for x in d["mx"][:, 0]]
            prompts = pack([q for q, _ in pairs])
            preds = net.generate(state, prompts, 32)
            ok = [p == a.encode() for p, (_, a) in zip(preds, pairs)]
            examples = {}
            for p, (_, a) in zip(preds, pairs):
                examples.setdefault(a, p.decode(errors="replace"))
            valid = sum(b.decode(errors="replace").encode() == b for b in preds)
            result[pairs[0][0]] = dict(exact=sum(ok)/len(ok), n=len(ok),
                                       valid_utf8=valid, first_per_reference=examples)
    return result


def latency(fn, n=200):
    for _ in range(20):
        fn()
    samples = []
    for _ in range(n):
        t = perf_counter_ns()
        fn()
        samples.append((perf_counter_ns()-t)*1.e-6)
    return dict(median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)), n=n)


@torch.inference_mode()
def time_policy(net, d):
    one = data.select(d, slice(0, 1))
    seq = net.online.sequence(one["field"], one["dt"])
    state, endpoint = current(seq), seq.z[:, 2]

    def act():
        return net.control(state, one["previous"], one["prior"], one["pf"],
                           one["point_prior"], goal=endpoint)

    def full():
        field, prior = net.preprocess(one["mx"][:, 0], one["sx"][:, 0], one["hm"],
                                      one["hs"], one["dt"][:, 0])
        s = net.online.observe(field, one["dt"][:, 0])
        return net.control(s, one["previous"], prior, one["pf"],
                           net.base.points(field[:, 164:], one["pf"]), goal=endpoint)
    return dict(torch_cached_goal=latency(act), torch_full_goal=latency(full))
