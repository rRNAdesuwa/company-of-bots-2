"""Two fixed warm starts. Optimization sees the six training games only."""
import argparse
import json
import random
import time

import cpu4
import torch
from torch.nn import functional as F

from data import select
from duplex import Duplex, SILENT, SPEAK, CONTINUE, YIELD_BARGE_IN, PIVOT_ACK
from fit_stream import Grounding, language, restore
from polish import calibration_set, references_all, rich_class
from replay import PUB, DIR, ROOT, CORPUS, dataset, groups, sha, write
from stream import Frame, packets, categorical

from architecture import SPEC, PATHS

DEST = PATHS["phase3"]
WORK = PATHS["output"] / "phase3"
SEEDS = tuple(SPEC["seeds"])
STAGES = SPEC["stages"]


def training_inputs(seed):
    # Same 184 commands. Distractors at random message boundaries, no test paraphrases.
    rng = random.Random(seed)
    left = ("", "", "咱们", "那个", "现在", "这时候", "我觉得", "喂，", "兄弟们，",
            "不好意思，", "各位，", "抓紧，", "你看", "再来一次，", "注意了，", "我说，")
    right = ("", "", "呀", "吧", "呗", "行吗", "兄弟", "怎么样", "，谢谢", "啊",
             "有空吗", "啊，拜托了", "好吗", "，赶紧的", "，有人吗", "，这边等着呢")
    rows = [p for row in groups("反馈训练.txt") for p in row]
    bank = [rng.choice(left)+s+rng.choice(right) if i else s
            for i in range(32) for s in rows]
    return packets(bank).reshape(32, len(rows), -1, 3), sorted(set(bank))


def warm(seed):
    baseline = json.loads((PUB/"metrics.json").read_text(encoding="utf8"))
    path = DIR/f"closed_{seed}.pt"
    assert sha(path) == baseline["runs"][path.stem]["weights"]
    if seed == 42:
        path = PUB/"inference.pt"
        assert sha(path) == baseline["calibration"]["weights"]
    parent = restore(path)
    net = Duplex()
    missing, extra = net.load_state_dict(parent.state_dict(), strict=False)
    assert not extra and all(k.startswith(("control.", "actor.gain.")) for k in missing)
    return net, sha(path)


def examples(aux, pool, bank, n):
    rows, labels, axes, phrases = [], [], [], []
    for axis, ids, y, lo, hi in aux.ind:
        if len(ids):
            ix = ids[aux.draw(len(ids), n)]
            rows.append(ix)
            labels.append(y[ix])
            axes.append(torch.full_like(ix, axis))
            phrases.append(lo+aux.draw(hi-lo, n))
    words = torch.cat(phrases)
    raw = bank[aux.draw(len(bank), len(words)), words]
    return select(pool, torch.cat(rows)), raw, torch.cat(axes), torch.cat(labels)


def grounded(net, pool, aux, bank):
    d, raw, axis, y = examples(aux, pool, bank, 12)
    s = net.observe(d)
    cut = 1+int(aux.draw(5, 1))
    # Random FIR resets augment starts after dropped packets during sensor training.
    if int(aux.draw(4, 1)) == 0:
        stats = None
        for x in raw.split(1, dim=1):
            stats = net.accumulate(x, stats)
            stats = (torch.zeros_like(stats[0]), *stats[1:])
    else:
        stats = net.accumulate(raw[:, :cut])
        stats = net.accumulate(raw[:, cut:], stats)
    cue = net.intent(s, stats)
    age = torch.rand((len(y), 1), generator=aux.rng)*11
    active = cue*(-age/24).exp()
    p = net.actor(s.z, active, net.action(d["previous"]), d)
    with torch.no_grad():
        idle = net.actor(s.z, 0*s.z, net.action(d["previous"]), d)
        old = categorical(idle, d, temperature=.55)
    loss = 0.
    for j, new in enumerate(categorical(p, d, temperature=.55)):
        mask = axis == j
        loss = loss-new[mask, y[mask]].sum()/len(y)
        # Keep unrequested factors stable. In particular a point request should
        # not displace the current order and destroy the candidate association.
        kl = ((old[j]-new)*old[j].exp()).sum(1)
        loss = loss+.36*(kl*(~mask)).mean()
    return loss+.00008*sum(q.square().mean() for q in p[:3])


def turn_batch(net, d, raw, straight):
    n = len(raw)
    state = net.observe(d)
    stats = net.accumulate(raw[:, :2])
    preview = net.integrate(state, stats, dt=torch.rand(n, 1)*.4)
    stats = net.accumulate(raw[:, 2:], stats)
    cue = net.intent(state, stats)
    arrival = torch.rand(n, 1) < .48
    final = arrival & (torch.rand(n, 1) < .45)
    opened = (~final) & (arrival | (torch.rand(n, 1) < .3))
    busy = torch.rand(n, 1) < .5
    ready = torch.rand(n, 1) < .75
    slow = cue*(final | (torch.rand(n, 1) < .5))
    mem, p, ix, post, _ = net.decide(state, slow, d["previous"], d, straight)
    valid = torch.rand(n, 1) < .86
    act = mem.prev*valid
    # Offline supervision only. A silent/no-candidate example can have the
    # same transport signals as a valid proactive comment.
    target = torch.where(ready & valid, SPEAK, SILENT)
    target = torch.where(busy, CONTINUE, target)
    target = torch.where(opened, SILENT, target)
    target = torch.where(final, PIVOT_ACK, target)
    target = torch.where(busy & arrival, YIELD_BARGE_IN, target)
    flags = torch.cat((ready, busy, arrival, opened, final), 1).float()
    z = torch.where(arrival | opened, preview.z, slow)
    logits = net.turn(post, z, act, flags)
    return F.cross_entropy(logits, target[:, 0]), (logits.argmax(1) == target[:, 0]).float().mean()


def optimize(net, modules, steps, start_lr, objective, stage):
    params = [p for mod in modules for p in mod.parameters()]
    net.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    optim = torch.optim.AdamW(params, lr=start_lr, foreach=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=start_lr*.08)
    start = time.perf_counter()
    losses = []
    for i in range(steps):
        optim.zero_grad(set_to_none=True)
        loss = objective(i)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True)
        optim.step()
        sched.step()
        losses.append(loss.item())
        if (i+1)%300 == 0 or i+1 == steps:
            print(stage, i+1, sum(losses[-50:])/min(i+1, 50), round(time.perf_counter()-start, 2), flush=True)
    net.requires_grad_(True)
    net.target.requires_grad_(False)
    net.base.requires_grad_(False)
    return dict(steps=steps, first=losses[0], mean_last50=sum(losses[-50:])/min(steps, 50),
                parameters=sum(p.numel() for p in params), lr=start_lr)


def fit(seed, pool):
    torch.manual_seed(seed)
    net, parent = warm(seed)
    net.actor.floor = 0.
    net.actor.calibrated = False
    aux = Grounding(pool, seed)
    bank, phrases = training_inputs(seed)
    log = dict(seed=seed, parent=parent, train_n=len(pool["tick"]), training_strings=len(phrases))
    with torch.no_grad():
        pred = net.value(net.observe(pool).z).flatten()
        gain = (pred @ pool["value_target"])/(pred @ pred)
        log["value_gain"] = float(gain)
        for p in net.value[-1].parameters():
            p.mul_(gain)
    log["sensor"] = optimize(net, (net.sensory, net.hear), *STAGES["sensor"],
                             lambda i: grounded(net, pool, aux, bank), "sensor")
    # Learn continuous per-factor residual strengths from the same grounded
    # interventions. No category or target reaches the runtime.
    gain = net.actor.gain
    torch.nn.init.zeros_(gain.bias)
    def calibrate_gain(i):
        d, raw, axis, y = examples(aux, pool, bank, 14)
        state = net.observe(d)
        slow = net.listen(state, raw)*torch.exp(-torch.rand(len(raw), 1)*.7)
        logits = gain(slow)
        requested = (axis[:, None] == torch.arange(3)).float()
        loss = F.binary_cross_entropy_with_logits(logits, requested)
        policy = net.actor(state.z, slow, net.action(d["previous"]), d)
        for j, scores in enumerate(categorical(policy, d, temperature=.55)):
            valid = axis == j
            loss = loss-.2*scores[valid, y[valid]].sum()/len(y)
        return loss
    log["gain"] = optimize(net, (gain,), *STAGES["gain"], calibrate_gain, "gain")
    def control(i):
        b, raw, _, _ = examples(aux, pool, bank, 18)
        return turn_batch(net, b, raw, False)[0]
    log["turn"] = optimize(net, (net.control,), *STAGES["turn"], control, "turn")

    h, z, labels = calibration_set(net, pool)
    with torch.no_grad():
        extra = []
        for _ in range(100):
            b, raw, _, _ = examples(aux, pool, bank, 32)
            mem, _, ix, post, _ = net.tick(b, raw=raw)
            extra.append((post.h, post.z, rich_class(b, ix, mem.prev)))
        h, z, labels = (torch.cat(t) for t in zip((h, z, labels), *extra))
    refs = packets(references_all())
    counts = torch.bincount(labels, minlength=len(refs))
    steps, rate = STAGES["narration"]
    weights = counts[labels].float()**(-.56)
    indices = torch.multinomial(weights, steps*128, replacement=True, generator=aux.rng).view(steps, -1)
    def commentary(i):
        ids = indices[i]
        post = Frame(h[ids], z[ids], None)
        return language(net, post, refs[labels[ids]])
    log["narration"] = optimize(net, (net.voice,), steps, rate, commentary, "narration")
    log["classes"] = counts.tolist()

    # Final invariance pass. The group variance is within each independently
    # drawn command family. Only the sensor and continuous gains are adapted.
    torch.manual_seed(seed+501)
    aux = Grounding(pool, seed+501)
    net.actor.floor = .5
    def adapt(i):
        b, raw, axis, y = examples(aux, pool, bank, 12)
        state = net.observe(b)
        cue = net.listen(state, raw)
        active = cue*torch.exp(-torch.rand(len(y), 1)*.8)
        p = net.actor(state.z, active, net.action(b["previous"]), b)
        clean = net.actor(state.z, state.z*0, net.action(b["previous"]), b)
        loss = .05*cue.view(-1, 12, 64).var(1, correction=0).mean()
        for j, (v, old) in enumerate(zip(categorical(p, b, .85), categorical(clean, b, .85))):
            match = axis == j
            loss = loss-v[match, y[match]].sum()/len(y)+.2*(((old-v)*old.exp()).sum(1)*(~match)).mean()
        return loss
    log["invariance"] = optimize(net, (net.sensory, net.hear, net.actor.gain), *STAGES["invariance"], adapt, "invariance")
    net.actor.calibrated = True
    path = DEST/("inference.pt" if seed == 42 else f"inference_{seed}.pt")
    torch.save(dict(format="MJA4", weights=net.state_dict(), faction=0, seed=seed), path)
    log["weights"] = sha(path)
    log["sources"] = {k:sha(ROOT/k) for k in ("duplex.py", "fit_duplex.py", "stream.py", "episodes.json")}
    write(DEST/f"fit_{seed}.json", log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    pool, _ = dataset(restore(PUB/"inference.pt"), "train")
    for seed in args.seeds:
        fit(seed, pool)
