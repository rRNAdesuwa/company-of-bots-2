"""Offline training only. All newly written files stay in outputs/."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

import data
from legacy import ROOT, CHECKPOINTS
from model import Unified, State, planes, intents
from sadl import sadl

from architecture import PATHS
OUT = PATHS["output"]


def action_features(d):
    ma, mi, pt = d["choice"].unbind(-1)
    def indicator(y, size):
        return (y[:, None] == torch.arange(size, device=y.device)).float()
    target = (indicator(pt, d["pf"].size(1)).unsqueeze(-1)*d["pf"]).sum(1)
    return torch.cat((indicator(ma, 19), indicator(mi, 12), target,
                      (2*d["gates"]-1)*d["gmask"]), -1)


@torch.no_grad()
def prepare(net, d):
    """Frozen native features, unrolled causally from logged incoming hidden states."""
    hm, hs = d["hm"], d["hs"]
    frames = []
    for t in range(3):
        field, prior = net.preprocess(d["mx"][:, t], d["sx"][:, t], hm, hs, d["dt"][:, t])
        hm, hs = field[:, 100:164], field[:, 164:]
        frames.append(field)
        if t == 0:
            d["prior"] = prior
            d["point_prior"] = net.base.points(hs, d["pf"])
    d["field"] = torch.stack(frames, 1)
    d["action"] = action_features(d)
    return d


def distributions(policy, d):
    """Masked categorical log probabilities and gate logits using native temperatures."""
    cat = []
    for i, (logit, key) in enumerate(zip(
            (policy.macro[:, :19], policy.micro[:, :12], policy.point), ("m", "s", "p"))):
        mask = d[key+"mask"]
        score = (logit + d[key+"bias"]).masked_fill(~mask, -1e9)
        score = (score-score.amax(1, keepdim=True))/d["temp"][:, i:i+1].clamp_min(.05)
        score = score.clamp_min(-40).masked_fill(~mask, -1e9)
        # The no-candidate row has zero loss and no action.
        cat.append(F.log_softmax(score, -1).masked_fill(~mask, -1e9))
    gates = policy.macro[:, 19:22] + policy.macro.new_tensor([0, -.6, .25])
    gates = (gates / d["temp"][:, 3:4].clamp_min(.05)).clamp(-20, 20)
    return cat, gates


def log_probs(policy, d):
    cat, gates = distributions(policy, d)
    selected = d["choice"]
    valid = selected >= 0
    lp = torch.stack([x.gather(1, y[:, None].clamp_min(0)).squeeze(1)
                      for x, y in zip(cat, selected.unbind(-1))], -1)
    lp = torch.where(valid, lp, 0.)
    lg = -F.binary_cross_entropy_with_logits(gates, d["gates"], reduction="none")
    lg = (lg * d["gmask"]).sum(-1, keepdim=True)
    return torch.cat((lp, lg), -1), torch.cat((valid, d["gmask"].any(-1, keepdim=True)), -1)


def ppo(policy, d, advantage, returns, clip=.2):
    """Four separately clipped factors, joint active gates. Caller supplies on-policy data."""
    lp, active = log_probs(policy, d)
    ratio = (lp - d["old_logp"].detach()).clamp(-4, 4).exp()
    adv = advantage.detach().reshape(-1, 1)
    surr = torch.minimum(ratio*adv, ratio.clamp(1-clip, 1+clip)*adv)
    surr = torch.maximum(surr, torch.where(adv < 0, 3*adv, -torch.inf))
    actor = -(surr * active).sum()/active.sum().clamp_min(1)
    return actor + .5*F.mse_loss(policy.value, returns.detach())


def imitation(policy, d):
    lp, active = log_probs(policy, d)
    return -(lp.sum(0) / active.sum(0).clamp_min(1)).sum()


def language_loss(logits, reply):
    live = reply >= 0
    bits = planes(reply)
    loss = F.binary_cross_entropy_with_logits(logits[:, :-1, :8], bits, reduction="none")
    n = live.sum(1, keepdim=True)
    pos = torch.arange(logits.size(1), device=reply.device)
    stop = F.binary_cross_entropy_with_logits(logits[:, :, 8], (pos == n).float(),
                                               reduction="none")
    return (loss.mean(-1)*live).sum()/live.sum().clamp_min(1) + (
        stop*(pos <= n)).sum()/(n+1).sum()


def current(seq):
    return State(*(x[:, 0] for x in seq))


def actor_args(net, d):
    return net.action(d["previous"]), d["prior"], d["pf"], d["point_prior"]


def objective(net, d, multimodal=True, supply_weight=.3, rl=None):
    seq = net.online.sequence(d["field"], d["dt"])
    state = current(seq)
    z = state.z
    with torch.no_grad():
        tgt = net.target.sequence(d["field"][:, :2], d["dt"][:, :2]).z[:, 1]
    world = F.mse_loss(net.predict(z, d["action"]), tgt)
    demand, supply, stats = sadl(seq.h.flatten(0, 1), seq.z.flatten(0, 1))
    local, goal = intents(z, seq.z[:, 1], seq.z[:, 2])
    args = actor_args(net, d)
    inv = net.actor(z, local, *args)
    future = net.actor(z, goal, *args)

    # Same sequence lengths, matrix operations and actor supervision budget in both arms.
    # On control rows use another goal call instead of teaching random commands at zero delta.
    cmd, question, reply = (d[k] for k in ("command", "question", "reply"))
    if not multimodal:
        cmd, question, reply = (torch.full_like(x, -1) for x in (cmd, question, reply))
    heard = net.online.listen(state, cmd)
    text_delta = heard.z-z
    if not multimodal:
        text_delta = text_delta + d["has_command"][:, None]*goal
    direct = net.actor(z, text_delta, *args)
    motor = sum(imitation(p, d) for p in (inv, future, direct))/3
    value = F.smooth_l1_loss(direct.value, d["value_target"])
    asked = net.online.listen(state, question)
    prompt_h = torch.where(d["ack"][:, None], heard.h, asked.h)
    prompt = State(prompt_h, net.online.latent(prompt_h), state.drive)
    lm = language_loss(net.byte_logits(net.online.listen(prompt, reply, trace=True)), reply)
    loss = world + 2*demand + supply_weight*supply + motor + .1*value + 4*float(multimodal)*lm
    if rl is not None:
        loss = loss + ppo(direct, d, **rl)
    return loss, {"loss": loss, "mse": world, "motor": motor, "lm": lm,
                  "S": supply, "k": stats["supply"], "q": stats["demand"]}


def fit(net, dataset, steps, seed, batch=64, multimodal=True, supply_weight=.3, verbose=True):
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),
                            lr=.003, weight_decay=.001, foreach=True)
    net.train()
    start = perf_counter()
    log = []
    for i in range(steps):
        ids = torch.randint(len(dataset["mx"]), (batch,), generator=rng)
        d = data.select(dataset, ids)
        opt.zero_grad(set_to_none=True)
        loss, stats = objective(net, d, multimodal, supply_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
        opt.step()
        net.update_target()
        if i == 0 or (i+1) % 100 == 0 or i+1 == steps:
            row = {k: round(float(v.detach()), 6) for k, v in stats.items()}
            row.update(step=i+1, elapsed=round(perf_counter()-start, 2))
            if verbose:
                print(row, flush=True)
            log.append(row)
    net.eval()
    return log


def make_set(net, n, seed, path=None, real_n=0):
    batch = data.synthetic(n, seed)
    info = None
    if path:
        obs, info = data.real(path, seed, real_n or None)
        if net.meta and info["faction"] != net.meta.faction:
            raise ValueError("trajectory and checkpoint factions differ")
        batch = data.combine(batch, obs)
    # Limit peak memory of the 20-point native features.
    chunks = [prepare(net, data.select(batch, slice(i, i+256))) for i in range(0, len(batch["mx"]), 256)]
    return data.combine(*chunks), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--traj", type=Path)
    ap.add_argument("--warm", type=Path, default=CHECKPOINTS / "soviet_lnn_moe.bin")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    net = Unified(args.warm)
    dataset, info = make_set(net, 2048, args.seed, args.traj, 768)
    print(net.meta, info)
    fit(net, dataset, args.steps, args.seed)
    OUT.mkdir(exist_ok=True)
    torch.save(net.state_dict(), OUT / "trained.pt")


if __name__ == "__main__":
    main()
