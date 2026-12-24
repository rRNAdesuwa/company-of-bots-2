"""Paired offline optimization on identical trajectories. Never loads the test tensors."""
import argparse
from architecture import SPEC
import json
import time
import sys

import torch
from torch.nn import functional as F

from data import select
from legacy import ROOT
from model import intents
from replay import (WARM, DIR, CORPUS, SPLIT, sha, write, groups, dataset, alignment,
                    conditions, targets, spoken_class, consecutive)
from sadl import sadl
from polish import rich_class, references_all
from stream import Frame, Stream, categorical, greedy, packets


def motor_loss(p, d):
    cats = categorical(p, d)
    terms = []
    for v, label in zip(cats, d["choice"].unbind(1)):
        nll = -v.gather(1, label.clamp_min(0)[:, None]).squeeze(1)
        terms.append((nll*(label >= 0)).sum()/(label >= 0).sum().clamp_min(1))
    gate = F.binary_cross_entropy_with_logits(p.gates/d["temp"][:, 3:4], d["gates"], reduction="none")
    return sum(terms)+(gate*d["gmask"]).sum(1).mean()


def language(net, post, raw):
    logits = net.voice.teacher(post, raw)
    a, b, c = raw.unbind(-1)
    u = ((a & 15) << 12)+((b & 63) << 6)+(c & 63)-0x3000
    planes = ((u[..., None] >> torch.arange(15)) & 1).float()
    bit = F.binary_cross_entropy_with_logits(logits[:, :-1, :15], planes, reduction="none")
    pos = torch.arange(logits.size(1))
    end = (a >= 0).sum(1, keepdim=True)
    stop = F.binary_cross_entropy_with_logits(logits[:, :, 15], (pos == end).float(), reduction="none")
    return (bit.mean(2)*(a >= 0)).sum()/end.sum() + .35*(stop*(pos <= end)).sum()/(end+1).sum()


def references():
    lines = references_all()
    if any(not (0x3000 <= ord(c) < 0xb000) for line in lines for c in line):
        raise ValueError("comment outside payload range")
    return packets(lines)


class Grounding:
    def __init__(self, d, seed):
        self.rng = torch.Generator().manual_seed(seed+301)
        self.refs = references()
        self.matches = conditions(d)
        self.guides = packets([s for row in groups("攻略.txt") for s in row[1:]])
        self.commands = packets([s for row in groups("反馈训练.txt") for s in row])
        self.ind = []
        offsets = torch.tensor([0]+[len(row) for row in groups("反馈训练.txt")]).cumsum(0)
        for i, (axis, ok, a, b) in enumerate(targets(d)):
            for j, y in enumerate((a,b)):
                k = 2*i+j
                self.ind.append((axis, torch.where(ok)[0], y, int(offsets[k]), int(offsets[k+1])))
        self.windows = consecutive(d, 4)
        self.eligible = []
        for axis, ok, a, b in targets(d):
            self.eligible.append(self.windows[ok[self.windows].all(1)])

    def draw(self, high, n):
        return torch.randint(high, (n,), generator=self.rng)

    def knowledge(self, net, state, d, ids, future, shuffled=False):
        ok = self.matches[ids]
        group = torch.rand(ok.shape, generator=self.rng).masked_fill(~ok, -1).argmax(1)
        valid = ok.any(1)
        labels = 3*group + self.draw(3,len(ids))
        cue = net.listen(state, self.guides[labels.roll(1) if shuffled else labels])
        cue = cue * valid[:, None]
        # Guide-conditioned returns and transitions, plus alignment into the no-text state.
        contrast = F.cosine_similarity(state.z, cue, dim=1)
        neg = F.cosine_similarity(state.z, cue.roll(1, 0), dim=1)
        rank = (F.softplus(4*(neg-contrast))*valid).mean()
        z = state.z+.08*cue
        world = F.mse_loss(net.predict(z, d["action"]), future)
        v = F.mse_loss(net.value(z).squeeze(1), d["value_target"])
        guided = net.actor(state.z, .08*cue, net.action(d["previous"]), d)
        return .14*rank+.25*world+.45*v+.12*motor_loss(guided, d)

    def intervention(self, net, pool, n=10):
        rows, phrases, labels, axes = [], [], [], []
        for axis, ids, y, lo, hi in self.ind:
            if not len(ids):
                continue
            ix = ids[self.draw(len(ids), n)]
            rows.append(ix)
            labels.append(y[ix])
            axes.append(torch.full_like(ix, axis))
            phrases.append(lo+self.draw(hi-lo,n))
        d = select(pool, torch.cat(rows))
        axis, y = torch.cat(axes), torch.cat(labels)
        s = net.online.observe(d["field"][:, 0], d["dt"][:, 0])
        raw = self.commands[torch.cat(phrases)]
        cue = net.listen(s, raw)
        # Condition on elapsed age, up to 18 s. Tempered loss preserves gradients against strong priors.
        age = torch.rand((len(y), 1), generator=self.rng)*18
        active = cue*(-age/24).exp()
        p = net.actor(s.z, active, net.action(d["previous"]), d)
        loss = 0.
        for j, score in enumerate(categorical(p,d,temperature=.85)):
            ids = (axis == j)
            loss = loss-score[ids, y[ids]].sum()/len(y)
        penalty = sum(v.square().mean() for v in p[:3])
        # Keep unrequested factors close to the same state's untreated policy.
        with torch.no_grad():
            idle = net.actor(s.z, torch.zeros_like(s.z), net.action(d["previous"]), d)
            old = categorical(idle,d,temperature=.65)
        stability = 0.
        for j, new in enumerate(categorical(p,d,temperature=.65)):
            stability = stability+(((old[j]-new)*old[j].exp()).sum(1)*(axis!=j)).mean()
        return loss+.00012*penalty+.36*stability

    def rollout(self, net, pool, i, n=20):
        k = i%len(self.eligible)
        seq = self.eligible[k]
        if len(seq) == 0:
            return 0.
        axis, _, y0, lo, mid = self.ind[2*k]
        _, _, y1, _, hi = self.ind[2*k+1]
        w = seq[self.draw(len(seq), n)]
        flip = self.draw(2,n).bool()
        inputs = self.commands[torch.where(flip, mid+self.draw(hi-mid,n), lo+self.draw(mid-lo,n))]
        mem, total = None, 0.
        for j, rows in enumerate(w.T):
            d = select(pool, rows)
            mem, p, _, _, _ = net.tick(d, mem, inputs if j==0 else None, straight=True)
            y = torch.where(flip, y1[rows], y0[rows])
            v = categorical(p,d,temperature=.85)[axis]
            total = total-v.gather(1, y[:,None]).mean()
        return total/w.size(1)


def first(seq):
    return Frame(*(x[:, 0] for x in seq))


def objective(net, pool, ids, aux, step, arm):
    d = select(pool, ids)
    seq = net.online.sequence(d["field"], d["dt"])
    state = first(seq)
    z = state.z
    with torch.no_grad():
        future = net.target.sequence(d["field"][:, :2], d["dt"][:, :2]).z[:, 1]
    world = F.mse_loss(net.predict(z, d["action"]), future)
    demand, supply, stats = sadl(seq.h.flatten(0,1), seq.z.flatten(0,1))
    history = net.action(d["previous"])
    local, goal = intents(z, seq.z[:, 1], seq.z[:, 2])
    direct = net.actor(z, torch.zeros_like(z), history, d)
    inv = net.actor(z, local, history, d)
    end = net.actor(z, goal, history, d)
    motor = (motor_loss(direct,d)+motor_loss(inv,d)+motor_loss(end,d))/3
    v = F.mse_loss(net.value(z).squeeze(1), d["value_target"])
    ix, act = greedy(direct,d,straight=True)
    post = net.commit(state, act, torch.zeros_like(z), d["field"][:,0])
    after = net.online.observe(d["field"][:, 1], d["dt"][:, 1], post.h)
    consistency = F.mse_loss(after.z, future)
    loss = world+motor+1.6*demand+.45*supply+1.1*v+.4*consistency
    record = dict(motor=motor,mse=world,v=v,k=stats["supply"],q=stats["demand"])
    if aux is not None:
        caption = language(net, post, aux.refs[rich_class(d,ix,act)])
        feedback = aux.intervention(net, pool)
        if step%4 == 0:
            feedback = feedback+.45*aux.rollout(net,pool,step//4)
        loss = loss+1.35*caption+.20*feedback
        record.update(text=caption,cmd=feedback)
        if arm != "no_guide":
            know = aux.knowledge(net,state,d,ids,future,arm=="shuffled")
            loss = loss+know
            record.update(guide=know)
    return loss, record


def configuration(seed, steps, batch, arm, tune):
    paths = [ROOT/n for n in ("fit_stream.py","polish.py","stream.py","replay.py","model.py","train.py","data.py",
                              "legacy.py","trajectory.py","sadl.py")] + [SPLIT,WARM]
    if arm != "action":
        paths.extend(CORPUS/n for n in ("攻略.txt","反馈训练.txt","解说.txt","联动解说.txt"))
    return dict(seed=seed,steps=steps,batch=batch,arm=arm,tune=tune if arm!="action" else 0,
                sha256={p.name:sha(p) for p in paths})


def fit(pool, seed, steps, batch, arm, tune):
    torch.manual_seed(seed)
    net = Stream(WARM)
    net.normalize(pool["field"][:, 0])
    aux = None if arm=="action" else Grounding(pool, seed)
    rng = torch.Generator().manual_seed(seed+11)
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.0018,
                            weight_decay=.02,foreach=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0002)
    log, start = [], time.perf_counter()
    for step in range(steps):
        ids = torch.randint(len(pool["tick"]), (batch,), generator=rng)
        opt.zero_grad(set_to_none=True)
        loss, stats = objective(net, pool, ids, aux, step, arm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        net.ema()
        if step==0 or (step+1)%100==0 or step+1==steps:
            row = {k:round(float(x.detach()),6) for k,x in stats.items()}
            row.update(step=step+1,elapsed=round(time.perf_counter()-start,2))
            log.append(row)
            print(arm,seed,row,flush=True)
    if aux and tune:
        # Only readout refinement, no gradients to encoder, law or state.
        opt = torch.optim.AdamW(net.voice.parameters(),lr=.002,foreach=True)
        for i in range(tune):
            ids = torch.randint(len(pool["tick"]), (batch,), generator=rng)
            d = select(pool, ids)
            with torch.no_grad():
                mem, _, ix, post, _ = net.tick(d)
                labels = rich_class(d, ix, mem.prev)
            opt.zero_grad(set_to_none=True)
            ce = language(net, post, aux.refs[labels])
            ce.backward()
            opt.step()
        log.append(dict(calibration_steps=tune,language=float(ce.detach())))
    return net, log, time.perf_counter()-start


def restore(path):
    blob = torch.load(path,map_location="cpu",weights_only=True)
    if blob["format"] != "MJA3" or blob["faction"] != 0:
        raise ValueError("wrong inference format or faction")
    net = Stream()
    net.load_state_dict(blob["weights"])
    return net.eval()


def run(args):
    torch.set_num_threads(1)
    DIR.mkdir(exist_ok=True)
    pool, info = dataset(Stream(WARM),"train")
    print("train",len(pool["tick"]),flush=True)
    if any(a!="action" for a in args.arms):
        write(DIR/"alignment.json",alignment(pool))
    for seed in args.seeds:
        for arm in args.arms:
            dest = DIR/f"{arm}_{seed}.pt"
            meta = dest.with_suffix(".json")
            config = configuration(seed,args.steps,args.batch,arm,args.tune)
            if args.reuse and meta.is_file() and dest.is_file():
                last = json.loads(meta.read_text(encoding="utf8"))
                if last["config"]==config and sha(dest)==last["weights"]:
                    continue
            net, log, elapsed = fit(pool,seed,args.steps,args.batch,arm,args.tune)
            torch.save(dict(format="MJA3",weights=net.state_dict(),faction=0),dest)
            write(meta,dict(config=config,train=info,history=log,seconds=elapsed,
                            weights=sha(dest),torch=str(torch.__version__),python=sys.version))
            print("saved",dest,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=1400)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--tune",type=int,default=450)
    p.add_argument("--seeds",type=int,nargs="+",default=SPEC["seeds"])
    p.add_argument("--arms",choices=["action","closed","no_guide","shuffled"],nargs="+",default=["action","closed"])
    p.add_argument("--reuse",action="store_true")
    run(p.parse_args())

