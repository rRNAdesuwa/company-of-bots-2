"""Independently reconcile the R3 smoke receipts, raw Lua windows and PPO aggregates."""
from collections import Counter, defaultdict
import math
import numpy as np

from p4_r2_audit import (ALT, OUT, ROOT, SIDES, adam, checkpoint, collect, digest, load, read,
                         require, write)
from p4_r1_audit import FIELDS

RUN = OUT/"smoke"
BATCH = RUN/"batch_00001"


def draws(worker, side, seed=42):
    mask = (1<<64)-1
    step = 0x9e3779b97f4a7c15
    state = seed ^ ((worker+1)*step) ^ 0xd1342543de82ef95 ^ (side<<63)
    while True:
        state = (state+step)&mask
        z = ((state ^ (state>>30))*0xbf58476d1ce4e5b9)&mask
        z = ((z ^ (z>>27))*0x94d049bb133111eb)&mask
        yield ((z ^ (z>>31))>>11)*2.**-53


def audit_seat(seat, picks, saved):
    name = seat["side"]
    log = ROOT / seat["log"]
    events, exits = {},defaultdict(list)
    for line_nr,line in enumerate(log.read_text("utf8",errors="replace").splitlines(),1):
        if f"P4_EXIT side={name} " in line:
            f = dict(FIELDS.findall(line))
            exits[int(f["sid"])].append(float(f["t"]))
        if f"P4_WINDOW side={name} " in line:
            f = dict(FIELDS.findall(line))
            require(int(f["id"]) not in events,log)
            events[int(f["id"])] = f,line_nr
    require(sum(map(len,exits.values()))==seat["l"] and len(events)==len(picks),log)
    stats = {}
    last = {}
    stream = draws(seat["worker"],SIDES.index(name))
    for p in picks:
        f,ln = events[p["id"]]
        i,a,m,t = p["sid"],p["act"],p["mask"],p["t"]
        end,h0,h1,n0,n1 = float(f["t"]),float(f["hp0"]),float(f["hp1"]),int(f["n0"]),int(f["n1"])
        require((int(f["sid"]),int(f["act"]),int(f["mask"]),float(f["start"])) == (i,a,m,t),log)
        require(bool(a)==(next(stream)<1/(1+math.exp(1/seat["temp"]))) and abs(p["gap"]+1)<1e-5,p)
        state = f["state"]
        require(end-t==20 if state!="short" else (end-t<20 and abs(end-seat["seconds"])<.051),p)
        exit_t = next((s for s in exits[i] if t<s<=end+1.5),None)
        if state=="dead":
            require(exit_t is not None and exit_t<=end and n1==0 and h1==0,p)
        if state=="alive":
            require((exit_t is None or exit_t>end) and n1>0,p)
        loss = .75 if state=="dead" else .75*max(0,h0-h1) if state=="alive" else 0.
        key = f"{m}/{a}"
        counts = stats.setdefault(key,dict(alive=0,dead=0,short=0,unknown=0,hurt=0,loss_sum=0.))
        counts[state] += 1
        counts["hurt"] += int(state=="alive" and loss>0)
        counts["loss_sum"] += loss
        share = min(20,t-last.get(i,t-20))
        last[i] = t
        p.update(window_line=ln,end=end,state=state,h0=h0,h1=h1,n0=n0,n1=n1,local=-loss,
                 exit_t=exit_t or "",span=share)
    require(stats==saved,log)


def reweight(rows, info):
    def by_worker():
        for w in sorted({r["worker"] for r in rows}):
            yield [r for r in rows if r["worker"]==w]

    def mass():
        return [sum(r["w"] for r in rows if r["mask"]==m) for m in ALT]

    for group in by_worker():
        for r in group:
            r["w"] = r["span"]/sum(x["span"] for x in group)/info["valid_eps"]
    freq = mass()
    np.testing.assert_allclose(freq,info["r3"]["time_mass"],atol=1e-7)
    factor = {m:min(2.,math.sqrt(max(freq)/f)) if f else 1. for m,f in zip(ALT,freq)}
    for group in by_worker():
        denom = sum(r["w"]*factor[r["mask"]] for r in group)
        for r in group:
            r["w"] *= factor[r["mask"]]/denom/info["valid_eps"]
        require(abs(sum(r["w"] for r in group)-1/info["valid_eps"])<1e-10,group[0])
    np.testing.assert_allclose(mass(),info["r3"]["family_mass"],atol=1e-7)
    require(abs(sum(r["w"]*r["local"] for r in rows)-info["r3"]["mean_local"])<1e-7,"local")


def main():
    frozen = read(RUN/"frozen.json")
    seats,events = collect(BATCH,"train",1,frozen)
    saved = {(game[name]["worker"],name):game[name]["tactical"]["window20"]
             for kind in ("experts","pairs") for game in read(BATCH/f"{kind}.json")["episodes"]
             for name in SIDES if name in game}
    require(len(seats)==len(saved)==12 and len({s["map"] for s in seats})==8, BATCH)
    for seat in seats:
        key = seat["worker"],seat["side"]
        picks = [p for p in events if (p["worker"],p["side"])==key]
        audit_seat(seat,picks,saved[key])
    for j,name in enumerate(SIDES):
        info = read(BATCH/"updates.json")[name]
        src,dst = checkpoint(ROOT/"checkpoints_p4_r3_init",name),checkpoint(RUN/"round_00001",name)
        gen,w = load(src,j)
        require(gen==0 and w[0,-1]==1 and np.count_nonzero(w)==1 and not src.with_suffix(".bin.opt").exists(),src)
        require(digest(src)==frozen[name]["initial_sidecar"]==digest(checkpoint(RUN/"initial",name)),src)
        require(digest(ROOT/frozen[name]["path"])==frozen[name]["sha256"],name)
        require(digest(dst)==info["sha256"] and load(dst,j)[0]==1 and adam(dst,1)[0]==info["clock"],dst)
        require(info["finite"] and info["eps"]==6 and info["expert_eps"]==2 and info["selfplay_eps"]==4
                and all(math.isfinite(e["grad_norm"]) and 0<=e["kl"]<=info["kl_limit"]
                        for e in info["epochs"]),name)
        rows = [r for r in events if r["side"]==name]
        reweight(rows,info)
        # At epoch 1 the ratio is 1. Separate the local part of the raw
        # policy gradient from team advantage and entropy (before clipping).
        temp = next(s["temp"] for s in seats if s["side"]==name)
        prob = 1/(1+math.exp(1/temp))
        grad = np.array([sum(r["w"]*(prob-bool(r["act"]))*r["local"]/temp
                             for r in rows if r["mask"]==m) for m in ALT])
        gap_grad = grad + grad.sum()
        print(name,"local gap bias gradient",gap_grad,"team + entropy",
              np.asarray(info["epochs"][0]["gap_bias_grad"])-gap_grad)
        print(name,len(rows),Counter((r["mask"],r["act"],r["state"]) for r in rows))
    dead = [p for p in events if p["state"]=="dead"]
    print("verified",len(seats),"seats",len(events),"picks, RNG and windows",
          Counter(p["state"] for p in events), "unique losses",len({(p["worker"],p["side"],p["sid"]) for p in dead}))
    for mask in ALT:
        for act in [0,ALT[mask]]:
            rows = [p for p in events if p["mask"]==mask and p["act"]==act]
            print(mask,act,len(rows),Counter(p["state"] for p in rows),
                  sum(p["state"]=="alive" and p["local"]<0 for p in rows),sum(p["local"] for p in rows))
    write("r3_seats.csv",seats)
    write("r3_windows.csv",events)


if __name__=="__main__":
    main()
