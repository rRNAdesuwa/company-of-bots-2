"""Recheck R2 using retained native logs, seat receipts, model and Adam snapshots only."""
from collections import Counter
import csv
import math
from types import SimpleNamespace

import numpy as np

from p4_r1_audit import (ALT, BRIDGE, FIELDS, R1, ROOT, SIDES, adam, checkpoint, digest, episode,
                         load, read, require, summarize)
from tactical_ppo_update import r3_weights

R2 = ROOT / "checkpoints_p4_league_r2_20261216_230839_910"
OUT = ROOT / "realtime_tactics_audit/p4_r3"
STAMP = "20261217_011217_385"


def write(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        doc = csv.DictWriter(f, fieldnames=rows[0])
        doc.writeheader()
        doc.writerows(rows)


def collect(folder, kind, batch, frozen):
    expert = read(folder/"experts.json")
    require(expert["rc3"]==0,folder)
    games = expert["episodes"]
    if kind == "train":
        pair = read(folder/"pairs.json")
        require(pair["rc3"]==0,folder)
        pairs = pair["episodes"]
        require(len(games) == len(pairs) == 4, folder)
        games += pairs
    else:
        require(sorted(Counter(g["map"] for g in games).values()) == [2]*8, folder)
    bridge = digest(BRIDGE)
    seats, events = [], []
    for game in games:
        for name in SIDES:
            if name not in game:
                continue
            seat, picks, _ = episode(folder, game, name, kind, batch, bridge)
            require(seat["base_gen"] == frozen[name]["gen"], folder)
            seats.append(seat)
            for p in picks:
                q = p["p_alt"]
                gap = seat["temp"]*math.log(q/(1-q))
                if kind != "train":
                    require((gap > 0) == bool(p["act"]), p)
                events.append(dict(**p, gap=gap, map=seat["map"], trained=seat["trained"],
                                   mass=1/seat["decisions"], win=seat["win"], seconds=seat["seconds"],
                                   log=seat["log"]))
    return seats, events


def family_stats(rows, name, kind, batch, active=0):
    for mask, i in ALT.items():
        alt = [r for r in rows if r["side"] == name and r["mask"] == mask]
        gaps = [r["gap"] for r in alt]
        yield dict(side=name, kind=kind, batch=batch, mask=mask, n=len(alt),
                   picks=sum(p["act"] == i for p in alt), effective=sum(p["status"] == 2 for p in alt),
                   positive=sum(x > 0 for x in gaps), mass=sum(p["mass"] for p in alt)/active if active else "",
                   expected=sum(p["p_alt"] for p in alt), p_mean=np.mean([p["p_alt"] for p in alt]) if alt else "",
                   gap_mean=np.mean(gaps) if gaps else "", gap_max=max(gaps,default=""),
                   delay_mean=np.mean([p["seconds"]-p["t"] for p in alt]) if alt else "")


def sandbag(p):
    lines = (ROOT/p["log"]).read_text("utf8",errors="replace").splitlines()
    reads,products,starts = [],{},set()
    key = f' id={p["id"]} sid={p["sid"]} act=3 '
    paid = None
    for line in lines[p["line"]:]:
        if "TACTICAL_COMMIT" in line:
            break
        if key not in line:
            continue
        f = dict(FIELDS.findall(line))
        if "P4_COST " in line:
            paid = float(f["immediate"])
        if "P4_START " in line:
            starts.add(f["old"])
        if "P4_PRODUCT " in line:
            require(f["old"] in starts and f["old"]!=f["new"] and f["bp"]=="sand_bag_soviet_mp"
                    and float(f["progress"])==1,p)
            products[f["new"]] = f["t"]
        if "P4_READ " in line:
            reads.append(f)
    final = reads[-1]
    steps = [int(f["status"]) for f in reads]
    require(paid==0 and starts and steps in ([1],[1,5],[1,4],[1,4,2]) and steps[-1]==p["status"],p)
    if steps[-1]==2:
        require(final["new"] in products and float(final["distance"])<=3.5 and final["cover"]=="2"
                and int(final["before"])==p["cov"]<2,p)
    return dict(**p,transitions=">".join(map(str,steps)),scaffold=" ".join(sorted(starts)),
                product=" ".join(products),completed=" ".join(products.values()),last_t=final["t"],
                distance=final.get("distance",""),danger=final.get("danger",""),immediate=paid)


def mean_bounds(picks, old, new, temp, quantiles, positive):
    """Bound, never impute, the unpublished post-update mean on consumed states.

    new.x = lambda * old.x + (new-lambda*old).x for any lambda. Use a box
    containing all states, fixing only values preserved in the native log.
    Tighten sorted bounds using NumPy's linear percentiles and the sign count.
    """
    n = len(picks)
    lo,hi = np.full((n,len(old)),-1.001),np.full((n,len(old)),1.001)
    lo[:,108:-1] = 0
    lo[:,[113,114,118,139]] = -1.001
    lo[:,-1] = hi[:,-1] = 1
    for k,p in enumerate(picks):
        lo[k,119] = hi[k,119] = p["cov"]
        for i,op in enumerate(("MOVE","ATK","AMOVE","CAP"),132):
            lo[k,i] = hi[k,i] = int(p["base"]==op)
    # Allow both float32 rounding and the six decimal places of P4_PICK.
    lp = np.array([p["logp"] for p in picks])[:,None] + np.array([-1.e-6,1.e-6])
    signs = np.array([1 if p["act"] else -1 for p in picks])[:,None]
    prior = temp*signs*(lp - np.log(-np.expm1(lp)))
    lam = np.unique(np.r_[0.,1.,new[old!=0]/old[old!=0]])
    lam = lam[np.abs(lam)<=10]
    delta = new-lam[:,None]*old
    center = ((lo+hi)/2)@delta.T + prior.mean(1)[:,None]*lam
    radius = ((hi-lo)/2)@np.abs(delta.T) + np.ptp(prior,axis=1)[:,None]*abs(lam)/2
    lower = np.sort((center-radius).max(1))-1.e-8
    upper = np.sort((center+radius).min(1))+1.e-8
    for pct,q in zip((10,50,90,100),quantiles):
        k = (n-1)*pct/100
        lower[math.ceil(k):] = np.maximum(lower[math.ceil(k):],q)
        upper[:math.floor(k)+1] = np.minimum(upper[:math.floor(k)+1],q)
    lower[n-positive:] = np.maximum(lower[n-positive:],0)
    upper[:n-positive] = np.minimum(upper[:n-positive],0)
    require((lower<=upper).all(), "inconsistent retained percentiles")
    return lower.mean(),upper.mean()


def reweight(picks,name):
    # Only mask, time and squad ID enter the counterfactual mass calculation.
    subset = [p for p in picks if p["side"]==name]
    episodes = []
    for worker in sorted({p["worker"] for p in subset}):
        rows = [(p["mask"],p["t"],p["sid"]) for p in subset if p["worker"]==worker]
        episodes.append(SimpleNamespace(rows=np.array(rows,dtype=[("mask","i4"),("sec","f4"),("sid","i4")])))
    return r3_weights(episodes)[1]


def main():
    OUT.mkdir(exist_ok=True)
    frozen = read(R2/"frozen.json")
    seats, stats, rounds, train, bags, maps = [], [], [], [], [], []
    for j,name in enumerate(SIDES):
        previous = checkpoint(R2/"initial", name)
        gen,w = load(previous,j)
        require(digest(previous) == frozen[name]["initial_sidecar"] and gen == 0 and
                w[0,-1] == 2 and np.count_nonzero(w) == 1, name)
        groups = {}
        scripts = []
        for group, source in (("B",R1/"initial"), ("C",R2/"round_00024")):
            root = ROOT / f"eval_p4_r2_{name}_{group}_16_{STAMP}"
            profile = read(root/"frozen.json")[name]
            require(digest(checkpoint(root/"initial",name)) == digest(checkpoint(source,name))
                    == profile["initial_sidecar"] and digest(ROOT/profile["path"]) == profile["sha256"]
                    == frozen[name]["sha256"], name)
            games,picks = collect(root/"batch_00001",group,24,frozen)
            require(all(g["gen"] == (24 if group == "C" else 0) and not g["trained"] for g in games),root)
            seats += games
            stats.extend(family_stats(picks,name,group,24))
            groups[group] = games
            scripts.extend(digest(p) for p in (root/"batch_00001").glob("scar_w*.scar"))
            bags.extend(p for p in picks if p["act"] == 3)
            print(name,group,sum(g["win"] for g in games),np.mean([g["dvp"] for g in games]),
                  np.mean([g["l"] for g in games]),Counter(p["act"] for p in picks))
        require(len(scripts)==16 and len(set(scripts))==1,name)
        print(name,"B/C SCAR",scripts[0])
        for map_id in dict.fromkeys(g["map"] for g in groups["B"]):
            info = dict(side=name,map=map_id)
            for k in ("dvp","win","l"):
                for group,rows in groups.items():
                    values = [r[k] for r in rows if r["map"] == map_id]
                    require(len(values) == 2,map_id)
                    info[group+"_"+k] = np.mean(values)
                info["change_"+k] = info["C_"+k]-info["B_"+k]
            maps.append(info)

    previous = R2/"initial"
    for b in range(1,25):
        folder, current = R2/f"batch_{b:05d}", R2/f"round_{b:05d}"
        games,picks = collect(folder,"train",b,frozen)
        seats += games
        active = [p for p in picks if p["trained"]]
        train.extend(active)
        for j,name in enumerate(SIDES):
            src,dest = checkpoint(previous,name),checkpoint(current,name)
            result = summarize(b,folder,name,games,picks,src,dest)
            update = read(folder/"updates.json")[name]
            require(not result["rollback"] and update["finite"], folder)
            rounds.append(result)
            if result["anchor"] != "":
                check,acts = collect(folder/f"anchor_{name}","anchor",b,frozen)
                require(sum(g["win"] for g in check) == result["anchor"] and
                        all(g["gen"] == b and not g["trained"] for g in check), folder)
                seats += check
                stats.extend(family_stats(acts,name,"anchor",b))
            _,w = load(dest,j)
            _,old = load(src,j)
            alt_mass = reweight(active,name)
            t0,m0,_ = adam(src,b-1)
            t,m,_ = adam(dest,b)
            require(t-t0 == len(update["epochs"]) and t > t0, dest)
            # Recover the normalized geometric average of gradients after
            # global norm clipping and before Adam preconditioning.
            decay = .9**(t-t0)
            grad = (m-decay*m0)/(1-decay)
            require(np.allclose(grad[:4].sum(0),0,atol=1e-12), dest)
            for i,row in enumerate(family_stats(active,name,"train",b,update["valid_eps"]),1):
                q = update["gap_p10_p50_p90_max"][i-1]
                require(row["n"] == update["cand"][i-1] and row["picks"] == update["pick"][i-1]
                        and row["effective"] == update["effective"][i-1] and
                        (not q or abs(row["p_mean"]-update["p_alt_mean"][i-1]) < 1e-6), folder)
                row.update(post_max=q[-1] if q else "", post_median=q[1] if q else "",
                           simulated_r3_mass=alt_mass["family_mass"][i-1],
                           post_positive=update["greedy_gt0"][i-1],bias_gap=w[i,-1]-w[0,-1],
                           grad_norm=np.linalg.norm(grad[i]),grad_bias=grad[i,-1],keep_grad_bias=grad[0,-1],
                           gap_grad_bias=grad[i,-1]-grad[0,-1],grad_hidden_norm=np.linalg.norm(grad[i,:108]),
                           gap_hidden_norm=np.linalg.norm(w[i,:108]-w[0,:108]),
                           gap_field_norm=np.linalg.norm(w[i,108:-1]-w[0,108:-1]),
                           kl=update["kl"],adv_rms=update["adv_rms"])
                if q:
                    group = [p for p in active if p["side"]==name and p["mask"]==row["mask"]]
                    row["post_mean_lo"], row["post_mean_hi"] = mean_bounds(
                        group,old[i]-old[0],w[i]-w[0],result["temp"],q,row["post_positive"])
                stats.append(row)
        previous = current
    print("seats",Counter((r["kind"],r["trained"]) for r in seats))
    write("r2_seats.csv",seats)
    write("r2_rounds.csv",rounds)
    write("r2_families.csv",[dict.fromkeys(stats[-1],"") | r for r in stats])
    write("r2_maps.csv",maps)
    write("r2_sandbags.csv",[sandbag(p) for p in bags])
    for name in SIDES:
        for mask in ALT:
            f = [p for p in train if p["mask"]==mask and p["side"]==name]
            sub = [r for r in stats if r["side"]==name and r["mask"]==mask and r["kind"]=="train"]
            print(name, mask, len(f), sum(bool(p["act"]) for p in f), sum(p["status"]==2 for p in f),
                  "mean mass, grad norm, grad bias, lag",
                  *[round(np.mean([r[k] for r in sub]),7) for k in ("mass","grad_norm","grad_bias")],
                  round(np.mean([p["seconds"]-p["t"] for p in f]),1))
            print("R3 mass",np.mean([s["simulated_r3_mass"] for s in sub]),
                  "round24 post mean bounds",sub[-1]["post_mean_lo"],sub[-1]["post_mean_hi"])


if __name__=="__main__":
    main()
