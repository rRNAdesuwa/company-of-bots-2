"""Versioned tactical weights/rollouts and a full-batch masked PPO optimizer.

There is no base model writer here. Only on-policy, independently checked P4
records enter the update. Each seat owns its actor, baseline and Adam clocks.
"""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import struct

import numpy as np

NAME = "tactical_branch_v1.bin"
DIM = 64 + 44 + 32 + 1
MODEL = struct.Struct("<4i")
HEADER = struct.Struct("<12i5f")
ROW = np.dtype([(k,"<i4") for k in ("frame","sid","mask","action","status","target")] +
               [(k,"<f4") for k in ("sec","logp","margin","hold","read_sec")] + [("x","<f4",(DIM,))])
MAGIC, ROLLOUT_MAGIC = 0x31435454, 0x31525454
assert ROW.itemsize == 608
MASKS = (3,5,9)
WINDOW_SEC = 20
LOSS_CAP = .75
TEAM_CAP = .65


def save(path, side, gen, w):
    w = np.asarray(w, dtype="<f4")
    if w.shape != (5,DIM) or not np.isfinite(w).all() or side not in (0,1) or gen < 0:
        raise ValueError("invalid tactical weights")
    with path.open("xb") as stream:
        stream.write(MODEL.pack(MAGIC, side, gen, DIM))
        stream.write(w.tobytes())


def initialize(path, side, init_keep_bias=8.):
    if path.with_suffix(".bin.opt").exists():
        raise FileExistsError("fresh tactical weights require an empty Adam slot")
    w = np.zeros((5,DIM))
    w[0,-1] = init_keep_bias
    save(path, side, 0, w)


def load(path, side):
    raw = path.read_bytes()
    magic, faction, gen, dim = MODEL.unpack_from(raw)
    w = np.frombuffer(raw, "<f4", offset=MODEL.size).reshape(5,DIM).astype(float)
    if ((magic,faction,dim) != (MAGIC,side,DIM) or gen<0 or not np.isfinite(w).all()):
        raise ValueError(f"invalid tactical checkpoint {path}")
    return gen, w


def policy(w, x, masks, temp):
    legal = (masks[:,None] & (1 << np.arange(4))) != 0
    if not legal[:,0].all() or not np.isin(masks,[1,3,5,9]).all() or not .05 <= temp <= 100:
        raise ValueError("invalid tactical mask or temperature")
    logits = np.where(legal, (x @ w[:4].T)/temp, -np.inf)
    logits -= logits.max(axis=1,keepdims=True)
    lp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    # Exactly zero probability and zero contribution to entropy on illegal actions.
    return np.exp(lp), np.where(legal,lp,0.)


@dataclass
class Episode:
    generation: int
    sample: bool
    temp: float
    rows: np.ndarray
    returns: np.ndarray
    local: np.ndarray | None = None


_BOUNDARY = re.compile(r"TACTICAL_(LOAD|COMMIT) ep=(\d+) fac=(\d+) ")
_WINDOW = re.compile(
    r"P4_WINDOW side=(soviet|german) t=([\d.]+) id=(\d+) sid=(\d+) act=(\d+) "
    r"start=([\d.]+) mask=(\d+) hp0=([-\d.]+) n0=(\d+) "
    r"state=(alive|dead|short|unknown) hp1=([-\d.]+) n1=(-?\d+)( max0=6 max1=7)?")


def read_windows(content, sides, episodes):
    """Partition one native PID log by its load/commit boundaries, including restarts."""
    expected = {(e,j) for j in sides for e in episodes}
    opened, result = {}, {}
    for line in content.splitlines():
        marker = _BOUNDARY.search(line)
        if marker:
            key = ep,side = int(marker[2]),int(marker[3])
            if key not in expected:
                raise ValueError("foreign R3 session")
            if marker[1] == "LOAD":
                if side in opened or key in result:
                    raise ValueError("duplicate R3 session")
                opened[side] = ep
                result[key] = {}
            elif opened.pop(side,None) != ep:
                raise ValueError("mispaired R3 commit")
        elif "P4_WINDOW" in line:
            match = _WINDOW.search(line)
            if not match or match.end()!=len(line):
                raise ValueError("malformed R3 window")
            name,t,i,sid,act,start,mask,h0,n0,state,h1,n1,growth = match.groups()
            side = int(name=="german")
            if side not in opened or int(i) in result[opened[side],side]:
                raise ValueError("unpaired or duplicate R3 window")
            event = (int(sid),int(act),int(mask),float(start),float(t),
                     float(h0),int(n0),state,float(h1),int(n1))
            if growth:
                if side or int(mask) not in (5,9) or state!="alive" or int(n0)>6 or int(n1)>7:
                    raise ValueError("invalid R3 conscript capacity change")
                event += (6,7)
            result[opened[side],side][int(i)] = event
    if opened or set(result)!=expected:
        raise ValueError("incomplete R3 session")
    return result


def attach_windows(episode, events, row):
    """Join to verified decisions. Action is an identity check only, never a reward input."""
    r = episode.rows
    if episode.local is not None or set(events)!=set(range(1,len(r)+1)):
        raise ValueError("incomplete or repeated R3 outcomes")
    cost = np.zeros(len(r))
    groups = {}
    for i,d in enumerate(r):
        sid,a,m,start,end,h0,n0,state,h1,n1,*capacity = events[i+1]
        # Native H and terminal payloads round game time to one decimal place.
        dt = end-start
        if ((sid,a,m)!=(d["sid"],d["action"],d["mask"])
                or not all(map(math.isfinite,(start,end,h0,h1)))
                or abs(start-float(d["sec"]))>.051 or end>row["seconds"]+.051
                or not 0<=h0<=1 or n0<=0 or abs(float(d["x"][108+17])-h0)>1e-6
                or (capacity and (capacity!=[6,7] or state!="alive" or m not in (5,9) or n0>6 or n1>7))
                or state not in ("short","unknown","alive","dead")
                or (state=="short" and not (0<=dt<WINDOW_SEC and abs(end-row["seconds"])<=.051))
                or (state!="short" and dt!=WINDOW_SEC)
                or (state in ("short","unknown") and (h1,n1)!=(-1,-1))
                or (state=="dead" and (h1,n1)!=(0,0))
                or (state=="alive" and not (0<=h1<=1 and n1>0))):
            raise ValueError(f"invalid R3 window id={i+1} sid={sid} t={start} end={end}")
        # Squad_GetHealthPercentage already includes lost members. Never add a
        # second casualty penalty, or pay for healing, survival or a status code.
        if state=="dead":
            cost[i] = LOSS_CAP
        elif state=="alive":
            # Only a confirmed six-to-seven expansion changes the denominator.
            # Use starting capacity for both readings. Ignore float32 roundoff
            # on equal total HP and keep historical untagged windows unchanged.
            drop = h0-h1
            if capacity:
                drop = h0-h1*capacity[1]/capacity[0]
                if abs(drop)<1e-7:
                    drop = 0.
            cost[i] = LOSS_CAP*max(0.,drop)
        bucket = groups.setdefault(f"{m}/{a}",dict(alive=0,dead=0,short=0,unknown=0,
                                                    hurt=0,loss_sum=0.))
        bucket[state] += 1
        bucket["hurt"] += int(state=="alive" and cost[i]>0)
        bucket["loss_sum"] += float(cost[i])
    episode.local = -cost
    row["tactical"]["window20"] = groups


def consume(path, source, side, row, pid, sample, temp):
    """Join by seat, PID, map, worker, episode, base and branch versions. Consume once."""
    raw = path.read_bytes()
    path.unlink()
    gen,w = load(source,side)
    h = HEADER.unpack_from(raw)
    if (h[:10] != (ROLLOUT_MAGIC,side,row["gen"],gen,row["worker"],pid,row["ep"],
                   row["map_idx"],row["diff"],row["sign"]) or h[10]<0 or h[11]!=int(sample)
            or h[12:15]!=(*row["vp"],row["seconds"]) or abs(h[15])>.45001
            or h[16]!=np.float32(temp).item() or not all(map(math.isfinite,h))
            or len(raw)!=HEADER.size + h[10]*ROW.itemsize):
        raise ValueError(f"mispaired tactical trajectory {path}")
    r = np.frombuffer(raw, ROW, offset=HEADER.size)
    a,m,s = r["action"],r["mask"],r["status"]
    if (not all(np.isfinite(r[k]).all() for k in ("x","logp","margin","hold","read_sec","sec"))
            or not np.isin(m,[3,5,9]).all() or not np.isin(a,[0,1,2,3]).all()
            or not ((m & (1<<a))!=0).all() or not np.isin(s,range(6)).all()
            or np.any((a==0)!=(s==0)) or np.any((s==4)&(a!=3))
            or np.any((a>0)&(r["read_sec"]<r["sec"])) or np.any(r["read_sec"]>h[14]+.2)
            or np.any(r["sid"]<=0) or np.any(r["frame"]<=0) or np.any(r["frame"]>row["mac"])
            or np.any(np.diff(r["frame"])<0) or np.any(np.diff(r["sec"])<0)
            or np.any(r["sec"]>h[14]+.2) or np.any(r["sec"]<0)
            or np.any(abs(r["margin"])>500) or np.any(abs(r["hold"])>.45001)
            or np.any((r["target"]==0)!=(m==9)) or np.any(r["target"]<0)
            or len(set(zip(r["frame"],r["sid"])))!=len(r) or not (r["x"][:,-1]==1).all()):
        raise ValueError(f"invalid tactical decision {path}")
    _,lp = policy(w,r["x"],m,h[16])
    if not np.allclose(lp[np.arange(len(r)),a],r["logp"],rtol=1e-5,atol=2e-6):
        raise ValueError(f"stale tactical logp {path}")
    # Undiscounted team return from this exact frame. Simultaneous decisions
    # share the same target. No rewards for picks, requests, outcomes or counts.
    returns = (2.5*h[9] + 1.4*((h[12]-h[13])-r["margin"].astype(float))/500
               + h[15]-r["hold"].astype(float))
    row["tactical"] = dict(gen=gen, sample=sample, temperature=h[16], decisions=len(r),
        sha256=hashlib.sha256(raw).hexdigest(), hold=h[15], team=2.5*h[9]+1.4*(h[12]-h[13])/500+h[15],
        masks=[int((m==i).sum()) for i in (3,5,9)],
        choices=np.bincount(a,minlength=4).tolist(),
        effective=np.bincount(a[s==2],minlength=4).tolist(),
        statuses=np.bincount(s,minlength=6).tolist(), logp_verified=True)
    return Episode(gen, bool(h[11]), h[16], r, returns)


def episode_weights(counts):
    """Rows are concatenated in episode order. Empty episodes contribute no rows or mass."""
    counts = np.asarray(counts)
    if counts.ndim != 1 or not counts.size or not np.issubdtype(counts.dtype,np.integer) or (counts<0).any():
        raise ValueError("invalid tactical episode lengths")
    active = counts[counts>0]
    if not len(active):
        raise ValueError("no legal tactical alternatives in this batch")
    return np.repeat(1. / (len(active)*active), active)


def r3_weights(episodes):
    """Balance opportunity mass, not chosen actions. Preserve 1/E per nonempty seat."""
    counts = [len(e.rows) for e in episodes]
    base = episode_weights(counts)
    masks = np.concatenate([e.rows["mask"] for e in episodes])
    if not np.isin(masks,MASKS).all():
        raise ValueError("invalid R3 family")
    # Re-asking the same squad 1.5 s later exposes only 1.5 new seconds.
    # Use prior query times only. Future dispatch, cooldown and loss are irrelevant.
    spans, novelty = [], []
    for e in episodes:
        if not len(e.rows):
            continue
        start = len(novelty)
        last = {}
        for sid,t in zip(e.rows["sid"],e.rows["sec"]):
            t = float(t)
            elapsed = t-last.get(sid,t-WINDOW_SEC)
            if not math.isfinite(elapsed) or elapsed<=0:
                raise ValueError("invalid R3 decision timing")
            novelty.append(min(1.,elapsed/WINDOW_SEC))
            last[sid] = t
        spans.append(slice(start,len(novelty)))

    def normalize(values):
        for span in spans:
            values[span] /= len(spans)*values[span].sum()
        return values

    def mass(values):
        return np.array([values[masks==m].sum() for m in MASKS])

    w = normalize(np.asarray(novelty))
    freq = mass(w)
    factor = np.minimum(2.,np.sqrt(freq.max()/np.where(freq>0,freq,freq.max())))
    result = normalize(w * factor[np.searchsorted(MASKS,masks)])
    return result, dict(episode_mass=mass(base).tolist(),time_mass=freq.tolist(),
                        factor=factor.tolist(),family_mass=mass(result).tolist(),
                        seat_mass=[float(result[s].sum()) for s in spans])


def r3_advantage(team, local):
    """Bounded actor advantage. Value regression still sees the original team target."""
    if (local.shape!=team.shape or not np.isfinite(local).all()
            or (local>0).any() or (local < -LOSS_CAP).any()):
        raise ValueError("invalid R3 local feedback")
    return TEAM_CAP*np.tanh(team) + local


def objective(w,x,m,a,old_logp,adv,y,temp,clip,ent,weights=None):
    if weights is None:  # Single-episode callers.
        weights = episode_weights([len(x)])
    weights = np.asarray(weights,dtype=float)
    if (weights.shape!=(len(x),) or (weights<=0).any() or not np.isfinite(weights).all()
            or not math.isclose(float(weights.sum()),1.)):
        raise ValueError("invalid tactical row weights")
    p,lp = policy(w,x,m,temp)
    index = np.arange(len(x)),a
    ratio = np.exp(lp[index]-old_logp)
    clipped = np.clip(ratio,1-clip,1+clip)
    entropy = -(p*lp).sum(axis=1)
    residual = x@w[4]-y
    actor = -weights @ np.minimum(ratio*adv,clipped*adv)
    value = .5*(weights @ (residual**2))
    active = np.where(adv>=0,ratio<=1+clip,ratio>=1-clip)
    dz = (p-np.eye(4)[a]) * (active*ratio*adv)[:,None]
    dz += ent*p*(lp+entropy[:,None])
    grad = np.vstack(((weights[:,None]*dz).T@x/temp, .5*(weights*residual)@x))
    mean_entropy = float(weights @ entropy)
    loss = float(actor+.5*value-ent*mean_entropy)
    return grad, dict(loss=loss, actor=float(actor), value=float(value), entropy=mean_entropy,
                      clip_fraction=float(weights @ (ratio!=clipped)))


def action_stats(rows, initial, candidate, temp):
    """Raw rollout counts and strict greedy decisions on those same inputs after PPO."""
    x,m,a,s = rows["x"].astype(float),rows["mask"],rows["action"],rows["status"]
    probs,_ = policy(initial,x,m,temp)
    stats = dict(cand=[],pick=[],dispatched=[],effective=[],greedy_gt0=[],p_alt_mean=[],
                 gap_mean=[],gap_p10_p50_p90_max=[],products=int(((a==3)&np.isin(s,[2,4])).sum()))
    for alt,mask in enumerate((3,5,9),1):
        take = m==mask
        picked = a==alt
        gap = x[take] @ (candidate[alt]-candidate[0])
        stats["cand"].append(len(gap))
        stats["pick"].append(int(picked.sum()))
        stats["dispatched"].append(int((picked & (s!=3)).sum()))
        stats["effective"].append(int((picked & (s==2)).sum()))
        stats["greedy_gt0"].append(int((gap>0).sum()))
        stats["gap_mean"].append(float(gap.mean()) if len(gap) else None)
        stats["p_alt_mean"].append(float(probs[take,alt].mean()) if len(gap) else None)
        stats["gap_p10_p50_p90_max"].append(np.percentile(gap,[10,50,90,100]).tolist() if len(gap) else None)
    return stats


def adam(path, gen):
    opt = path.with_suffix(".bin.opt")
    if not opt.exists():
        return 0,np.zeros((5,DIM)),np.zeros((5,DIM))
    with np.load(opt,allow_pickle=False) as state:
        t,m,v = int(state["clock"]),state["m"],state["v"]
        if (str(state["sha"])!=hashlib.sha256(path.read_bytes()).hexdigest() or int(state["gen"])!=gen
                or t<0 or m.shape!=(5,DIM) or v.shape!=m.shape or (v<0).any()
                or not np.isfinite(m).all() or not np.isfinite(v).all()):
            raise ValueError("invalid tactical Adam state")
        return t,m,v


def tactical_ppo_update(src, dest, side, episodes, *, lr=.003, clip=.2, ent=.003, kl=.012, epochs=4,
                        r3=False):
    if not (0<lr<=1 and 0<clip<1 and 0<=ent<=1 and 0<kl<=.025 and epochs>=1):
        raise ValueError("invalid PPO settings")
    gen,w = load(src,side)
    if not episodes or any(e.generation!=gen or not e.sample or e.temp!=episodes[0].temp for e in episodes):
        raise ValueError("off-policy tactical batch")
    temp = episodes[0].temp
    counts = [len(e.rows) for e in episodes]
    if any(e.returns.shape!=(n,) for e,n in zip(episodes,counts)):
        raise ValueError("mispaired tactical returns")
    if any((e.local is not None)!=r3 or (r3 and e.local.shape!=(n,)) for e,n in zip(episodes,counts)):
        raise ValueError("missing or unexpected R3 windows")
    extra = {}
    if r3:
        weights,balance = r3_weights(episodes)
        extra["r3"] = balance
    else:
        weights = episode_weights(counts)
    r = np.concatenate([e.rows for e in episodes])
    y = np.concatenate([e.returns for e in episodes])
    x,m,a = r["x"].astype(float),r["mask"],r["action"]
    if not np.isin(a,range(4)).all() or not ((1<<a)&m).all() or not np.isfinite(y).all():
        raise ValueError("invalid batch action or return")
    p0,l0 = policy(w,x,m,temp)
    old = l0[np.arange(len(r)),a]
    if not np.allclose(old,r["logp"],rtol=1e-5,atol=2e-6):
        raise ValueError("old policy mismatch")
    adv = y-x@w[4]
    # RMS scaling keeps a one-sided win/loss batch informative.
    adv_rms = math.sqrt(float(weights @ (adv**2)))
    if not math.isfinite(adv_rms):
        raise FloatingPointError("nonfinite tactical advantage")
    adv /= max(1.,adv_rms)
    if r3:
        local = np.concatenate([e.local for e in episodes])
        adv = r3_advantage(adv,local)
        balance.update(window_sec=WINDOW_SEC,loss_cap=LOSS_CAP,team_cap=TEAM_CAP,
                       mean_local=float(weights@local),local_min=float(local.min()),
                       adv_min=float(adv.min()),adv_max=float(adv.max()))
    t,first,second = adam(src,gen)
    initial = w.copy()
    trace = []
    args = x,m,a,old,adv,y,temp,clip,ent,weights
    for _ in range(epochs):
        grad,metrics = objective(w,*args)
        if r3:
            metrics.update(actor_grad_l2=np.linalg.norm(grad[1:4],axis=1).tolist(),
                           gap_bias_grad=(grad[1:4,-1]-grad[0,-1]).tolist())
        norm = float(np.linalg.norm(grad))
        if not math.isfinite(norm) or not all(np.isfinite(v).all() for v in metrics.values()):
            raise FloatingPointError("nonfinite tactical gradient")
        grad /= max(1.,norm)
        u,v = .9*first+.1*grad, .999*second+.001*grad**2
        step = lr*(u/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        # Test the actual float32 candidate before accepting weights or Adam.
        for half in range(17):
            trial = (w-step*(.5**half)).astype("<f4").astype(float)
            _,lp = policy(trial,x,m,temp)
            exact = float(weights @ np.sum(p0*(l0-lp),axis=1))
            if math.isfinite(exact) and -1e-10<=exact<=kl:
                break
        else:
            break
        w,first,second,t = trial,u,v,t+1
        trace.append(dict(**metrics,kl=max(0.,exact),grad_norm=norm,backtracks=half))
    if not trace or np.array_equal(w[:4],initial[:4]):
        raise RuntimeError("no accepted tactical policy change")
    _,final = objective(w,*args)
    if not all(map(math.isfinite,final.values())):
        raise FloatingPointError("nonfinite tactical loss")
    save(dest,side,gen+1,w)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    with dest.with_suffix(".bin.opt").open("xb") as stream:
        np.savez(stream,gen=gen+1,sha=digest,clock=t,m=first,v=second)
    adam(dest,gen+1)
    return dict(before=gen, gen=gen+1, eps=len(episodes), decisions=len(r), clock=t,
                valid_eps=len(counts)-counts.count(0),zero_eps=counts.count(0),episode_rows=counts,
                adv_rms=adv_rms,**extra,**action_stats(r,initial,w,temp),
                kl=trace[-1]["kl"], epochs=trace, finite=True, **final,
                lr=lr,clip=clip,entropy_coeff=ent,kl_limit=kl,
                actor_delta=float(np.linalg.norm(w[:4]-initial[:4])),sha256=digest)
