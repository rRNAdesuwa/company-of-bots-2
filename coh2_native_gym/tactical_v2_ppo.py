"""Independent 1v1 TTC2 actor/value heads. All training writes are new files."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

import numpy as np

import isolated_stage
import realtime_duel as rt
import selfplay as sp

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/"checkpoints_tactical_v2"
EVALS = ROOT/"eval_tactical_v2"
CONTROL = ":all-KEEP:"  # native in-memory control, never a file
BRIDGE = ROOT/"hook/build/tactical_v2/bin/Release/coh2_fastsim_bridge.dll"
DEFAULT_BACKBONE = "5b"
P5 = ROOT/"checkpoints_p5/p5_main"
PRIOR = (-.25, -.40, -.30, -.25, -.25, -.25, -.25)
# Two independent updates cannot erase even the weakest prior on unit-range
# features. This is a per-round score limit, not a per-epoch bias limit.
MAX_LOGIT_STEP = .12
MASKS = np.array([1 | (1 << k) for k in range(1,8)])
NAME = "tactical_branch_v2.bin"
ACTIONS = ("KEEP_BASE_PLAN", "SAFE_REVERSE", "EVADE_THREAT", "TAKE_NATIVE_GREEN_COVER",
           "BUILD_EARLY_SANDBAG", "RECREW_TEAM_WEAPON", "FIELD_REPAIR_PULLBACK", "CONSCRIPT_MERGE")
DIM = 64 + 44 + 48 + 1
MAGIC, ROLLOUT_MAGIC = b"TTC2", b"TTR2"
MODEL, HEADER = struct.Struct("<4s3i"), struct.Struct("<4s11i5f")
FLOATS = ("sec", "logp", "margin", "hold", "read_sec", "end_sec", "hp0", "hp1", "progress")
ROW = np.dtype([(k,"<i4") for k in ("frame","sid","mask","action","status","target","point","alive")] +
               [(k,"<f4") for k in FLOATS] + [("x","<f4",(DIM,))])
assert ROW.itemsize == 696 and HEADER.size == 68


@dataclass(frozen=True)
class Backbone:
    path: Path
    gen: int
    sha256: str

    def metadata(self):
        return dict(model_path=str(self.path),base_gen=self.gen,model_sha256=self.sha256)


BACKBONES = {
    "5b": (
        Backbone(P5/"soviet/versions/53981b4b0955452bb372d97ef73d24ce/model.bin",1591,
                 "ff48f37af89838e75c780c4283518562496485ef1e6a396062654382d7328659"),
        Backbone(P5/"german/versions/31681f9fa85c4b6186bc6a3c96a1c594/model.bin",1599,
                 "1632e3317d25df1e93e03d5470d41646de7c82ec711e14cdc8d096b0c547d1c8"),
    ),
    "champion": tuple(Backbone(rt.CHAMPIONS[f],gen,rt.CHAMPION_SHA256[f])
                      for f,gen in zip(sp.SIDES,(1587,1595),strict=True)),
}


def backbone(side, name=DEFAULT_BACKBONE):
    if name not in BACKBONES or side not in (0,1):
        raise ValueError("Unknown TTC2 backbone or faction")
    base = BACKBONES[name][side]
    if (base.path.resolve(strict=True)!=base.path or sp.digest(base.path)!=base.sha256
            or sp.generation(base.path,side)!=base.gen):
        raise ValueError(f"Wrong frozen {name} backbone for {sp.SIDES[side]}")
    return base


def champion(side):
    return backbone(side,"champion").path


def base_for_generation(side,gen):
    for name,pair in BACKBONES.items():
        if pair[side].gen==gen:
            return name
    raise ValueError("Unknown TTC2 base generation")


def empty_observations(row):
    return row["pt"] == row["buildings"] == row["units"] == 0


def verify_observations(content, row):
    """Cross-check the Lua cache, native decisions and V4 totals before PPO."""
    initial = re.findall(r"Gym_Init OK [^\n]*? pts=(\d+) ", content)
    steps = re.findall(r"GYM_STEP #(\d+) [^\n]*? pts=(\d+)\([^\n]*? bDone=0x([0-9a-fA-F]+) ", content)
    if (len(initial)!=1 or int(initial[0])<=0 or empty_observations(row)
            or [int(i) for i,_,_ in steps if int(i)<=30] != list(range(1,min(30,row["mac"])+1))
            or any(n!=initial[0] or (int(i)<=30 and (int(mask,16)&1)==0) for i,n,mask in steps)
            or content.count("UNIT_SEEN t=")!=row["units"]
            or len(re.findall(r"BUILD_DONE t=\S+ tier=[1-4] ",content))!=row["buildings"]):
        raise ValueError("Inconsistent TTC2 point, producer or roster observations")
    row["points"] = int(initial[0])


def latest(faction,base_backbone="champion"):
    # The protected realtime_duel.py calls this one-argument API with 1587/1595.
    # New entry points explicitly pin the pair together via eval_sources.
    side = sp.SIDES.index(faction)
    return eval_sources([side],None,base_backbone)[side]


def save(path, side, gen, weights):
    w = np.asarray(weights,dtype="<f4")
    if side not in (0,1) or gen<0 or w.shape!=(9,DIM) or not np.isfinite(w).all() or w[0].any():
        raise ValueError("Invalid TTC2 checkpoint")
    with path.open("xb") as f:
        f.write(MODEL.pack(MAGIC, side, gen, DIM))
        f.write(w.tobytes())


def initial_weights():
    w = np.zeros((9,DIM))
    w[1:8,-1] = PRIOR
    return w


def control_weights():
    # Mirror :all-KEEP: in ttc2.h, independently of the training priors.
    w = np.zeros((9,DIM))
    w[1:8,-1] = -1.
    return w


def initialize(path, side):
    save(path, side, 0, initial_weights())


def load(path,side):
    raw = path.read_bytes()
    if len(raw)!=MODEL.size+9*DIM*4 or side not in (0,1):
        raise ValueError("Wrong TTC2 checkpoint size or side")
    magic,fac,gen,dim = MODEL.unpack_from(raw)
    w = np.frombuffer(raw,"<f4",offset=MODEL.size).reshape(9,DIM).astype(float)
    if (magic,fac,dim)!=(MAGIC,side,DIM) or gen<0 or not np.isfinite(w).all():
        raise ValueError("Bad TTC2 checkpoint")
    return gen,w


def policy(w,x,masks,temp=1.):
    masks = np.asarray(masks)
    if (masks.shape!=(len(x),) or not np.issubdtype(masks.dtype,np.integer)
            or not ((masks>=1)&(masks<=255)&((masks&1)==1)).all() or not .05<=temp<=100
            or not np.isfinite(x).all() or not np.isfinite(w).all()):
        raise ValueError("Invalid TTC2 policy inputs")
    legal = (masks[:,None] & (1<<np.arange(8)))!=0
    logits = np.where(legal, np.asarray(x,float)@w[:8].T/temp, -np.inf)
    logits -= logits.max(axis=1,keepdims=True)
    lp = logits - np.log(np.exp(logits).sum(axis=1,keepdims=True))
    return np.exp(lp), np.where(legal,lp,0.)


@dataclass
class Episode:
    generation: int
    sample: bool
    temp: float
    rows: np.ndarray
    returns: np.ndarray
    sign: int = 0


def delayed(rows,sign,own,other,hold):
    """Full outcome, VP result, change since decision and bounded local evidence.

    KEEP and ACT always receive the same scoring rule for the offered family.
    For a loss with nonpositive final dVP even the maximum shaping is < 2.
    """
    final = (own-other)/500.
    swing = np.clip(final-rows["margin"].astype(float)/500.,-1.,1.)
    team = 2.*sign + final + .75*swing + .5*(hold-rows["hold"].astype(float))
    alive = rows["alive"]
    hp = np.where(alive==0,-1.,np.clip(rows["hp1"]-rows["hp0"],-1.,.5))
    health = np.where(rows["mask"]==5,.10*np.minimum(0.,hp),.25*hp)
    local = health + .50*np.clip(rows["progress"],-1.,1.)
    return team + np.where((alive>=0)&(rows["end_sec"]>rows["sec"]+.1),local,0.)


def consume(path,source,side,row,pid,sample,temp,*,base_backbone=None):
    if source is None and sample:
        raise ValueError("The all-KEEP control cannot sample")
    # The visible adapter has already verified the V4 generation against the
    # pinned base file. The training collector also supplies the requested name.
    name = base_backbone or base_for_generation(side,row["gen"])
    base = BACKBONES[name][side]
    gen,w = (0,control_weights()) if source is None else load(source,side)
    if source is not None:
        verify_actor_base(source,side,name)
    raw = path.read_bytes()
    if len(raw)<HEADER.size:
        raise ValueError("Short TTC2 trajectory")
    h = HEADER.unpack_from(raw)
    if (h[:10]!=(ROLLOUT_MAGIC,side,base.gen,gen,row["worker"],pid,row["ep"],row["map_idx"],3,row["sign"])
            or row["gen"]!=base.gen or row["diff"]!=3 or h[9] not in (-1,1)
            or h[10]<0 or h[11]!=int(sample) or h[12:15]!=(*row["vp"],row["seconds"])
            or abs(h[15])>.45001 or h[16]!=np.float32(temp) or not all(map(math.isfinite,h[1:]))
            or len(raw)!=HEADER.size+h[10]*ROW.itemsize):
        raise ValueError("Mispaired TTC2 episode")
    r = np.frombuffer(raw,ROW,offset=HEADER.size)
    a,m,s = r["action"],r["mask"],r["status"]
    if (not all(np.isfinite(r[k]).all() for k in (*FLOATS,"x")) or not np.isin(a,range(8)).all()
            or not np.isin(s,range(6)).all() or ((a==0)!=(s==0)).any() or ((s==4)&(a!=4)).any()
            or (m & (1<<a)==0).any() or ((a!=0)&(r["read_sec"]<r["sec"])).any()
            or (r["read_sec"]>h[14]+.1).any() or (r["end_sec"]+.06<r["sec"]).any()
            or (r["end_sec"]>h[14]+.1).any() or (r["sid"]<=0).any() or (r["target"]<0).any()
            or (r["point"]<0).any() or (r["frame"]<=0).any() or (r["frame"]>row["mac"]).any()
            or (np.diff(r["frame"])<0).any() or (np.diff(r["sec"])<0).any() or (r["sec"]<0).any()
            or (abs(r["margin"])>500).any() or (abs(r["hold"])>.45001).any()
            or not np.isin(r["alive"],[-1,0,1]).all() or (abs(r["progress"])>2).any()
            or ((r["point"]==0)&(r["progress"]!=0)).any() or not (r["x"][:,-1]==1).all()
            or any(((r[k]<0)|(r[k]>1)).any() for k in ("hp0","hp1"))
            or len(set(zip(r["frame"],r["sid"])))!=len(r)):
        raise ValueError("Invalid TTC2 decisions")
    if not np.array_equal(r["x"][:,-8:-1],(m[:,None] & (1<<np.arange(1,8)))!=0):
        raise ValueError("TTC2 features disagree with the opportunity mask")
    # Natural termination can shorten, but cannot erase, an earlier outcome window.
    horizon = np.where(m & 16,40.,20.)
    if ((r["end_sec"]+.06 < np.minimum(r["sec"]+horizon,h[14]-1.6))).any():
        raise ValueError("Premature TTC2 outcome window")
    prob,lp = policy(w,r["x"],m,h[16])
    if (not np.allclose(lp[np.arange(len(r)),a],r["logp"],rtol=1e-5,atol=2e-6)
            or (not sample and not np.array_equal(prob.argmax(axis=1),a))):
        raise ValueError("Stale TTC2 policy or incorrect deterministic selection")
    row["tactical"] = dict(gen=gen,sample=sample,temperature=h[16],decisions=len(r),
        sha256=hashlib.sha256(raw).hexdigest(),logp_verified=True,choices=np.bincount(a,minlength=8).tolist(),
        opportunities=[int(np.count_nonzero(m&(1<<k))) for k in range(8)],
        effective=np.bincount(a[s==2],minlength=8).tolist(),statuses=np.bincount(s,minlength=6).tolist(),
        alive=int(sum(r["alive"]==1)),dead=int(sum(r["alive"]==0)),unknown=int(sum(r["alive"]<0)))
    return Episode(gen,sample,h[16],r,delayed(r,h[9],h[12],h[13],h[15]),h[9])


def _exposures(episodes):
    """Each family has unit mass. Repeated windows from one squad count less."""
    weights = []
    for e in episodes:
        m = e.rows["mask"]
        if not np.isin(m,MASKS).all():
            raise ValueError("Binary PPO requires exactly one alternative to KEEP")
        last = {}
        block = np.ones(len(m))
        for i,r in enumerate(e.rows):
            key = (r["sid"],r["mask"])
            t = float(r["sec"])
            block[i] = min(1.,max(.01,(t-last.get(key,t-20))/20))
            last[key] = t
        for mask in np.unique(m):
            ix = m==mask
            block[ix] /= np.sqrt(max(1.,block[ix].sum()))
        weights.append(block)
    mass = np.concatenate(weights)
    masks = np.concatenate([e.rows["mask"] for e in episodes])
    if not len(mass):
        raise ValueError("No alternative in this batch")
    for mask in np.unique(masks):
        ix = masks==mask
        mass[ix] /= mass[ix].sum()
    return mass


def family_weights(episodes):
    mass = _exposures(episodes)
    return mass/mass.sum()


def actor_advantages(targets, mass, previous, games):
    """One scalar critic per family, encoded in row 8's seven one-hot slots.

    Fit a weighted constant with one prior game's mass. This keeps a signal
    for singleton families. A game's terminal return is never subtracted
    using other decisions from the same game as a leave-one-out baseline.
    """
    value = (previous + games*float(mass@targets))/(games+1)
    residual = targets-value
    adv = residual/max(.2,math.sqrt(float(mass@(residual**2))))
    return adv, value


def _binary_logp(x, w, temp):
    z = (x@w)/temp
    return np.column_stack((-np.logaddexp(0.,z),-np.logaddexp(0.,-z)))


def _fit_actor(w, x, act, logp, mass, adv, temp, epochs, lr, clip, kl_limit):
    """Clipped Bernoulli surrogate and exact forward KL from the behaviour policy."""
    old = _binary_logp(x,w,temp)
    ix = (np.arange(len(x)),act.astype(int))
    if not np.allclose(old[ix],logp,rtol=1e-5,atol=2e-6):
        raise ValueError("Off-policy TTC2 batch")
    old_p = np.exp(old)
    current,lp = w.copy(),old
    # Bound the sum of all 157 contributions, including correlated hidden
    # states. The empirical mean KL alone permits a near-global argmax flip.
    envelope = np.maximum(1.,np.max(np.abs(x),axis=0))
    budget = MAX_LOGIT_STEP*min(1.,temp)
    mom,var = np.zeros_like(w),np.zeros_like(w)
    kl,accepted = 0.,0
    for step in range(1,epochs+1):
        ratio = np.exp(np.clip(lp[ix]-old[ix],-40,40))
        active = np.where(adv>=0,ratio<1+clip,ratio>1-clip)
        grad = (mass*active*adv*ratio*(act-np.exp(lp[:,1]))/temp)@x
        if not grad.any():
            break
        mom = .9*mom+.1*grad
        var = .999*var+.001*grad**2
        delta = lr*(mom/(1-.9**step))/(np.sqrt(var/(1-.999**step))+1e-8)
        # Retain the sparse, bias-only learning rate inside the joint budget.
        delta[-1] *= 10.
        cost = float(envelope@np.abs(delta))
        if cost>budget/epochs:
            delta *= (.99999*budget/epochs)/cost  # leave float32 rounding room
        for backtrack in range(16):
            trial = (current+delta*(.5**backtrack)).astype("<f4").astype(float)
            if envelope@np.abs(trial-w)>budget:
                continue
            trial_lp = _binary_logp(x,trial,temp)
            trial_kl = float(mass@np.sum(old_p*(old-trial_lp),axis=1))
            if math.isfinite(trial_kl) and trial_kl<=kl_limit:
                current,lp,kl,accepted = trial,trial_lp,max(trial_kl,0.),step
                break
        else:
            break  # Only this family exhausted its budget.
    return current,dict(steps=accepted,kl=kl,delta_bound=float(envelope@np.abs(current-w)),
                        max_abs_logit_step=float(np.max(np.abs(x@(current-w)))/temp),
                        bias_step=float(current[-1]-w[-1]),keep_before=float(mass@old_p[:,0]),
                        keep_after=float(mass@np.exp(lp[:,0])),
                        greedy_before=int((old[:,1]>old[:,0]).sum()),
                        greedy_after=int((lp[:,1]>lp[:,0]).sum()))


def update(w,gen,episodes,*,epochs=4,lr=.002,clip=.18,kl_limit=.02):
    """Independent on-policy Bernoulli updates. The KEEP row is never optimized."""
    if (not episodes or any(not e.sample or e.generation!=gen or e.temp!=episodes[0].temp for e in episodes)
            or not 0<lr<=.1 or not 0<clip<1 or not 0<kl_limit<1 or epochs<1
            or not .05<=episodes[0].temp<=100 or w.shape!=(9,DIM) or not np.isfinite(w).all()):
        raise ValueError("Invalid PPO batch")
    if w[0].any():
        raise ValueError("Binary PPO requires zero KEEP weights. Legacy actors are inference-only")
    rows = np.concatenate([e.rows for e in episodes])
    targets = np.concatenate([e.returns for e in episodes])
    if targets.shape!=(len(rows),) or not np.isfinite(targets).all() or not np.isfinite(rows["x"]).all():
        raise ValueError("Invalid PPO features or returns")
    exposure = _exposures(episodes)
    a,m = rows["action"],rows["mask"]
    lengths = [len(e.rows) for e in episodes]
    game_ids = np.repeat(np.arange(len(episodes)),lengths)
    lost = np.repeat([e.sign<0 for e in episodes],lengths)
    current = w.copy()
    details = {}
    for k,mask in enumerate(MASKS,1):
        ix = m==mask
        if not ix.any():
            continue
        if not np.isin(a[ix],(0,k)).all():
            raise ValueError("Invalid binary action")
        act = a[ix]==k
        mass = exposure[ix]
        games = len(np.unique(game_ids[ix]))
        slot = DIM-9+k
        adv,value = actor_advantages(targets[ix],mass,w[8,slot],games)
        # Both a positive ACT advantage and a negative KEEP advantage would
        # increase the escape logit. A lost game may provide neither signal.
        veto = (k==2) & lost[ix] & np.where(act,adv>0,adv<0)
        adv[veto] = 0.
        current[8,slot] = value
        current[k],stats = _fit_actor(w[k],rows["x"][ix].astype(float),act,rows["logp"][ix],
            mass,adv,episodes[0].temp,epochs,lr,clip,kl_limit)
        def mean(values, selected):
            return float(np.average(values[selected],weights=mass[selected])) if selected.any() else None
        details[ACTIONS[k]] = dict(**stats,games=games,opportunities=len(act),chosen=int(act.sum()),
            value=float(value),mean_return=float(mass@targets[ix]),act_return=mean(targets[ix],act),
            keep_return=mean(targets[ix],~act),act_advantage=mean(adv,act),keep_advantage=mean(adv,~act),
            losing_acts=int((lost[ix]&act).sum()),positive_losing_acts=int((lost[ix]&act&(adv>0)).sum()),
            vetoed_act=int((veto&act).sum()),vetoed_keep=int((veto&~act).sum()))
    if not np.isfinite(current).all():
        raise ValueError("Non-finite TTC2 update")
    mass = exposure/len(details)
    return current,dict(steps=max(d["steps"] for d in details.values()),kl=max(d["kl"] for d in details.values()),
                        decisions=len(rows),mean_return=float(mass@targets),by_family=details,
                        families=[int(np.count_nonzero(m==mask)) for mask in MASKS],
                        choices=np.bincount(a,minlength=8).tolist(),
                        effective=np.bincount(a[rows["status"]==2],minlength=8).tolist(),
                        keep_before=sum(d["keep_before"] for d in details.values())/len(details),
                        keep_after=sum(d["keep_after"] for d in details.values())/len(details),
                        episode_mass=np.bincount(game_ids,weights=mass,minlength=len(episodes)).tolist())


def training_request(map_id, faction):
    # Fast-forward is owned by the native burst loop, not the lobby's time scale.
    req = rt.smoke_gym.build_1v1_request(map_id, faction, 3)
    req = replace(req, runtime=replace(req.runtime, speed=1., suppress_present=True))
    if issues := req.validate():
        raise ValueError(issues)
    return req


def worker_config(a):
    side = sp.SIDES.index(a.faction)
    if (a.archive_replays or a.selfplay_german or not os.getenv("COH2_GYM_ARCHIVES") or a.explore
            or a.diff!=3 or a.tickets!=500 or bool(side)!=a.german_1v1 or not .05<=a.tactical_temp<=100
            or a.map_idx!=rt.map_index(a.map)):
        raise ValueError("Expected isolated TTC2 1v1 with a frozen backbone")
    # The protected worker already passes --model. Accept only an exact pin.
    model = a.model.resolve(strict=True)
    name = next((k for k,pair in BACKBONES.items() if pair[side].path==model),None)
    backbone(side,name)
    for key in ("TRACE_DIR","VISIBLE_DUEL_STAGE","DUPLEX_MJA","ANNEAL","HF_BIAS","BRIDGE","LEGACY_EVAL"):
        os.environ.pop("COH2_GYM_"+key,None)
    path = getattr(a,"tactical_"+a.faction)
    if not path or getattr(a,"tactical_"+sp.SIDES[1-side]):
        raise ValueError("Expected one matching TTC2 actor")
    if str(path)==CONTROL:
        if a.tactical_sample:
            raise ValueError("The all-KEEP control cannot sample")
        actor = CONTROL
    else:
        _,w = load(path,side)
        verify_actor_base(path,side,name)
        if a.tactical_sample and w[0].any():
            raise ValueError("Cannot train a legacy TTC2 checkpoint")
        actor = str(path.resolve(strict=True))
    os.environ.pop("COH2_TACTICAL_"+sp.SIDES[1-side].upper(),None)
    os.environ["COH2_TACTICAL_"+a.faction.upper()] = actor
    os.environ.update(COH2_TACTICAL_TEMP=str(a.tactical_temp),COH2_TACTICAL_SEED=str(a.tactical_seed),
                      COH2_TACTICAL_SAMPLE=str(int(a.tactical_sample)),COH2_FASTSIM_SKIP_UI="1")


def worker_args(side,source,folder,wid,map_id,seed,*,sample=True,base_backbone=DEFAULT_BACKBONE):
    faction = sp.SIDES[side]
    if sample and source is None:
        raise ValueError("Missing TTC2 training checkpoint")
    return [sys.executable,"-B",str(ROOT/"worker_loop.py"),"--worker-id",str(wid),
            "--faction",faction,"--diff","3","--tickets","500","--explore","0",
            "--model",str(backbone(side,base_backbone).path),"--map",map_id,"--map-idx",str(rt.map_index(map_id)),
            "--run-dir",str(folder),"--traj-dir",str(folder/"trajs"),"--stop-file",str(folder/"stop"),
            "--max-episodes","1","--summary-out",str(folder/"summary.json"),"--tactical-v2",
            "--tactical-"+faction,str(source) if source is not None else CONTROL,
            *(["--tactical-sample"] if sample else []),"--tactical-seed",str(seed),
            *(["--german-1v1"] if side else [])]


def verify_keep(content, row):
    """A zero actor count alone did not detect the old FLANK/FORT dispatches."""
    if (any(row["tactical"]["choices"][1:]) or
            re.search(r"TTC2_SENT [^\n]*\bop=(?:TTC2|FLANK|FORT)\b",content) or
            any(tag in content for tag in ("TTC2_LOCK ", "TTC2_READ ", "TTC2_REVIEW "))):
        raise ValueError("Unexpected order, lock or base review in all-KEEP control")


def _retryable_open(folder,wid,dll):
    """Match only the worker's bridge_log.open('rb') EINVAL after clean shutdown."""
    log = (folder/"worker.log").read_text("utf8",errors="replace")
    closed = re.findall(r"^\[TTC2\] pid=(\d+) private=True exited=1 rec=0 bridge=([a-f0-9]{64})$",log,re.M)
    error = re.search(r"OSError: \[Errno 22\] Invalid argument: (.+)$",log.rstrip())
    if (len(closed)!=1 or closed[0][1]!=dll or not error or log.count("Traceback (most recent call last):")!=1
            or not re.search(r'worker_loop\.py", line \d+, in main\n\s+with bridge_log\.open\("rb"\) as log:',log)
            or (folder/"summary.json").exists() or (folder/"stop").exists()):
        return False
    try:
        path = Path(ast.literal_eval(error[1]))
    except (TypeError,ValueError,SyntaxError):
        return False
    pid = closed[0][0]
    if (path.parent.parent!=folder.resolve() or not re.fullmatch(rf"bridge_w{wid:02d}_\d+",path.parent.name)
            or path.name!=f"coh2_frame_bridge_{pid}.log"):
        return False
    archived = folder/f"job_w{wid:02d}/native_logs"/path.name
    if archived.is_file():
        content = archived.read_text("utf8",errors="replace")
        if any(t in content for t in ("FATAL_"," ERR:","GYM_TRAJ_ERROR","fallback fresh init")):
            return False
    return True


class TrainingTimeout(RuntimeError):
    """Both attempts timed out without a terminal result or a trajectory."""


def _clean_timeout(args, folder, wid, dll, seconds):
    """Verify the private worker's exact timeout, identity and shutdown proof."""
    if any((folder/name).exists() for name in ("stop","summary.json","verified.json","training.ttraj",
                                               "evaluation.ttraj")) or any((folder/"trajs").glob("*")):
        return False
    worker = (folder/"worker.log").read_text("utf8",errors="replace").strip()
    match = re.fullmatch(
        rf"\[W{wid:02d}\] pid=(\d+) burst=8 threads=2 initial_gen=(\d+) diff=3\n"
        rf"\[W{wid:02d} WARN\] ep=1 timeout after {seconds}s; recycling worker\n"
        rf"\[TTC2\] pid=\1 private=True exited=1 rec=0 bridge={dll}",worker)
    if not match:
        return False
    pid,gen=match.groups()
    logs=folder/f"job_w{wid:02d}/native_logs"
    path=logs/f"coh2_frame_bridge_{pid}.log"
    if list(logs.glob("coh2_frame_bridge_*.log"))!=[path]:
        return False
    content=path.read_text("utf8",errors="replace")
    if any(tag in content for tag in ("FATAL_"," ERR:","GYM_TRAJ_ERROR","fallback fresh init",
                                      "GYM_EP_END","GYM_TRAJ_COMMIT","TACTICAL_COMMIT")):
        return False
    def arg(flag):
        return args[args.index("--"+flag)+1]
    faction=arg("faction")
    side=sp.SIDES.index(faction)
    if not any(pair[side].gen==int(gen) and pair[side].path==Path(arg("model")) for pair in BACKBONES.values()):
        return False
    actor=arg("tactical-"+faction)
    generation=0 if actor==CONTROL else load(Path(actor),side)[0]
    sample=int("--tactical-sample" in args)
    markers=(f"DLL control thread started. pid={pid}\n",
             f"hot-loaded model={arg('model')} fac={side} gen={gen}\n",
             f"TTC2_POLICY_SEED seed={arg('tactical-seed')} worker={wid}\n",
             f"TTC2_MODEL path={actor} dim={DIM} map={arg('map-idx')}\n",
             f"TACTICAL_LOAD ep=1 fac={side} base={gen} gen={generation} sample={sample} temp=1.000000\n",
             " cmd=shutdown ")
    return (all(content.count(s)==1 for s in markers)
            and content.count("TACTICAL_LOAD ")==content.count("hot-loaded model=")==1
            and rt.verify_start(content,faction,3,int(gen)))


def _run_worker(args, folder, wid, dll):
    retry_timeout=False
    for attempt in (1,2):
        folder.mkdir(parents=True,exist_ok=False)
        seconds=600 if retry_timeout else 300
        command=args+["--ep-timeout",str(seconds)] if retry_timeout else args
        try:
            with (folder/"worker.log").open("xb") as log:
                subprocess.run(command,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
            return attempt
        except subprocess.CalledProcessError as exc:
            timeout=exc.returncode==4 and _clean_timeout(args,folder,wid,dll,seconds)
            if not timeout and not (attempt==1 and exc.returncode==1 and _retryable_open(folder,wid,dll)):
                raise
            if attempt==2 and not (retry_timeout and timeout and "--tactical-sample" in args):
                raise
            # Quarantine just this private job. Do not overwrite or merge a
            # trajectory, PID, log or summary from a previous attempt.
            failed = folder.with_name(f"_failed_{folder.name}_{attempt:02d}")
            parent = folder.parent.resolve(strict=True)
            if (folder.resolve(strict=True)!=parent/folder.name or failed.resolve()!=parent/failed.name
                    or failed.exists() or sp.digest(BRIDGE)!=dll):
                raise
            folder.rename(failed)
            if attempt==2:
                raise TrainingTimeout(f"Two clean timeouts, preserved {failed}") from exc
            retry_timeout=timeout
            reason="300s timeout, retry with 600s" if timeout else "bridge_log.open errno=22"
            print(f"[TTC2 retry] {reason}, preserved {failed}",flush=True)
            time.sleep(.5)
            if (failed/"stop").exists() or sp.digest(BRIDGE)!=dll:
                raise


def rollout(job,*,sample=True,base_backbone=DEFAULT_BACKBONE):
    side,source,folder,wid,map_id,seed = job
    base = backbone(side,base_backbone)
    sha = sp.digest(source) if source is not None else None
    if source is not None:
        verify_actor_base(source,side,base_backbone)
    dll = sp.digest(BRIDGE)
    args = worker_args(*job,sample=sample,base_backbone=base_backbone)
    try:
        attempts = _run_worker(args,folder,wid,dll)
    except TrainingTimeout:
        if (not sample or source is None or sp.digest(source)!=sha
                or sp.digest(base.path)!=base.sha256 or sp.digest(BRIDGE)!=dll):
            raise ValueError("TTC2 identity changed during timeout recovery")
        raise
    rec, = json.loads((folder/"summary.json").read_text("utf8"))["episodes"]
    pid = rec["pid"]
    content = (folder/f"job_w{wid:02d}/native_logs/coh2_frame_bridge_{pid}.log").read_text("utf8",errors="replace")
    faction = sp.SIDES[side]
    gen = load(source,side)[0] if source is not None else 0
    marker = f"TACTICAL_LOAD ep=1 fac={side} base={base.gen} gen={gen} sample={int(sample)} temp=1.000000"
    actor = source if source is not None else CONTROL
    if (not rt.verify_start(content,faction,3,base.gen) or content.count(marker)!=1
            or content.count("TACTICAL_LOAD ")!=1 or content.count("TACTICAL_COMMIT ")!=1
            or f"TTC2_MODEL path={actor} dim={DIM} map={rt.map_index(map_id)}" not in content
            or content.count(f"TTC2_POLICY_SEED seed={seed} worker={wid}\n")!=1
            or content.count("hot-loaded model=")!=1
            or f"hot-loaded model={base.path} fac={side} gen={base.gen}" not in content
            or sp.digest(base.path)!=base.sha256
            or any(x in content for x in ("FATAL_"," ERR:","fallback fresh init","GYM_TRAJ_ERROR"))
            or (source is not None and sp.digest(source)!=sha) or sp.digest(BRIDGE)!=dll
            or f"rec=0 bridge={dll}" not in (folder/"worker.log").read_text("utf8",errors="replace")
            or (rec["worker"],rec["faction"],rec["map"],rec["ep"],rec["diff"],rec["own_team"])!=
               (wid,faction,map_id,1,3,1) or rec["winner_team"] not in (1,2)):
        raise ValueError(f"Unverified TTC2 session {folder}")
    key = f"w{wid:02d}_p{pid}_e0001"
    file, = (folder/"trajs").glob(f"traj_{key}_*.traj")
    row,_ = sp.read_v4(file,side,base.gen,diff=3)
    verify_observations(content,row)
    if ((row["worker"],row["ep"],row["map_idx"])!=(wid,1,rt.map_index(map_id))
            or (row["sign"]>0)!=(rec["winner_team"]==1) or list(row["vp"])!=rec["tickers"]):
        raise ValueError("Mismatched V4 outcome")
    trace = file.parent/f"tac_{key}.ttraj"
    ep = consume(trace,source,side,row,pid,sample,1.,base_backbone=base_backbone)
    expected = f"TACTICAL_COMMIT ep=1 fac={side} gen={gen} decisions={len(ep.rows)}"
    if not any(line.endswith(expected) for line in content.splitlines()):
        raise ValueError("TTC2 commit differs")
    row.update(**base.metadata(),base_backbone=base_backbone,attempts=attempts,actor_sha256=sha,bridge_sha256=dll,
               map_id=map_id,pid=pid,seed=seed,seed_scope="policy",control=source is None,
               reviews=content.count("TTC2_REVIEW "),locks=content.count("TTC2_LOCK "),
               repeats=dict(Counter(re.findall(r"TTC2_REPEAT t=\S+ sid=\d+ op=(\w+) kind=\w+",content))),
               failures=dict(Counter(re.findall(r"TTC2_CMD_FAIL t=\S+ op=(\w+)",content))),
               reasons=dict(Counter(re.findall(r"TTC2_PICK [^\n]+ reason=(\w+)",content))))
    if sum(row["failures"].values())!=row["cmd_fail"]:
        raise ValueError("Missing per-command TTC2 failure evidence")
    if source is None:
        verify_keep(content,row)
    (folder/"verified.json").write_text(json.dumps(row,indent=2),"utf8")
    mode = "train" if sample else "B" if source is None else "C"
    print(f"[TTC2 {mode}] {faction} {map_id} seed={seed} pid={pid} pts={row['points']} mac={row['mac']} "
          f"mic={row['mic']} pt={row['pt']} bldg={row['buildings']} units={row['units']} "
          f"mt={row['mt']} cmd={row['cmd_ok']}/{row['cmd_fail']} "
          f"families={row['tactical']['opportunities'][1:]}",flush=True)
    # Evaluation needs the same HP, capture, mask and hidden-state evidence.
    # Keep it separate from training and preserve the native sample flag.
    file.unlink()
    trace.rename(folder/("training.ttraj" if sample else "evaluation.ttraj"))
    return ep if sample else row


def prepare(a):
    sides = range(2) if a.faction=="both" else [sp.SIDES.index(a.faction)]
    maps = a.maps.split(",")
    for m in maps:
        rt.map_index(m)
        for j in sides:
            training_request(m, sp.SIDES[j])
    for j in sides:
        backbone(j,a.base_backbone)
    BRIDGE.resolve(strict=True)
    return sides,maps


def train(a):
    sides,maps = prepare(a)
    root = RUNS/(time.strftime("%Y%m%d_%H%M%S")+f"_{os.getpid()}")
    root.mkdir(parents=True,exist_ok=False)
    bases = {sp.SIDES[j]:backbone(j,a.base_backbone).metadata() for j in sides}
    settings = dict(vars(a),bases=bases,priors=PRIOR,policy="binary_ppo",max_logit_step=MAX_LOGIT_STEP,
                    bridge_sha256=sp.digest(BRIDGE))
    (root/"settings.json").write_text(json.dumps(settings,indent=2),"utf8")
    sources = {}
    for j in sides:
        src = root/"round_00000"/sp.SIDES[j]/NAME
        src.parent.mkdir(parents=True)
        initialize(src,j)
        sources[j]=src
    with isolated_stage.private_archive_pool(human=True), ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i in range(1,a.rounds+1):
            folder = root/f"round_{i:05d}"
            jobs = [(j,sources[j],folder/sp.SIDES[j]/f"game_{k:03d}",k*2+j,
                     maps[((i-1)*a.batch+k)%len(maps)],a.seed+i*10000+2*k+j)
                    for k in range(a.batch) for j in sides]
            episodes = {j:[] for j in sides}
            skipped = {j:[] for j in sides}
            def collect(job):
                try:
                    return rollout(job,base_backbone=a.base_backbone)
                except TrainingTimeout:
                    if a.batch<8:
                        raise
                    return None
            for job,e in zip(jobs,pool.map(collect,jobs),strict=True):
                if e is None:
                    j,_,dest,wid,map_id,seed=job
                    skipped[j].append(dict(game=dest.name,worker=wid,map_id=map_id,seed=seed,
                                           reason="timeout",timeouts_s=[300,600]))
                    print(f"[TTC2 skipped] {dest} {map_id} after two clean timeouts",flush=True)
                    continue
                episodes[job[0]].append(e)
            if any(len(skipped[j])>1 for j in sides):
                raise TrainingTimeout("More than one missing game per faction, round not published")
            if sp.digest(BRIDGE)!=settings["bridge_sha256"]:
                raise ValueError("TTC2 bridge changed during training")
            receipt = {}
            for j in sides:
                gen,w = load(sources[j],j)
                base = backbone(j,a.base_backbone)
                new,stats = update(w,gen,episodes[j],lr=a.lr,epochs=a.epochs)
                path = folder/sp.SIDES[j]/NAME
                save(path,j,gen+1,new)
                load(path,j)
                receipt[sp.SIDES[j]]=dict(**stats,games=len(episodes[j]),skipped=skipped[j],
                    sha256=sp.digest(path),parent=sp.digest(sources[j]),
                    **base.metadata(),base_backbone=a.base_backbone,policy="binary_ppo")
                sources[j]=path
            tmp = folder/"complete.tmp"
            tmp.write_text(json.dumps(receipt,indent=2),"utf8")
            tmp.rename(folder/"complete.json")
            print(folder,receipt,flush=True)
    return folder


def verify_actor_base(src,side,name):
    """An exported standalone TTC2 has no provenance bytes. Check published pairs."""
    marker = src.parent.parent/"complete.json"
    if not marker.is_file():
        return
    receipt = json.loads(marker.read_text("utf8"))[sp.SIDES[side]]
    base = BACKBONES[name][side]
    # Prior to the backbone switch, 1587/1595 were mandatory in the DLL.
    if (receipt.get("base_backbone","champion")!=name or sp.digest(src)!=receipt["sha256"]
            or ("base_backbone" in receipt and any(receipt.get(k)!=v for k,v in base.metadata().items()))):
        raise ValueError(f"TTC2 checkpoint or base mismatch for {name}: {src}")
    if receipt.get("policy")=="binary_ppo" and load(src,side)[1][0].any():
        raise ValueError("Published binary actor has a nonzero KEEP row")


def eval_sources(sides, path, base_backbone=DEFAULT_BACKBONE):
    """Pin one complete round for all requested factions before starting any worker."""
    root = Path(path).resolve(strict=True) if path else RUNS
    if path and (root/"complete.json").is_file():
        markers = [root/"complete.json"]
    else:
        markers = sorted(root.glob("round_*/complete.json" if path else "*/round_*/complete.json"),reverse=True)
    for marker in markers:
        receipt = json.loads(marker.read_text("utf8"))
        if not all(sp.SIDES[j] in receipt for j in sides):
            continue
        if any(receipt[sp.SIDES[j]].get("base_backbone","champion")!=base_backbone for j in sides):
            if path:
                raise ValueError(f"Wrong TTC2 backbone for {marker.parent}, requested {base_backbone}")
            continue
        if any(empty_observations(json.loads(p.read_text("utf8"))) for j in sides
               for p in (marker.parent/sp.SIDES[j]).glob("game_*/verified.json")):
            if path:
                raise ValueError(f"Empty observations in {marker.parent}")
            continue
        sources = {}
        for j in sides:
            faction = sp.SIDES[j]
            src = marker.parent/faction/NAME
            verify_actor_base(src,j,base_backbone)
            if load(src,j)[0]<=0:
                raise ValueError(f"Invalid published TTC2 round {marker.parent}")
            sources[j] = src
        return sources
    raise FileNotFoundError(f"No complete {base_backbone} TTC2 round for the requested factions under {root}")


def summarize(rows):
    n = len(rows)
    def average(key):
        return sum(r[key] for r in rows)/n
    def per_minute(key):
        return sum(60*r[key]/r["seconds"] for r in rows)/n
    def totals(key):
        return dict(sum((Counter(r[key]) for r in rows),Counter()))
    actions = {ACTIONS[i]:{key:sum(r["tactical"][key][i] for r in rows)
                          for key in ("opportunities","choices","effective")} for i in range(1,8)}
    wins = sum(r["sign"]>0 for r in rows)
    return dict(games=n,wins=wins,win_rate=wins/n,mean_dvp=sum(r["vp"][0]-r["vp"][1] for r in rows)/n,
                mean_seconds=average("seconds"),mean_mic=average("mic"),mean_pt=average("pt"),
                mean_cmd_ok=average("cmd_ok"),max_cmd_ok=max(r["cmd_ok"] for r in rows),
                cmd_per_min=per_minute("cmd_ok"),mic_per_min=per_minute("mic"),pt_per_min=per_minute("pt"),
                cmd_fail=sum(r["cmd_fail"] for r in rows),failures=totals("failures"),repeats=totals("repeats"),
                reviews=sum(r["reviews"] for r in rows),reasons=totals("reasons"),
                keep=sum(r["tactical"]["choices"][0] for r in rows),actions=actions)


def print_summary(faction,arm,stats):
    print(f"{faction} {arm}   {stats['wins']}/{stats['games']} wins ({stats['win_rate']:.1%})  "
          f"dVP={stats['mean_dvp']:+.1f}  mic={stats['mean_mic']:.1f} pt={stats['mean_pt']:.1f}  "
          f"mic/min={stats['mic_per_min']:.1f} pt/min={stats['pt_per_min']:.1f}  "
          f"cmd/game={stats['mean_cmd_ok']:.1f} cmd/min={stats['cmd_per_min']:.1f}  "
          f"failures={stats['cmd_fail']} repeats={sum(stats['repeats'].values())} KEEP={stats['keep']}")
    print(f"{'action':<27} {'candidates':>11} {'selected':>10} {'confirmed':>10}")
    for name,d in stats["actions"].items():
        print(f"{name:<27} {d['opportunities']:>11} {d['choices']:>10} {d['effective']:>10}")


def ablate(src,side,dest,actions):
    """Disable other binary heads in a private deterministic evaluation copy."""
    if not actions or not set(actions)<=set(ACTIONS[1:]):
        raise ValueError("Unknown or empty TTC2 action selection")
    gen,w=load(src,side)
    if w[0].any():
        raise ValueError("Ablation requires a binary TTC2 actor")
    for k,name in enumerate(ACTIONS[1:],1):
        if name not in actions:
            w[k]=0.
            w[k,-1]=-1.  # exactly the native B logit for this opportunity
    dest.parent.mkdir(parents=True,exist_ok=False)
    save(dest,side,gen,w)
    return dest


def evaluate(a, trained=None):
    sides,maps = prepare(a)
    sources = {} if a.all_keep else eval_sources(sides,trained or a.eval_run,a.base_backbone)
    bases = {sp.SIDES[j]:backbone(j,a.base_backbone).metadata() for j in sides}
    hashes = {j:sp.digest(src) for j,src in sources.items()}
    dll = sp.digest(BRIDGE)
    root = EVALS/(time.strftime("%Y%m%d_%H%M%S")+f"_{os.getpid()}")
    root.mkdir(parents=True,exist_ok=False)
    selection=getattr(a,"eval_actions",None)
    original=sources.copy()
    original_hashes=hashes.copy()
    if selection:
        sources={j:ablate(src,j,root/"ablation"/sp.SIDES[j]/NAME,selection)
                 for j,src in original.items()}
        hashes={j:sp.digest(src) for j,src in sources.items()}
    settings = dict(maps=maps,batch=a.batch,seed=a.seed,seed_scope="policy",world_seed_verified=False,
                    sample=False,bridge_sha256=dll,base_backbone=a.base_backbone,bases=bases,
                    actors={sp.SIDES[j]:dict(path=str(src),sha256=hashes[j]) for j,src in sources.items()})
    if selection:
        settings.update(eval_actions=selection,original_actors={
            sp.SIDES[j]:dict(path=str(src),sha256=original_hashes[j]) for j,src in original.items()})
    (root/"settings.json").write_text(json.dumps(settings,indent=2),"utf8")
    print(f"[TTC2 eval] {root}   deterministic policies, paired policy seeds, world RNG unverified",flush=True)
    arms = ["B"] if a.all_keep else ["B","C"]
    def run_pair(task):
        j,k = task
        fac,wid = sp.SIDES[j],2*k+j
        m,seed = maps[k%len(maps)],a.seed+wid
        pair = {}
        # Keep the same worker ID and seed within a pair. Alternate arm order
        # across repeats of each map, without running the same worker twice at once.
        for arm in (arms if (k//len(maps))%2==0 else reversed(arms)):
            src = None if arm=="B" else sources[j]
            folder = root/fac/f"pair_{k:03d}"/arm
            row = rollout((j,src,folder,wid,m,seed),sample=False,base_backbone=a.base_backbone)
            t = row["tactical"]
            if selection and any(t["choices"][i] for i in range(1,8) if ACTIONS[i] not in selection):
                raise ValueError(f"Excluded TTC2 action selected in {folder}")
            if ((row["faction"],row["map_id"],row["seed"],row["worker"],row["bridge_sha256"],
                 row["actor_sha256"],row["model_sha256"]) !=
                (fac,m,seed,wid,dll,None if arm=="B" else hashes[j],bases[fac]["model_sha256"])
                or t["sample"] or (arm=="B" and any(t["choices"][1:]))):
                raise ValueError(f"Mismatched TTC2 evaluation arm {folder}")
            pair[arm]=row
        return j,pair

    groups = {j:[] for j in sides}
    tasks = [(j,k) for k in range(a.batch) for j in sides]
    with isolated_stage.private_archive_pool(human=True), ThreadPoolExecutor(max_workers=a.workers) as pool:
        for j,pair in pool.map(run_pair,tasks):
            groups[j].append(pair)
    report = {}
    for j,pairs in groups.items():
        fac = sp.SIDES[j]
        backbone(j,a.base_backbone)
        if j in sources and (sp.digest(sources[j])!=hashes[j] or sp.digest(original[j])!=original_hashes[j]):
            raise ValueError("TTC2 checkpoint changed during evaluation")
        result = report[fac] = {}
        for arm in arms:
            rows = [p[arm] for p in pairs]
            stats = result[arm] = summarize(rows)
            stats["by_map"] = {m:summarize([r for r in rows if r["map_id"]==m])
                               for m in dict.fromkeys(r["map_id"] for r in rows)}
            print_summary(fac,arm,stats)
        if "C" in result:
            b,c = result["B"],result["C"]
            inactive=sum(not any(p["C"]["tactical"]["choices"][1:]) for p in pairs)
            result["paired"] = dict(win_rate_delta=c["win_rate"]-b["win_rate"],
                                    mean_dvp_delta=c["mean_dvp"]-b["mean_dvp"],
                                    c_games_without_actions=inactive,
                                    wins_gained=sum(p["C"]["sign"]>p["B"]["sign"] for p in pairs),
                                    wins_lost=sum(p["C"]["sign"]<p["B"]["sign"] for p in pairs))
            print(f"{fac} C-B   win rate {result['paired']['win_rate_delta']:+.1%}  "
                  f"dVP {result['paired']['mean_dvp_delta']:+.1f}  C with no actions {inactive}/{len(pairs)}")
    dest = root/"summary.json"
    dest.write_text(json.dumps(report,indent=2),"utf8")
    print(dest,flush=True)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",action="store_true",required=True,help="Run private 1v1 games vs expert AI")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--eval",action="store_true",help="Read-only deterministic B vs C evaluation")
    mode.add_argument("--eval-after",action="store_true",help="Evaluate the exact final round after training")
    p.add_argument("--all-keep",action="store_true",help="With --eval, run only control B (no TTC2 file needed)")
    p.add_argument("--eval-run",help="With --eval, select a training directory or complete round for C")
    p.add_argument("--eval-actions",nargs="+",choices=ACTIONS[1:],
                   help="Only enable these C heads in a private deterministic evaluation copy")
    p.add_argument("--faction",choices=["both",*sp.SIDES],default="both")
    p.add_argument("--base-backbone",choices=BACKBONES,default=DEFAULT_BACKBONE,
                   help="Frozen 1v1 backbone for training and both eval arms (default: 5b)")
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--batch",type=int,default=4,help="Games per faction per update or evaluation arm")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--maps",default="crossroads,novgorod_outskirts,angoville,arnhem_checkpoint")
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    if min(a.rounds,a.batch,a.workers,a.epochs)<1 or not 0<a.lr<=.1 or not 0<=a.seed<2**64-a.rounds*10000-2*a.batch:
        p.error("Invalid training settings")
    if (a.all_keep or a.eval_run) and not a.eval or (a.all_keep and a.eval_run):
        p.error("Use --all-keep or --eval-run only with --eval, never together")
    if a.eval_actions and (a.all_keep or not (a.eval or a.eval_after)):
        p.error("--eval-actions requires a C arm (--eval or --eval-after)")
    if a.eval:
        evaluate(a)
    else:
        trained = train(a)
        if a.eval_after:
            evaluate(a,trained)


if __name__=="__main__":
    main()
