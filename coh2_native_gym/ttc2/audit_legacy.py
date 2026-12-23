"""Read the four pre-binary PPO rounds and the paired evaluation, without a game runtime."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"checkpoints_tactical_v2/20261217_223551_47656"
EVAL = ROOT/"eval_tactical_v2/20261217_232716_53836"


def read(path):
    return json.loads(path.read_text("utf8"))


def inspect(files, actor):
    """Reconstruct binary probabilities from the selected action's six-decimal logp."""
    probabilities = defaultdict(list)
    reasons = Counter()
    masks = Counter()
    cap_locks = cap_decisions = overlap = evade = wins = dvp = 0
    episodes = []
    for file in files:
        row = read(file)
        assert row["actor_sha256"]==actor and row["tactical"]["logp_verified"]
        log, = file.parent.glob("job_*/native_logs/coh2_frame_bridge_*.log")
        text = log.read_text("utf8",errors="replace")
        locks = re.findall(r"TTC2_LOCK [^\n]*? id=(\d+) sid=\d+ act=2 blocked=CAP\b",text)
        cap_locks += len(locks)
        cap_decisions += len(set(locks))
        picks = re.findall(r"TTC2_PICK .*",text)
        assert len(picks)==row["tactical"]["decisions"]
        margin = row["vp"][0]-row["vp"][1]
        wins += int(row["sign"]>0)
        dvp += margin
        last = {}
        episode = []
        for line in picks:
            fields = dict(re.findall(r"(\w+)=(\S+)",line))
            m,a,sid,t = int(fields["mask"]),int(fields["act"]),int(fields["sid"]),float(fields["t"])
            masks[m] += 1
            chosen = math.exp(float(fields["logp"]))
            if m.bit_count()==2:
                probabilities[m.bit_length()-1].append(chosen if a else 1-chosen)
            if m&4:
                reasons[fields["reason"]] += 1
                evade += int(a==2)
                overlap += int(t-last.get((sid,2),-100)<20)
            weights = np.zeros(7)
            for k in range(1,8):
                if m & (1<<k):
                    dt = t-last.get((sid,k),t-20)
                    weights[k-1] = min(1.,max(.01,dt/20))
                    last[sid,k] = t
            # At the first PPO step the ratio is 1. Only the sign and final
            # dVP terms are recoverable constants within an episode. Their
            # leave-one-out subtraction is exactly 75% in these games.
            result = .35*.25*(2.5*row["sign"]+1.4*margin/500)
            # For a multi-option pick other than EVADE, 0 <= p2 <= 1-pick.
            lo = hi = 0.
            if a==2:
                lo = hi = 1-chosen
            elif m&4:
                lo = chosen-1
                hi = lo if m==5 else 0.
            episode.append((weights,sorted((lo*result,hi*result))))
        assert len(episode)>1
        episodes.append(episode)
    stats = {}
    for k,v in sorted(probabilities.items()):
        p = np.asarray(v)
        z = np.log(p/(1-p))
        stats[k] = dict(binary=len(v),above_half=int((p>.5).sum()),mean_p=float(p.mean()),
                        logit_min_median_max=np.quantile(z,[0,.5,1]).tolist())
    # Old family_weights: divide each game's family exposure by its square
    # root, equalize family mass, then sum the columns for each decision.
    weights = []
    bounds = []
    for episode in episodes:
        w = np.stack([r[0] for r in episode])
        weights.append(w/np.sqrt(np.maximum(1.,w.sum(axis=0))))
        bounds.extend(r[1] for r in episode)
    w = np.concatenate(weights)
    counts = w.sum(axis=0)
    mass = (w/np.where(counts>0,counts,1.)).sum(axis=1)/np.count_nonzero(counts)
    return dict(games=len(episodes),wins=wins,mean_dvp=dvp/len(episodes),masks=dict(masks),
                binary=stats,evade_choices=evade,evade_opportunities=sum(reasons.values()),
                reasons=dict(reasons),overlapping_evade_windows=overlap,blocked_cap_ticks=cap_locks,
                evade_decisions_blocking_cap=cap_decisions,
                result_bias_gradient_bounds_before_rms=(mass@np.asarray(bounds)).tolist())


def report():
    summary = read(EVAL/"summary.json")
    result = {}
    for fac in ("soviet","german"):
        rounds = []
        actor = None
        for i in range(5):
            rd = RUN/f"round_{i:05d}"
            raw = (rd/fac/"tactical_branch_v2.bin").read_bytes()
            w = np.frombuffer(raw,"<f4",offset=16).reshape(9,157).astype(float)
            digest = sha256(raw).hexdigest()
            if i:
                receipt = read(rd/"complete.json")[fac]
                assert (actor,digest)==(receipt["parent"],receipt["sha256"])
                data = inspect(sorted((rd/fac).glob("game_*/verified.json")),actor)
                assert data["evade_choices"]==receipt["choices"][2]
                assert data["evade_opportunities"]==receipt["families"][1]
                rounds.append(dict(**data,kl=receipt["kl"],keep_bias=w[0,-1],
                                   keep_norm_without_bias=float(np.linalg.norm(w[0,:-1]))))
            actor = digest
        files = sorted((EVAL/fac).glob("pair_*/C/verified.json"))
        assert len(files)==8 and read(EVAL/"settings.json")["actors"][fac]["sha256"]==actor
        b_wins = b_dvp = 0
        for file in files:
            b,c = read(file.parents[1]/"B/verified.json"),read(file)
            for key in ("worker","map_id","seed","model_sha256","bridge_sha256","gen","diff"):
                assert b[key]==c[key]
            assert b["control"] and not any(b["tactical"]["choices"][1:]) and not c["control"]
            assert not b["tactical"]["sample"] and not c["tactical"]["sample"]
            b_wins += int(b["sign"]>0)
            b_dvp += b["vp"][0]-b["vp"][1]
        assert (b_wins,b_dvp/8)==(summary[fac]["B"]["wins"],summary[fac]["B"]["mean_dvp"])
        c = inspect(files,actor)
        c.pop("result_bias_gradient_bounds_before_rms")
        assert c["mean_dvp"]==summary[fac]["C"]["mean_dvp"]
        assert c["evade_choices"]==summary[fac]["C"]["actions"]["EVADE_THREAT"]["choices"]
        result[fac] = dict(rounds=rounds,B=dict(wins=b_wins,mean_dvp=b_dvp/8),C=c,paired=summary[fac]["paired"])
    return result


if __name__=="__main__":
    print(json.dumps(report(),indent=2))
