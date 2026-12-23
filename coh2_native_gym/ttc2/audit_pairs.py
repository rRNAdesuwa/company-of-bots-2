"""Offline audit of the three December 18 pairs and the five complete training rounds."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tactical_v2_ppo as ppo

RUN = ppo.RUNS/"20261218_001245_5412"
EVALS = {"G01": "20261218_011358_61560", "S03": "20261218_012419_80552", "S04": "20261218_013635_2652"}
OUT = ROOT/"hook/build/tactical_v2/pairs_audit.json"
EVENT = re.compile(r"\b(TTC2_\w+|GYM_STEP|BUILD_\w+|GYM_FIRST_MT|UNIT_SEEN) ")


def read(path):
    return json.loads(path.read_text("utf8"))


def records(text):
    indexed = defaultdict(list)
    for i,line in enumerate(text.splitlines(),1):
        if m := EVENT.search(line):
            fields = dict(re.findall(r"(\w+)=(\S+)",line))
            if "t" in fields:
                fields["t"] = float(fields["t"])
            indexed[m[1]].append(dict(fields,line=i,raw=line))
    return indexed


def stationary_misses(samples):
    count = peak = 0
    for s in samples:
        green = s["cover"]=="2" and s["protected"]=="1" and float(s["distance"])<=2.8
        count = count+1 if s["moving"]=="0" and not green else 0
        peak = max(peak,count)
    return peak


def game(path, settings, actor):
    row = read(path/"verified.json")
    t = row["tactical"]
    fac,pid,wid = row["faction"],row["pid"],row["worker"]
    base = ppo.backbone(ppo.sp.SIDES.index(fac))
    sha = settings["actors"][fac]["sha256"] if actor else None
    assert row["control"]==bool(not actor) and row["actor_sha256"]==sha
    assert settings["bases"][fac]==base.metadata() and row["model_sha256"]==base.sha256
    assert row["gen"]==base.gen and row["base_backbone"]=="5b" and row["diff"]==3
    assert row["bridge_sha256"]==settings["bridge_sha256"] and not t["sample"] and t["logp_verified"]
    log, = path.glob("job_*/native_logs/coh2_frame_bridge_*.log")
    assert log==path/f"job_w{wid:02d}/native_logs/coh2_frame_bridge_{pid}.log"
    text = log.read_text("utf8",errors="replace")
    assert ppo.rt.verify_start(text,fac,3,base.gen,t["gen"])
    assert f"TTC2_POLICY_SEED seed={row['seed']} worker={wid}\n" in text
    assert f"TTC2_MODEL path={actor or ppo.CONTROL} dim=157 map={row['map_idx']}\n" in text
    assert text.count("TACTICAL_COMMIT ")==text.count("GYM_TRAJ_COMMIT ")==1
    assert text.count("GYM_EP_END ")==1 and "GYM_TRAJ_ERROR" not in text and " ERR:" not in text
    assert f"pid={pid} private=True exited=1 rec=0 bridge={row['bridge_sha256']}" in (path/"worker.log").read_text()
    ppo.verify_observations(text,row)
    if not actor:
        ppo.verify_keep(text,row)
    rec, = read(path/"summary.json")["episodes"]
    assert rec["pid"]==pid and rec["worker"]==wid and rec["map"]==row["map_id"]
    assert rec["tickers"]==row["vp"] and rec["won"]==(row["sign"]>0) and rec["own_team"]==1
    assert rec["winner_team"]==(1 if row["sign"]>0 else 2)
    lines = records(text)
    picks = lines["TTC2_PICK"]
    assert [int(s["id"]) for s in picks]==list(range(1,t["decisions"]+1))
    assert len(lines["TTC2_LOCK"])==row["locks"]
    for s in picks:
        k,a = int(s["mask"]).bit_length()-1,int(s["act"])
        assert int(s["mask"])==1+2**k and a in (0,k)
        prob = math.exp(float(s["logp"]))
        s.update(k=k,a=a,prob=prob if a else 1-prob)
        assert (s["prob"]>.5)==bool(a) or abs(s["prob"]-.5)<1e-6
    actions = [s for s in picks if s["a"]]
    assert len(actions)==len(lines["TTC2_SENT"]) and all(s["sent"]=="1" for s in lines["TTC2_SENT"])
    by_id = defaultdict(lambda:defaultdict(list))
    for kind in ("READ","COVER","LOCK","MOTION","REPAIR"):
        for s in lines["TTC2_"+kind]:
            pick = picks[int(s["id"])-1]
            assert s["sid"]==pick["sid"] and s["act"]==pick["act"] and pick["a"]
            by_id[s["id"]][kind].append(s)
    units = {s["sid"]:s["bp"] for s in lines["UNIT_SEEN"]}
    if fac=="german":
        assert sum(s["bp"]=="panzer_iv_squad_mp" for s in lines["UNIT_SEEN"])==row["mt"]
    for s in actions:
        records_for_pick = by_id[s["id"]]
        first,*later = records_for_pick["READ"]
        assert first["status"]=="1" and first["call"]=="true" and later
        end = later[-1]
        assert end["target"]==s["target"] and end["status"] in ("2","5")
        locks = records_for_pick["LOCK"]
        s.update(status=int(end["status"]),result=end["raw"],read_line=end["line"],duration=end["t"]-s["t"],
                 locks=Counter(z["blocked"] for z in locks),lock_lines=[z["line"] for z in locks])
        if s["a"]==3:
            s["stationary_misses"] = stationary_misses(records_for_pick["COVER"])
        if s["a"]==5 and s["status"]==2:
            assert end["weapon"]==s["target"]
            s["crew_bp"] = units[end["crew"]]
        if s["a"]==6:
            s["helper_locks"] = Counter(z["blocked"] for z in locks if z["actor"]==s["target"])
            if s["status"]==2:
                s["hp_gain"] = float(end["hp1"])-float(end["hp0"])
        if s["a"]==1 and "gain" in end:
            s["gain"] = float(end["gain"])
            s["min_dot"] = min(float(z["dot"]) for z in records_for_pick["MOTION"])
    for k in range(1,8):
        assert [sum(s["k"]==k for s in picks),sum(s["a"]==k for s in actions),
                sum(s["a"]==k and s["status"]==2 for s in actions)]==[
                    t[name][k] for name in ("opportunities","choices","effective")]
    builds = []
    for b in lines["BUILD_SENT"]:
        if b["tier"]=="99":
            continue
        stop = min((x for x in lines["BUILD_DONE"]+lines["BUILD_UNCONFIRMED"]
                    if x["tier"]==b["tier"] and x["t"]>=b["t"]),key=lambda s:s["t"],default=None)
        # BUILD_* timestamps round to .1 s and READ to .001 s. The native log
        # resolves a release immediately preceding BUILD_SENT on the same tick.
        overlap = [s["id"] for s in actions if (s["sid"]==b["sid"] or (s["a"]==6 and s["target"]==b["sid"]))
                   and (not stop or s["line"]<stop["line"]) and s["read_line"]>b["line"]]
        builds.append(dict(sent=b,end=stop,overlap=overlap))
    prev = {}
    merge = [s for s in picks if s["k"]==7]
    repeat = 0
    for s in merge:
        repeat += s["t"]-prev.get(s["sid"],-100)<=1.6
        prev[s["sid"]] = s["t"]
    first = min((s["read_line"] for s in actions if s["a"]==5 and s["status"]==2),default=math.inf)
    result = dict(log=str(log.relative_to(ROOT)),sha256=ppo.sp.digest(log),pid=pid,worker=wid,
                  map=row["map_id"],seed=row["seed"],win=row["sign"]>0,dvp=int(row["vp"][0]-row["vp"][1]),
                  seconds=row["seconds"],buildings=row["buildings"],mt=row["mt"],first_mt=lines["GYM_FIRST_MT"][0],
                  t3=row["t3_sec"],t4=row["t4_sec"],builds=builds,actions=actions,
                  merge=len(merge),merge_repeat=repeat,merge_before_first_crew=sum(s["line"]<first for s in merge),
                  vp_steps={s["t"]:s["vp"].strip(")") for s in lines["GYM_STEP"]},counts=t)
    return result,picks


def action_summary(picks):
    stats = {}
    for k in range(1,8):
        offered = [s for s in picks if s["k"]==k]
        acts = [s for s in offered if s["a"]]
        ok = [s for s in acts if s["status"]==2]
        stats[ppo.ACTIONS[k]] = dict(n=len(offered),chosen=len(acts),effective=len(ok),
            mean_probability=sum(s["prob"] for s in offered)/len(offered) if offered else None,
            bases=Counter(s["base"] for s in acts),donors=Counter(s["bp"] for s in acts),
            confirmed_by_unit=Counter(s["bp"] for s in ok),cap_windows=sum("CAP" in s["locks"] for s in acts),
            lock_ticks=sum((Counter(s["locks"]) for s in acts),Counter()),
            window_seconds=sum(s["duration"] for s in acts),failures=Counter(
                s["result"].split("target=")[1].split()[1] for s in acts if s["status"]!=2))
    return stats


def evaluation(label, run):
    root = ppo.EVALS/run
    settings = read(root/"settings.json")
    assert not settings["world_seed_verified"] and not settings["sample"] and settings["seed_scope"]=="policy"
    fac, = settings["actors"]
    src = RUN/f"round_{int(label[1:]):05d}"/fac/ppo.NAME
    assert settings["actors"][fac]==dict(path=str(src),sha256=ppo.sp.digest(src))
    expected = read(root/"summary.json")[fac]
    pairs,picks = [],[]
    for i,map_id in enumerate(settings["maps"]):
        path = root/fac/f"pair_{i:03d}"
        b,_ = game(path/"B",settings,None)
        c,events = game(path/"C",settings,src)
        assert b["map"]==c["map"]==map_id and b["worker"]==c["worker"] and b["seed"]==c["seed"]
        cut = min((s["t"] for s in c["actions"]),default=math.inf)
        delta = next(([t,b["vp_steps"][t],v] for t,v in c["vp_steps"].items()
                      if t<cut and t in b["vp_steps"] and b["vp_steps"][t]!=v),None)
        pairs.append(dict(idx=i,map=map_id,B=b,C=c,difference=c["dvp"]-b["dvp"],
                          flip=b["win"] and not c["win"],first_earlier_vp_difference=delta))
        for event in events:
            event["flip"] = pairs[-1]["flip"]
        picks.extend(events)
    assert len(pairs)==8
    totals = {}
    for arm in "BC":
        rows = [pair[arm] for pair in pairs]
        totals[arm] = dict(wins=sum(s["win"] for s in rows),mean_dvp=sum(s["dvp"] for s in rows)/8,
                           mt=sum(s["mt"] for s in rows),t3=sum(s["t3"]>0 for s in rows),
                           t4=sum(s["t4"]>0 for s in rows),decisions=sum(s["counts"]["decisions"] for s in rows))
        for key in ("wins","mean_dvp"):
            assert totals[arm][key]==expected[arm][key]
    assert sum(pair["difference"] for pair in pairs)/8==expected["paired"]["mean_dvp_delta"]
    return dict(run=run,totals=totals,actions=action_summary(picks),pairs=pairs),picks


def training(i,side):
    fac = ppo.sp.SIDES[side]
    rd = RUN/f"round_{i:05d}"
    src = RUN/f"round_{i-1:05d}"/fac/ppo.NAME
    dest = rd/fac/ppo.NAME
    proof = read(rd/"complete.json")[fac]
    assert proof["parent"]==ppo.sp.digest(src) and proof["sha256"]==ppo.sp.digest(dest)
    gen,w = ppo.load(src,side)
    episodes = []
    margins = []
    for path in sorted((rd/fac).glob("game_*/verified.json")):
        row = read(path)
        trace = path.parent/"training.ttraj"
        assert row["actor_sha256"]==proof["parent"] and row["tactical"]["sha256"]==ppo.sp.digest(trace)
        assert row["base_backbone"]=="5b" and row["model_sha256"]==ppo.backbone(side).sha256
        episodes.append(ppo.consume(trace,src,side,row,row["pid"],True,1.,base_backbone="5b"))
        margins.append(row["vp"][0]-row["vp"][1])
    assert len(episodes)==8 and gen==i-1
    # The previous version had no logit budget. Compare actual published bytes,
    # then make a single alternative update on the SAME parent, never chain it.
    with patch.object(ppo,"MAX_LOGIT_STEP",math.inf):
        old,stats = ppo.update(w,gen,episodes)
    assert old.astype("<f4").tobytes()==dest.read_bytes()[ppo.MODEL.size:]
    _,bounded = ppo.update(w,gen,episodes)
    rows = np.concatenate([e.rows for e in episodes])
    y = np.concatenate([e.returns for e in episodes])
    ids = np.repeat(np.arange(len(episodes)),[len(e.rows) for e in episodes])
    signs = np.asarray([e.sign for e in episodes])[ids]
    mass = ppo._exposures(episodes)
    for k,mask in enumerate(ppo.MASKS,1):
        ix = rows["mask"]==mask
        if not ix.any():
            continue
        d = stats["by_family"][ppo.ACTIONS[k]]
        x,m,act = rows["x"][ix].astype(float),mass[ix],rows["action"][ix]==k
        dv = old[k]-w[k]
        # Exact first bias gradient before common RMS and Adam. The loss veto
        # uses the original residual, including for the decomposition below.
        residual = y[ix]-d["value"]
        veto = (k==2) & (signs[ix]<0) & np.where(act,residual>0,residual<0)
        coeff = m*(act-np.exp(ppo._binary_logp(x,w[k],1.)[:,1]))*(~veto)
        means = np.bincount(ids[ix],weights=m*y[ix])[ids[ix]]/np.bincount(ids[ix],weights=m)[ids[ix]]
        d.update(bias_after=float(old[k,-1]),
                 mean_dz=[float((m@x[:,lo:hi])@dv[lo:hi]) for lo,hi in [(0,64),(64,108),(108,156),(156,157)]],
                 gradient=float(coeff@residual),sign_part=float(coeff@(2*signs[ix])),
                 within_game=float(coeff@(y[ix]-means)),between_game=float(coeff@(means-d["value"])),
                 positive_act=int((act & (residual>0) & ~veto).sum()))
    return dict(wins=sum(e.sign>0 for e in episodes),decisions=len(rows),published=stats["by_family"],
                bounded=bounded["by_family"]),episodes,margins


def windows(episodes,margins):
    """Self-normalized inverse action probability weights, clustering uncertainty by game."""
    r = np.concatenate([e.rows for e in episodes])
    game_id = np.repeat(np.arange(len(episodes)),[len(e.rows) for e in episodes])
    # C++ copies 64 macro and 44 micro features, then SCAR's 48 fields.
    x = r["x"][:,108:]
    capture = (x[:,27]>0)|(x[:,28]>0)
    def compare(mask,mode):
        if mode=="first":
            # Each game's first offer for this family only. Later actions are
            # uncontrolled, so this cannot isolate the entire action family.
            indices=np.flatnonzero(mask)
            mask=indices[np.unique(game_id[indices],return_index=True)[1]]
        if mode=="spaced":
            mask = mask.copy()
            last = {}
            for i in np.flatnonzero(mask):
                key = game_id[i],r["sid"][i]
                if r["sec"][i]-last.get(key,-100)<20:
                    mask[i] = False
                else:
                    last[key] = r["sec"][i]
        v,g = r[mask],game_id[mask]
        act = v["action"]!=0
        def estimate(values,known=True):
            estimates,errors = [],[]
            for select in (act,~act):
                weight = np.exp(-v["logp"].astype(float))*(select & known)
                weight /= weight.sum()
                estimates.append(float(weight@values))
                errors.append(np.bincount(g,weights=weight*(values-estimates[-1]),minlength=len(episodes)))
            delta = estimates[0]-estimates[1]
            width = 1.96*float(np.linalg.norm(errors[0]-errors[1]))
            return dict(act=estimates[0],keep=estimates[1],delta=delta,interval=[delta-width,delta+width])
        def count(sel):
            z = v[sel]
            return dict(n=len(z),confirmed=int(sum(z["status"]==2)),dead=int(sum(z["alive"]==0)),
                        unknown=int(sum(z["alive"]<0)),point=int(sum(z["point"]!=0)),
                        hp_down=int(sum((z["alive"]>=0)&(z["hp1"]<z["hp0"]))))
        if mode=="first":
            terminal=np.asarray(margins)[g]
            return dict(games=len(g),act=count(act),keep=count(~act),dvp=estimate(terminal),
                        swing=estimate(terminal-v["margin"]))
        return dict(games=len(set(g)),act=count(act),keep=count(~act),progress=estimate(v["progress"]),
                    hp=estimate(v["hp1"]-v["hp0"],v["alive"]>=0))
    out = {}
    for k,mask in enumerate(ppo.MASKS,1):
        offered = r["mask"]==mask
        sels = dict(all=offered)
        if k in (3,5):
            sels.update(capture=offered & capture,other=offered & ~capture,engineer=offered & (x[:,17]>0))
        if k==3:
            far = (x[:,10]>np.float32(35/60)) & (x[:,6]==0)
            sels.update(far_unhit=offered & far,far_capture=offered & far & capture,
                        far_other=offered & far & ~capture)
        out[ppo.ACTIONS[k]] = {name:{mode:compare(index,mode) for mode in ("raw","spaced","first")}
                               for name,index in sels.items()}
    return out


def main():
    evaluations,events,all_pairs = {},[],[]
    for label,run in EVALS.items():
        evaluations[label],picks = evaluation(label,run)
        events.extend(picks)
        all_pairs.extend(evaluations[label]["pairs"])
    same_base=[]
    for left,right in zip(evaluations["S03"]["pairs"],evaluations["S04"]["pairs"],strict=True):
        b,c=left["B"],right["B"]
        assert all(b[key]==c[key] for key in ("map","worker","seed"))
        same_base.append(dict(map=b["map"],dvp=c["dvp"]-b["dvp"],win_changed=b["win"]!=c["win"]))
    rounds,episodes,margins = {},[],[]
    for i in range(1,6):
        for j,fac in enumerate(ppo.sp.SIDES):
            rounds[f"{fac}_{i}"],batch,final = training(i,j)
            episodes.extend(batch)
            margins.extend(final)
    failed = RUN/"round_00006/soviet/game_005"
    args = ppo.worker_args(0,RUN/"round_00005/soviet"/ppo.NAME,failed,10,"caen",60052)
    assert ppo._clean_timeout(args,failed,10,read(RUN/"settings.json")["bridge_sha256"],300)
    assert not (failed.parents[1]/"complete.json").exists()
    merged = [s for s in events if s["a"]]
    flips = [s for s in events if s["flip"]]
    weapons = Counter((pair["C"]["pid"],s["target"]) for pair in all_pairs
                      for s in pair["C"]["actions"] if s["a"]==5 and s["status"]==2)
    summary = dict(actions=action_summary(events),flip_actions=action_summary(flips),soviet_B_repeat=same_base,
                   flips=sum(pair["flip"] for pair in all_pairs),
                   prior_vp_difference=sum(bool(pair["first_earlier_vp_difference"]) for pair in all_pairs),
                   build_overlap=sum(len(b["overlap"]) for pair in all_pairs for b in pair["C"]["builds"]),
                   stationary_five=Counter(s["status"] for s in merged if s.get("stationary_misses",0)>=5),
                   weapons_by_confirmations=Counter(weapons.values()),
                   crews_by_bp=Counter(s["crew_bp"] for s in merged if "crew_bp" in s),
                   repair_mean_gain=float(np.mean([s["hp_gain"] for s in merged if "hp_gain" in s])),
                   accepted_r6=len(list(failed.parents[1].glob("*/game_*/verified.json"))))
    out = dict(summary=summary,evaluations=evaluations,rounds=rounds,windows=windows(episodes,margins))
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
    for label,data in evaluations.items():
        print(label,data["totals"])
    print("Verified 24 pairs and 10 historical actor updates.",OUT)


if __name__=="__main__":
    main()

