"""Read-only analysis of the original 160 TTC2 training games. No runtime imports."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
PICK = re.compile(r"TTC2_PICK side=\w+ t=([\d.]+) id=(\d+) sid=(\d+) act=(\d+) bp=(\S+) "
                  r"mask=(\d+) base=(\w+) logp=(\S+) mg=(\d/\d/\d) target=(\d+)")
ARMOR = set("t_34_76_squad_mp t_34_85_squad_mp t-70m_mp su-76m_mp su-85_mp panzer_iv_squad_mp "
            "stug_iii_squad_mp ostwind_squad_mp panther_squad_mp tiger_squad_mp brummbar_squad_mp is-2_mp".split())
SMG = {"pioneer_squad_mp", "panzer_grenadier_squad_mp", "assault_grenadier_squad_mp"}


def inspect(path):
    row = json.loads(path.read_text("utf8"))
    row["round"] = int(path.parents[2].name.split("_")[1])
    row["game"] = path.parent.name
    row["dvp"] = row["vp"][0]-row["vp"][1]
    row["cmd_per_min"] = 60*row["cmd_ok"]/row["seconds"]
    log, = path.parent.glob("job_*/native_logs/coh2_frame_bridge_*.log")
    s = log.read_text("utf8", errors="replace")
    own = dict(re.findall(r"UNIT_SEEN t=\S+ sid=(\d+) bp=(\S+)", s))
    enemy = dict(re.findall(r"OPP_VISIBLE t=\S+ sid=(\d+) bp=(\S+)", s))
    d0 = dict(re.findall(r"TTC2_READ .*? id=(\d+) .*? act=2 status=2 target=\d+ d0=([\d.]+)", s))
    front = dict(re.findall(r"TTC2_READ .*? id=(\d+) .*? act=1 status=\d .*? front=([\d.]+)", s))
    c, previous = Counter(), {}
    binary = {1:[],2:[]}
    for t,i,sid,a,bp,mask,op,lp,mg,target in PICK.findall(s):
        a, mask, t = int(a), int(mask), float(t)
        c["choices"+str(a)] += 1
        if mask in (3,5):
            prob = math.exp(float(lp))
            binary[mask//2].append(prob if a else 1-prob)
        for k in range(1,8):
            if not mask & (1<<k):
                continue
            key = str(k)
            c["opp"+key] += 1
            if k>2:
                continue
            c[key+"_base_"+op] += 1
            last,act = previous.get((sid,k),(-1e5,None))
            if t-last<=1.51:
                c[key+"_next_tick"] += 1
                if act==0:
                    c[key+"_after_keep"] += 1
            if t-last<10:
                c[key+"_lt10"] += 1
            previous[sid,k] = t,a
            if k==2:
                c["mg_"+mg] += 1
            elif "at_gun" in bp:
                c["gun"] += 1
        if a==1:
            c["rev_"+op] += 1
            c["rev_gun"] += "at_gun" in bp
            if i in front:
                c["rev_measured"] += 1
                c["rev_wide"] += float(front[i])<.94
        if a==2:
            bp2 = enemy.get(target)
            # The legacy mg flags are sufficient to identify the top-priority arc branch.
            # A non-armor target at >=23 m cannot have passed the legacy SMG gate.
            category = ("flank_rewritten" if op=="FLANK" else
                        "arc_here" if mg[0]=="1" else "arc_remote" if mg!="0/0/0" else
                        "unknown_or_fort" if not bp2 else "armor_target" if bp2 in ARMOR else
                        "hit_or_supp" if (i in d0 and float(d0[i])>23) or
                        bp2 not in SMG|{"conscript_squad_mp","stormtrooper_squad_mp"} else
                        "smg_bp" if bp2 in SMG else "unknown_weapon")
            c["ev_"+category] += 1
            if i in d0:
                c["ev_effect"] += 1
                c["ev_far"] += float(d0[i])>=23
                c["ev_near"] += float(d0[i])<=14
                if category=="armor_target":
                    c["armor_far"] += float(d0[i])>18
                    c["armor_measured"] += 1
                elif category=="smg_bp":
                    c["smg_over12"] += float(d0[i])>12
                    c["smg_measured"] += 1
    for i in range(8):
        assert c["choices"+str(i)]==row["tactical"]["choices"][i], path
        if i:
            assert c["opp"+str(i)]==row["tactical"]["opportunities"][i], path
    assert len(d0)==row["tactical"]["effective"][2]
    for line in re.findall(r"TTC2_REVIEW .*",s):
        c["review"] += 1
        c["contact_only_flags"] += "contact=1 smg=0 supp=0.00 hit=0 stall=0" in line
        c["stall"] += "stall=1" in line
    for op in re.findall(r"TTC2_SENT .*? op=(\w+) .*? sent=0",s):
        c["failed_"+op] += 1
    for sid in re.findall(r"TTC2_SENT .*? sid=(\d+) op=(?:SNARE|ABIL) .*? sent=0",s):
        c["failed_cast_"+own.get(sid,"initial")] += 1
    c["cap_reject"] = s.count("TTC2_CAP_REJECT")
    c["locks"] = s.count("TTC2_LOCK ")
    for op in ("FLANK","FORT"):
        c["sent_"+op] = s.count(" op="+op+" target=")
    for raw in re.findall(r"GYM_STEP #\d+ .*? cmds=(.*)",s)[30:]:
        for op,sid in re.findall(r"(?:^|;)([A-Z]+)\|(\d+)",raw):
            c["sample_"+op] += 1
            if op=="SQUPG":
                c["upgrade_"+own.get(sid,"initial")] += 1
    row["counts"] = c
    row["binary"] = {k:(len(v),sum(v)) for k,v in binary.items()}
    return row


def summarize(games):
    counts = Counter()
    for g in games:
        counts.update(g["counts"])
    return dict(n=len(games),wins=sum(g["sign"]>0 for g in games),
                binary_policy={k:round(sum(g["binary"][k][1] for g in games)/n,5) if
                               (n:=sum(g["binary"][k][0] for g in games)) else None for k in (1,2)},
                averages={k:round(mean(g[k] for g in games),2) for k in
                    ("dvp","seconds","mic","pt","cmd_ok","cmd_fail","cmd_per_min")},
                median_cmd=median(g["cmd_ok"] for g in games),
                actions={k:[sum(g["tactical"][k][i] for g in games) for i in range(8)]
                         for k in ("opportunities","choices","effective")}, counts=counts)


def report(root):
    games = [inspect(p) for p in sorted(root.glob("round_*/*/game_*/verified.json"))]
    if not games:
        raise ValueError(root)
    detail = {}
    for side in sorted({g["faction"] for g in games}):
        group = [g for g in games if g["faction"]==side]
        detail[side] = dict(total=summarize(group))
        for key in ("round","map_id"):
            detail[side][key] = {v:summarize([g for g in group if g[key]==v]) for v in sorted({g[key] for g in group})}
    return dict(detail=detail, total=summarize(games), games=games)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path,nargs="?",default=ROOT/"checkpoints_tactical_v2/20261217_200209_77392")
    print(json.dumps(report(p.parse_args().run),indent=2))
