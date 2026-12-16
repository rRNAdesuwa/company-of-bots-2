"""Read-only reconciliation of December R3 league, anchors and finals. No game launch."""
from collections import Counter, defaultdict
from itertools import combinations
import csv
import hashlib
from pathlib import Path
import re

import numpy as np

from p4_r1_audit import ALT, FIELDS, R1, ROOT, SIDES, adam, checkpoint, digest, load, read, require
from p4_r2_audit import collect
from p4_r3_audit import draws, reweight

OUT = ROOT / "realtime_tactics_audit/p4_r3_eval"
RUN = ROOT / "checkpoints_p4_league_r3_20261217_020154_753"
STAMP = "20261217_035337_292"
MAPS = ("across_the_rhine_2v2", "arnhem_checkpoint", "crossing_in_the_woods", "angoville",
        "crossroads", "caen", "bayeux", "novgorod_outskirts")
WINDOW = re.compile(r"P4_(PICK|READ|COST|FUNDS|WINDOW|START|PRODUCT|EXIT) side=(\w+)")
STEP = re.compile(r"GYM_STEP #(\d+) t=([\d.]+) mp=(\d+) fu=(\d+) fr=([\d.]+).*?pts=\d+\(own=(\d+) vp=(\d+)/\d+\).*? K/L=\d+/(\d+)")
FROZEN = read(RUN/"frozen.json")


def write(name, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def lines_for(seat):
    lines = (ROOT/seat["log"]).read_text("utf8", errors="replace").splitlines()
    starts = [i for i,l in enumerate(lines) if "Game_StartSkirmish invoked scenario=" in l] + [len(lines)]
    i,j = starts[seat["ep"]-1:seat["ep"]+1]
    return list(enumerate(lines[i:j],i+1))


def endpoints(seat, picks, frames, lines):
    """Only use in expert evaluation. Step logs are sparse, never interpolate them."""
    first = next((r["t"] for r in picks if r["act"]), None)
    seat["first_alt"] = first
    tanks,exits = {},{}
    for nr,line in lines:
        f = dict(FIELDS.findall(line))
        if "UNIT_SEEN " in line and f["bp"]=="panzer_iv_squad_mp":
            tanks[int(f["sid"])]=float(f["t"])
        if "P4_EXIT " in line:
            exits[int(f["sid"])]=float(f["t"])
        if "SLOT_RATES " in line:
            seat["ownFuel"],seat["oppFuel"] = float(f["ownFuel"]),float(f["oppFuel"])
        if "GYM_FIRST_MT " in line:
            seat.update(mt_line=nr, **{k:int(f[k]) for k in
                        ("frames","producer","peakFuel","fuelReady","peakMpWithFuel","ready","reserved")})
        if "GYM_OST_END " in line:
            seat.update(home_line=nr, hq_end=f["lastHP"], vehicles60=f["veh60"],end_mask=f["mask"])
        if "GYM_OST_HOME " in line and int(f["veh60"]):
            seat.setdefault("first_veh60",float(f["t"]))
        if "tier=4 " in line:
            for text in ["PHASE_SENT","BUILD_SENT","BUILD_UNCONFIRMED","BUILD_DONE"]:
                if text+" " in line:
                    seat.setdefault(text+"_4",float(f["t"]))
                    seat.setdefault(text+"_4_line",nr)
                    if "sid" in f:
                        seat.setdefault(text+"_4_sid",int(f["sid"]))
        if "UNIT_SEEN " in line and f["bp"]=="stug_iii_squad_mp":
            seat.setdefault("first_stug",float(f["t"]))
        if "GYM_EP_END " in line:
            require(int(f["mt"])==seat["mt"] and abs(float(f["t4"])-seat["t4_sec"])<=.51,seat["log"])
            seat["end_line"] = nr
        step = STEP.search(line)
        if step:
            frame,t,mp,fu,fr,own,vp,l = step.groups()
            key = {k:seat[k] for k in ("side","kind","map","worker","ep","pid")}
            frames.append(dict(**key,line=nr,frame=int(frame),t=float(t),mp=int(mp),fuel=int(fu),
                               rate=float(fr),points=int(own),vp_points=int(vp),l=int(l),
                               before_first=int(first is None or float(t)<first-.05)))
    require(seat["ownFuel"]==4 and seat["oppFuel"]>4,seat["log"])
    if seat["side"]=="german":
        require(len(tanks)==seat["mt"],seat["log"])
        seat["mt_exit_count"]=len(tanks.keys() & exits.keys())
        seat["mt_seen_exit"]=" ".join(f"{sid}:{t}/{exits.get(sid,'-')}" for sid,t in tanks.items())


def evidence(p, events, req, resume, opponents):
    """Validate outcome predicates separately from dispatch and the 20 s window."""
    a,t,sid = p["act"],p["t"],p["sid"]
    reads = events["READ"]
    p["target_bp"] = opponents.get(p["target"],"")
    p["chain"] = ">".join(f["status"] for _,f in reads)
    require((not a and not reads) or (a and reads and int(reads[-1][1]["status"])==p["status"]),p)
    if not a:
        return
    last = reads[-1][1]
    p["read_time"] = float(last["t"])
    p["duration"] = p["read_time"]-t
    p["outcome"] = last.get("reason",last.get("reverse",""))
    if "superseded" in last:
        p["outcome"] = "superseded "+last["superseded"]
    for key in ("gain","dot","front","d0","d1","pull","escort","distance","danger","new","eid"):
        if key in last:
            p[key] = last[key]
    if a==1:
        hit = next(((ln,f) for ln,f in req[sid] if abs(float(f["t"])-t)<.01),None)
        if hit:
            ln,f = hit
            require(int(f["threat"])==p["target"] and f["eid"]==last.get("eid",f["eid"]),p)
            p.update(request_line=ln,intent=f["intent"],goal=f["goal"],eid=f["eid"])
            follow = next(((l,x) for l,x in resume[sid] if abs(float(x["t"])-p["read_time"])<.01),None)
            if follow:
                p.update(resume_line=follow[0],resume_call=follow[1]["call"])
        if p["status"]==2:
            require(hit and last["reverse"]=="complete" and float(last["dot"])>=.85
                    and float(last["front"])>=.94 and float(last["gain"])>=6.75,p)
    elif a==2 and p["status"]==2:
        if "escort" in last:
            require(last["armorLock"]=="0",p)
            p["outcome"] = "escort"
        else:
            require(float(last["pull"])>=3 and float(last["d1"])-float(last["d0"])>=1.99
                    and float(last["d0"])<=18 and int(last["target"])==p["target"],p)
            p["outcome"] = "pull"
    elif a==3:
        nr,cost = events["COST"][0]
        require(len(events["COST"])==1 and float(cost["immediate"])==0
                and cost["kind"]==("bag" if p["side"]=="soviet" else "fence"),p)
        starts = {f["old"] for _,f in events["START"]}
        products = {f["new"]:f for _,f in events["PRODUCT"]}
        for f in products.values():
            require(f["old"] in starts and f["new"]!=f["old"] and float(f["progress"])==1
                    and f["bp"]==("sand_bag_soviet_mp" if cost["kind"]=="bag" else "german_sandbag_fence"),p)
        p.update(cost_line=nr,immediate=cost["immediate"],scaffold=" ".join(sorted(starts)),
                 products=" ".join(products),funds=" ".join(f'{n}:{f["delta"]}' for n,f in events["FUNDS"]
                                                         if abs(float(f["delta"]))>.01))
        for n,f in reads:
            if "net" in f:
                p.update(net=f["net"],clean=f["clean"])
            if f["status"]=="4":
                p.update(product_line=n,completed=float(f["t"]))
        if p["status"]==2:
            require("completed" in p and last["new"] in products and int(last["before"])==p["cov"]<2
                    and last["cover"]=="2" and float(last["distance"])<=3.5,p)
            p["outcome"]="cover"
        elif p["status"]==4:
            p["outcome"]="product only"
        elif "danger" in last:
            p["outcome"]="danger" if last["danger"]=="true" else "incomplete"


def join(seat, picks, saved, frames):
    side = seat["side"]
    lines = lines_for(seat)
    if seat["kind"] not in ("train","smoke"):
        endpoints(seat,picks,frames,lines)
    data = defaultdict(lambda:defaultdict(list))
    req,resume,exits,upgrades = (defaultdict(list) for _ in range(4))
    opponents = {}
    for nr,line in lines:
        event = WINDOW.search(line)
        if event and event[2]==side:
            f = dict(FIELDS.findall(line))
            if event[1]=="EXIT":
                exits[int(f["sid"])].append((nr,float(f["t"])))
                continue
            key = int(f["id"])
            require(1<=key<=len(picks) and int(f["sid"])==picks[key-1]["sid"]
                    and int(f["act"])==picks[key-1]["act"], (seat["log"],nr))
            if event[1]=="READ":
                f["reason"] = line.split("status="+f["status"]+" ",1)[-1].split()[0]
                f["reason"] = f.get("reverse",f["reason"])
            data[key][event[1]].append((nr,f))
        if "SAFE_REVERSE " in line:
            f = dict(FIELDS.findall(line))
            (req if "request " in line else resume)[int(f["sid"])].append((nr,f))
        if "OPP_VISIBLE " in line:
            f = dict(FIELDS.findall(line))
            opponents[int(f["sid"])]=f["bp"]
        if "EQUIP_DONE " in line and "bp=mobilize_reserves_conscript max=7" in line:
            f = dict(FIELDS.findall(line))
            upgrades[int(f["sid"])].append((nr,float(f["t"])))
    require(sum(map(len,exits.values()))==seat["l"] and len(data)==len(picks),seat["log"])
    groups,prior,last_choice = {},{},{}
    stream = draws(seat["worker"],SIDES.index(side),41+seat["batch"])
    for p in picks:
        k,sid,t,m,a = (p[key] for key in ("id","sid","t","mask","act"))
        if seat["kind"] in ("train","smoke"):
            require((next(stream)<p["p_alt"])==bool(a),p)
        events = data[k]
        (ln,f), = events["WINDOW"]
        (line,raw), = events["PICK"]
        require(line==p["line"] and float(f["start"])==t and int(f["mask"])==m,p)
        for field in ("nearD","frontD","homeD","active","armorD"):
            if field in raw:
                p[field]=raw[field]
        end,h0,h1,n0,n1 = float(f["t"]),float(f["hp0"]),float(f["hp1"]),int(f["n0"]),int(f["n1"])
        state = f["state"]
        require(0<=h0<=1 and n0>0 and (end-t==20 if state!="short"
                else 0<=end-t<20 and abs(end-seat["seconds"])<=.051),p)
        exit_line,exit_t = next(((x,y) for x,y in exits[sid] if y>t), (None,None))
        if state=="dead":
            require(exit_t and exit_t<=end+1.5 and n1==h1==0,p)
        elif state=="alive":
            require((exit_t is None or exit_t>end) and n1>0 and 0<=h1<=1,p)
        else:
            require(state in ("short","unknown") and n1==h1==-1,p)
        loss = .75 if state=="dead" else .75*max(0,h0-h1) if state=="alive" else 0.
        if state=="alive" and p["bp"]=="conscript_squad_mp":
            upgrade = next((n for n,u in upgrades[sid] if t+.051<u<end+.051),None)
            changed = "max0" in f
            if changed or upgrade:
                delta = h0-h1*7/6
                corrected = .75*delta if delta>=1e-7 else 0.
                p.update(upgrade_line=upgrade,confirmed_caps=int(changed),local_at_start_capacity=-corrected)
                if changed:
                    require((f["max0"],f["max1"])==("6","7"),p)
                    loss = corrected
        bucket = groups.setdefault(f"{m}/{a}",dict(alive=0,dead=0,short=0,unknown=0,hurt=0,loss_sum=0.))
        bucket[state]+=1
        bucket["hurt"]+=int(state=="alive" and loss>0)
        bucket["loss_sum"]+=loss
        # Recorded native step time is the one-decimal float32 observation.
        sec = float(np.float32(round(t,1)))
        p.update(window_line=ln,end=end,state=state,h0=h0,h1=h1,n0=n0,n1=n1,local=-loss,
                 exit_line=exit_line,exit_t=exit_t,exit_dt=exit_t-t if exit_t else None,
                 span=min(20,sec-prior.get(sid,sec-20)))
        prior[sid]=sec
        if a:
            if (sid,a) in last_choice:
                p["same_sid_interval"] = t-last_choice[sid,a]
            last_choice[sid,a]=t
        evidence(p,events,req,resume,opponents)
    require(groups==saved,(seat["log"],groups,saved))

def update_rows(folder,side,b,rows,mode):
    """Epoch one before gradient clipping. Shared KEEP changes all three gaps."""
    meta = read(folder/"updates.json")[side]
    dst = checkpoint(folder.parent/f"round_{b:05d}",side)
    require(meta["gen"]==b==load(dst,SIDES.index(side))[0] and
            meta["clock"]==adam(dst,b)[0] and meta["sha256"]==digest(dst) and
            meta["finite"] and meta["deleted"] and meta["decisions"]==len(rows) and
            all(0<=x["kl"]<=meta["kl_limit"] for x in meta["epochs"]),folder)
    reweight(rows,meta)
    temp = float(np.float32(1.4))
    local,entropy = np.zeros(3),np.zeros(3)
    for p in rows:
        q,a = p["p_alt"],bool(p["act"])
        j = ALT[p["mask"]]-1
        local[j] += p["w"]*(q-a)*p["local"]/temp
        entropy[j] += p["w"]*meta["entropy_coeff"]*q*(1-q)*p["gap"]/(temp*temp)
    total = np.array(meta["epochs"][0]["gap_bias_grad"])
    team = total-(local+local.sum())-(entropy+entropy.sum())
    for j,m in enumerate(ALT):
        sub = [p for p in rows if p["mask"]==m]
        require(len(sub)==meta["cand"][j] and sum(bool(p["act"]) for p in sub)==meta["pick"][j]
                and sum(p["status"]==2 for p in sub)==meta["effective"][j],folder)
        if sub:
            require(abs(np.mean([p["p_alt"] for p in sub])-meta["p_alt_mean"][j])<1e-6,folder)
        yield dict(kind=mode,side=side,batch=b,mask=m,eps=meta["eps"],valid=meta["valid_eps"],
                   cand=len(sub),chosen=meta["pick"][j],effective=meta["effective"][j],
                   dead=sum(p["state"]=="dead" for p in sub),mass=meta["r3"]["family_mass"][j],
                   D_mean_batch=meta["r3"]["mean_local"],D_contribution=sum(p["w"]*p["local"] for p in sub),
                   D_death=sum(p["w"]*p["local"] for p in sub if p["state"]=="dead"),
                   D_alt_grad=local[j],D_shared_grad=local.sum(),D_gap_grad=local[j]+local.sum(),
                   entropy_gap_grad=entropy[j]+entropy.sum(),team_gap_grad=team[j],total_gap_grad=total[j],
                   post_positive=meta["greedy_gt0"][j],post_gap=meta["gap_mean"][j],kl=meta["kl"],
                   sha256=meta["sha256"])


def audit(folder,kind,b,side=None):
    base = read((folder.parent if kind!="anchor" else RUN)/"frozen.json")
    learn = kind in ("train","smoke")
    label = f"A{b:02d}" if kind=="anchor" else kind
    seats,events = collect(folder,"train" if learn else label,b,base)
    games = read(folder/"experts.json")["episodes"]
    if learn:
        games += read(folder/"pairs.json")["episodes"]
        require(len(seats)==12 and len({g["map"] for g in games})==8,folder)
    else:
        require(len(seats)==16 and {s["map"] for s in seats}==set(MAPS),folder)
        source = checkpoint(RUN/f"round_{b:05d}" if b else R1/"initial",side)
        require(load(source,SIDES.index(side))[0]==b,source)
        if kind=="anchor":
            check = read(folder.parent/"anchor.json")[side]
            require(check["wins"]==sum(s["win"] for s in seats) and check["total"]==16
                    and check["passed"] and check["sha256"]==digest(source),folder)
        else:
            require(base[side]["initial_sidecar"]==digest(source)==digest(checkpoint(folder.parent/"initial",side)),folder)
    saved = {(g["pid"],n,g[n]["ep"]):g[n]["tactical"]["window20"]
             for g in games for n in SIDES if n in g}
    scripts = list(folder.glob("scar_w*.scar"))
    require(len(scripts)==8,folder)
    frames,updates = [],[]
    for seat in seats:
        name,w,e = seat["side"],seat["worker"],seat["ep"]
        seat["kind"] = label
        require(base[name]["sha256"]==FROZEN[name]["sha256"]==digest(ROOT/base[name]["path"]),folder)
        if learn:
            require(e==1 and abs(seat["temp"]-1.4)<1e-6 and (not seat["trained"] or seat["gen"]==b-1),seat)
        else:
            require(seat["gen"]==b and name==side and seat["trained"]==0 and seat["diff"]==3 and
                    seat["map"]==MAPS[w] and 0<=min(seat["own"],seat["opp"])
                    and max(seat["own"],seat["opp"])<=500 and seat["temp"]==1,seat)
            seat["policy_sha256"] = digest(source)
            script = next(folder.glob(f"scar_w{w:02d}_*.scar"))
            seat["scar_sha256"] = digest(script)
            scar = script.read_text("utf8")
            start = scar.index("-- This closure and the native recurrent states")
            tail = "finish=function() settle(true) end}\nend\n"
            old = scar[start:scar.index(tail,start)+len(tail)]
            require(hashlib.sha256(old.encode()).hexdigest()==
                    read(OUT/"before.json")["files_before_edit"]["tactical_branch.scar"]
                    and (ROOT/"tactical_exec.scar").read_text("utf8").strip() in scar,script)
        picks = [r for r in events if (r["side"],r["worker"],r["ep"])==(name,w,e)]
        for p in picks:
            p.update(kind=label,gen=seat["gen"],diff=seat["diff"])
            p.pop("mass")  # Uniform share in prior audits differs from R3's time-weighted w.
        join(seat,picks,saved[seat["pid"],name,e],frames)
    if learn:
        for name in SIDES:
            subset = [p for p in events if p["side"]==name and p["trained"]]
            updates.extend(update_rows(folder,name,b,subset,kind))
    return seats,events,frames,updates


def permute(a,b,k):
    """Exact two-sided reference under exchangeability within each map (2 vs 2)."""
    values = np.array([0],dtype=np.int32)
    for m in MAPS:
        z = [x[k] for x in a+b if x["map"]==m]
        require(len(z)==4,m)
        diffs = [2*sum(pair)-sum(z) for pair in combinations(z,2)]
        values = (values[:,None]+np.array(diffs,dtype=np.int32)).ravel()
    obs = sum(x[k] for x in b)-sum(x[k] for x in a)
    return float(np.mean(abs(values)>=abs(obs)))


def summary(group):
    return dict(n=len(group),wins=sum(r["win"] for r in group),dvp=np.mean([r["dvp"] for r in group]),
                l=np.mean([r["l"] for r in group]),t4=sum(r["t4"] for r in group),mt=sum(r["mt"] for r in group),
                **{f"{k}{i}":sum(r[f"{k}{i}"] for r in group)
                   for k in ("choices","effective","masks") for i in range(int(k=="masks"),4)})


def reverse_sensitivity(events):
    """Compare the recorded sampled options, never select on success or victory."""
    for side in SIDES:
        rows = [p for p in events if p["side"]==side and p["trained"] and p["mask"]==3]
        first = {}
        for p in rows:
            first.setdefault((p["batch"],p["worker"],p["ep"],p["sid"]),p)
        for scope,pool in [("all",rows),("first_per_vehicle",list(first.values()))]:
            for diff in (None,3):
                for order in ("any","MOVE","other"):
                    for act in (0,1):
                        group = [p for p in pool if p["act"]==act and (not diff or p["diff"]==diff)
                                 and (order=="any" or (order=="MOVE")==(p["base"]=="MOVE"))]
                        valid = [p for p in group if p["state"] in ("alive","dead")]
                        if not valid:
                            continue
                        w = np.array([1/(p["p_alt"] if act else 1-p["p_alt"]) for p in valid])
                        dead = [p["state"]=="dead" for p in valid]
                        yield dict(side=side,scope=scope,diff=diff or "all",base=order,act=act,
                                   n=len(valid),excluded=len(group)-len(valid),dead=sum(dead),
                                   death_ipw=np.average(dead,weights=w),
                                   D_ipw=np.average([p["local"] for p in valid],weights=w),
                                   n_eff=w.sum()**2/(w@w),max_weight=w.max())


def german_comparison(seats,frames):
    groups = {(s["kind"],s["worker"],s["ep"]):s for s in seats if s["side"]=="german"}
    for w,m in enumerate(MAPS):
        for e in (1,2):
            c = groups["C24",w,e]
            row = dict(map=m,worker=w,ep=e,first_alt=c["first_alt"])
            for k in ("B","A12","A18","A24","C24"):
                seat = groups[k,w,e]
                for key in ("dvp","win","l","t4","mt","mt_exit_count","mt_seen","t4_sec","choices1",
                            "effective1","choices2","effective2","peakFuel","fuelReady","hq_end","log"):
                    row[f"{k}_{key}"]=seat[key]
                for frame in (400,500,700):
                    snap = next((z for z in frames if z["side"]=="german" and z["kind"]==k
                                 and z["worker"]==w and z["ep"]==e and z["frame"]==frame),None)
                    if snap:
                        for key in ("rate","points","vp_points","l","line"):
                            row[f"{k}_{frame}_{key}"]=snap[key]
            for key in ("dvp","win","l","t4","mt"):
                row[f"delta_vs_map_B_{key}"]=c[key]-(groups["B",w,1][key]+groups["B",w,2][key])/2
            yield row


def main():
    seats,events,frames,updates = [],[],[],[]
    def add(*args):
        for dst,rows in zip((seats,events,frames,updates),audit(*args)):
            dst.extend(rows)
    for side in SIDES:
        for k,b in [("B",0),("C24",24)]+([("R06",6)] if side=="soviet" else []):
            add(ROOT/f"eval_p4_r3_{side}_{k}_16_{STAMP}/batch_00001",k,b,side)
        for b in (6,12,18,24):
            add(RUN/f"batch_{b:05d}/anchor_{side}","anchor",b,side)
    require(len({s["v4_sha256"] for s in seats})==len({s["tactical_traj_sha256"] for s in seats})==208,
            "duplicate eval receipt")
    maps,totals,comparisons = [],[],[]
    for side in SIDES:
        side_seats = [s for s in seats if s["side"]==side]
        require(len({s["scar_sha256"] for s in side_seats})==1,side)
        groups = {k:[s for s in side_seats if s["kind"]==k] for k in dict.fromkeys(s["kind"] for s in side_seats)}
        if side=="soviet":
            groups["R06x32"] = groups["R06"]+groups["A06"]
        groups["C24x32"] = groups["C24"]+groups["A24"]
        for k,group in groups.items():
            totals.append(dict(side=side,kind=k,**summary(group)))
            for m in MAPS:
                maps.append(dict(side=side,kind=k,map=m,**summary([s for s in group if s["map"]==m])))
        for old,new in [("B","C24"),("A24","C24")]+([("B","R06"),("A06","R06")] if side=="soviet" else []):
            comparisons.append(dict(side=side,old=old,new=new,**{
                "p_"+k:permute(groups[old],groups[new],k) for k in ("win","dvp","l","t4","mt")}))
    write("groups.csv",totals)
    write("maps.csv",maps)
    write("permutation.csv",comparisons)
    write("eval_seats.csv",seats)
    write("german_comparison.csv",list(german_comparison(seats,frames)))
    write("steps.csv",frames)
    write("decisions.csv",events)
    for side,label in [("german","C24"),("soviet","R06")]:
        kinds = [label] if side=="german" else [label,"A06"]
        write(side+"_actions.csv",[p for p in events if p["side"]==side and p["kind"] in kinds and p["act"]])
    print("Evaluation",len(seats),len(events),Counter(p["state"] for p in events))
    eval_windows = events
    seats,events = [],[]
    for b in range(1,25):
        add(RUN/f"batch_{b:05d}","train",b)
    print("Training",len(seats),sum(s["trained"] for s in seats),len(events),Counter(p["state"] for p in events))
    write("training_seats.csv",seats)
    write("training_windows.csv",events)
    write("reverse_sensitivity.csv",list(reverse_sensitivity(events)))
    write("gradients.csv",updates)
    write("capacity.csv",[p for p in eval_windows+events if "local_at_start_capacity" in p])
    if (OUT/"smoke/batch_00001/updates.json").is_file():
        seats,events,frames,updates = audit(OUT/"smoke/batch_00001","smoke",1)
        for p in events:
            if p["mask"]==3:
                require(0<float(p["frontD"])<=40 and float(p["nearD"])>=0 and float(p["homeD"])>=0,p)
            if p["mask"]==5:
                require(.1<=float(p["armorD"])<=18,p)
        print("Smoke",len(seats),len(events),Counter(p["state"] for p in events),
              "growth",sum(p.get("confirmed_caps",0) for p in events))
        write("smoke_seats.csv",seats)
        write("smoke_windows.csv",events)
        write("smoke_gradients.csv",updates)


if __name__=="__main__":
    main()
