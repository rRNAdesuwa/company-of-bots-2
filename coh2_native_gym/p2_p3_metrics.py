"""Rebuild the 8-map paired tables from per-process evidence. Reject partial or mixed arms."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from p2_p3_run import ROOT, MAPS, GEN, rt

SOURCES = ("ATK", "AMOVE", "CAP", "AUTO", "UNKNOWN")
ARMS = (("ab","B","B"),("ab","R","R0"),("retest","R","R1"),("retest","P","P"),("tuned","P","P2"))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def fields(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def save(name,rows):
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evidence(folder):
    r=json.loads((folder/"result.json").read_text("utf8"))
    path=folder/"job/native_logs"/f"coh2_frame_bridge_{r['pid']}.log"
    log=path.read_text("utf8",errors="replace")
    warnings=(folder/"job/warnings.log").read_text("utf8",errors="replace")
    # stage_private rebases the engine path for every private desktop.
    work=re.search(r"WORKING-DIR \[([^\]]+)\]",warnings)
    require(work and Path(work[1]).name=="engine",folder)
    staged=(folder/"session.scar").read_bytes().replace(
        b"E:/work/Programming/Promoter_Game_training/game/",(Path(work[1]).as_posix()+"/").encode("utf8"))
    require(hashlib.sha256(staged).hexdigest()==r["scar"],folder)
    require(all(r[k] for k in ("private","replay_blocked","exited")),folder)
    require("REC -- Error opening file [playback:temp.rec] for write" in warnings and
            all(x in warnings for x in ("-window","-nosound","-nospeech","-norender")),folder)
    require("FASTSIM_ACTIVE burst=8" in log and not any(x in log for x in (
        " ERR:","AT_AUDIT error","SAFE_AT error","fallback=error","FATAL_","PROBE_ERROR")),path)
    require(not any(p.is_file() for ext in ("*.traj*","*.rec") for p in folder.rglob(ext)),folder)
    return r,log,path


def evaluate(folder,side,index,arm,label):
    r,log,path=evidence(folder)
    gen=GEN[side]
    require((r["map"],r["faction"],r["arm"])==(MAPS[index],side,arm),folder)
    require(rt.verify_start(log,side,3,gen),path)
    lua=(folder/"job/promoter_session.lua").read_text("utf8")
    req=json.loads(json.loads(re.search("PROMOTER_REQUEST_JSON = (.*)",lua)[1]))
    lobby=req["lobby"]
    require((lobby["starting_resources"],lobby["ticket_count"],lobby["map_id"],lobby["fog_of_war"],
             lobby["starting_positions"])==("standard",500,r["map"],"standard","fixed"),folder)
    require(not req["runtime"]["save_replays"] and not req["runtime"]["export_replays_to_playback"],folder)
    scar=(folder/"session.scar").read_text("utf8")
    require(('Gym_NewTactics('+("false" if arm=="B" else "true")+', true, Gym_ShortBP') in scar and
            ("local guard = Gym_ATGuard" in scar)==(arm=="P") and "Fieldcraft_" not in scar,folder)
    require("OPP_AI_VERIFIED" in log and "GYM_POLICY explore=0 " in log and
            "SLOT_RATES ownDiff=0 ownFuel=4.00 " in log and log.count(f"GYM_TRAJ_COMMIT ep=1 gen={gen}")==1 and
            log.count("GYM_EP_END ep=1 ")==1 and log.count("AT_TOTAL ")==1,folder)
    end=fields(next(x for x in log.splitlines() if "GYM_EP_END ep=1 " in x))
    total=fields(next(x for x in log.splitlines() if "AT_TOTAL " in x))
    vp,enemy=map(int,end["vp"].split("/"))
    won=int(r["winner_team"]==1)
    require([vp,enemy]==r["tickers"] and int(end["win"])==2*won-1 and
            end["mac"]==total["ticks"] and end["cmd"].endswith("/0"),(path,end,total))
    rows=[]
    counters=Counter()
    requests={}
    rev=[]
    for i,line in enumerate(log.splitlines(),1):
        if "AT_AUDIT t=" in line:
            d=fields(line)
            require(d["source"] in SOURCES and d["at"] in {"HELD","READY","NONE","CASTING","UNKNOWN"},line)
            rows.append(dict(side=side,group=label,map=index,line=i,**d))
        if "SAFE_AT t=" in line:
            d=fields(line)
            action=d["action"]
            counters[action]+=1
            require(counters[action]==int(d["n"]),line)
            if action=="keep":
                counters["keep_"+d["why"]]+=1
        if "SAFE_REVERSE request " in line:
            d=fields(line)
            item=dict(side=side,group=label,map=index,line=i,start=d["t"],sid=d["sid"],bp=d["bp"],intent=d["intent"],
                      end="",reason="unresolved",gain="",offset="",moving="")
            rev.append(item)
            requests[d["sid"]]=item
        if "SAFE_REVERSE resume " in line:
            d=fields(line)
            require(d["call"]=="true",line)
            requests[d["sid"]].update(end=d["t"],reason=d["reason"],gain=d["gain"])
        if "REVERSE_CHECK " in line:
            d=fields(line)
            requests[d["sid"]].update(offset=d["offset"],moving=d["moving"])
    require((arm!="B" or not rev) and (arm=="P" or not counters),folder)
    if label=="P2":
        require("reason=gun_hq" in scar and '"no_lock"' in scar,folder)
        require(not any("gun" in v["bp"] and v["intent"]=="hq" for v in rev),folder)
    heavy=[x for x in rows if x["at"]=="NONE" and float(x["front"])>=100]
    reasons=Counter(x["reason"] for x in rev)
    result=dict(side=side,group=label,map=index,name=r["map"],pid=r["pid"],win=won,vp=vp,enemy=enemy,
                diff=vp-enemy,seconds=float(end["sec"]),wall=r["wall_s"],infantry=int(total["infantry"]),
                vehicles=int(total["vehicles"]),guns=int(total["guns"]),area=float(total["area"]),
                stars=float(total["stars"]),reverse=len(rev),complete=reasons["complete"],stalled=reasons["stalled"],
                heading=reasons["heading"],changed=reasons["entity_changed"],unresolved=reasons["unresolved"],
                gun_hq=log.count("REVERSE_KEEP "),exposure=len(heavy),
                attacking=sum(x["attacking"]=="true" for x in heavy),all_none=sum(x["at"]=="NONE" for x in rows),
                **{k:counters[k] for k in ("block","lost","pull","escort","keep","keep_hq","keep_support","keep_capture","keep_no_lock")},
                **{k:sum(x["source"]==k for x in heavy) for k in SOURCES},
                path=path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                generated_sha256=hashlib.sha256((folder/"session.scar").read_bytes()).hexdigest(),
                staged_sha256=r["scar"])
    return result,rows,rev


def summarize(matches):
    require(len(matches)==8 and len({r["map"] for r in matches})==8,matches[0]["group"])
    totals={k:sum(row[k] for row in matches) for k in matches[0]
            if k not in ("pid","map") and isinstance(matches[0][k],(int,float))}
    t=totals["seconds"]
    totals["wall"]=round(totals["wall"],2)
    return dict(side=matches[0]["side"],group=matches[0]["group"],**totals,
                vp_mean=totals["diff"]/8,points=round(totals["area"]/t,3),
                avg_stars=round(totals["stars"]/t,3),per10=round(600*totals["exposure"]/t,2),
                inf10=round(600*totals["infantry"]/t,2))


def verify_pair(control,reverse):
    """Only the reverse flag and MOVE dispatch may differ in the first A/B."""
    s=(reverse/"session.scar").read_bytes()
    s=s.replace(b"Gym_NewTactics(true, true, Gym_ShortBP",b"Gym_NewTactics(false, true, Gym_ShortBP")
    move=b"ok = pcall(Cmd_Move, sg, World_Pos(x, 0, z), false)"
    s=s.replace(b"ok = tactics.reverse(own_p, sq, sg, x, z, enSqMap, GYM_STATE.own_hq_pos)\r\n"
                b"                    if not ok then "+move+b" end",move)
    require(s==(control/"session.scar").read_bytes(),control)
    require((control/"job/promoter_session.lua").read_bytes()==(reverse/"job/promoter_session.lua").read_bytes(),control)


def main():
    matches,events,reverse,summary=[],[],[],[]
    requests={}
    for side in GEN:
        for run,arm,label in ARMS:
            for i in range(8):
                name=f"{side}_{i}_{arm}"
                folder=ROOT/run/name
                if label=="B":
                    if name=="soviet_7_B":
                        folder=ROOT/"matched"/name
                    verify_pair(folder,ROOT/"ab"/f"{side}_{i}_R")
                if not (folder/"result.json").is_file() and (ROOT/"retry"/name/"result.json").exists():
                    require(label=="P" and "SCAR error" in (ROOT/run/(name+".log")).read_text("utf8"),name)
                    folder=ROOT/"retry"/name
                request=(folder/"job/promoter_session.lua").read_bytes()
                require(request==requests.setdefault((side,i),request),folder)
                r,e,v=evaluate(folder,side,i,arm,label)
                matches.append(r)
                events.extend(e)
                reverse.extend(v)
            summary.append(summarize(matches[-8:]))
            if label=="P2":
                require(len({m["generated_sha256"] for m in matches[-8:]})==1,side)
    require(len(set(r["path"] for r in matches))==80,"duplicate run")
    groups=defaultdict(Counter)
    for e in events:
        if e["at"]!="NONE":
            continue
        for scope in ("all","heavy"):
            if scope=="heavy" and float(e["front"])<100:
                continue
            for group in (e["group"],"B+R0" if e["group"] in ("B","R0") else None):
                if group:
                    for unit in (e["bp"],"all"):
                        groups[e["side"],group,scope,unit][e["source"]]+=1
    attribution=[]
    for (side,group,scope,bp),c in sorted(groups.items()):
        n=sum(c.values())
        attribution.append(dict(side=side,group=group,scope=scope,bp=bp,total=n,
            **{k:c[k] for k in SOURCES},**{k+"_pct":round(c[k]*100/n,2) for k in SOURCES}))
    for filename,out in [("games",matches),("events",events),("reverse",reverse),("summary",summary),
                         ("attribution",attribution)]:
        save(filename+".csv",out)
    print((ROOT/"summary.csv").read_text("utf8"))


if __name__=="__main__":
    main()
