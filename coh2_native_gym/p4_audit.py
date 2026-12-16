"""Rebuild the small P4 evidence tables from local, replay-free worker logs."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

from selfplay import SIDES, digest
from tactical_branch import BRIDGE, checkpoint
from tactical_ppo_update import adam, load

ROOT = Path(__file__).resolve().parent/"realtime_tactics_audit"/"p4"
RUNS = ("soviet","german","selfplay","mixed","funds","warm")
EVENT = re.compile(r"P4_(PICK|READ|COST|START|PRODUCT|FUNDS) side=(\w+) ")
FIELDS = re.compile(r"(\w+)=([^ ]+)")


def check(value, context):
    if not value:
        raise ValueError(context)


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def counts(values,n):
    c = Counter(values)
    return [c[i] for i in range(n)]


def proof(folder,game,row):
    name = row["faction"]
    wid = row["worker"]
    pid = game["pid"]
    meta = row["tactical"]
    job = folder/f"job_w{wid:02d}"
    path = job/"native_logs"/f"coh2_frame_bridge_{pid}.log"
    content = path.read_text("utf8",errors="replace")
    request = next(x for x in (job/"promoter_session.lua").read_text("utf8").splitlines()
                   if x.startswith("PROMOTER_REQUEST_JSON = "))
    config = json.loads(json.loads(request.split(" = ",1)[1]))
    lobby,rt = config["lobby"],config["runtime"]
    check(lobby["ticket_count"]==500 and lobby["fog_of_war"]=="standard" and lobby["map_id"]==game["map"]
          and lobby["starting_resources"]=="standard" and not rt["save_replays"]
          and not rt["export_replays_to_playback"] and rt["disable_rendering"],path)
    stdout = (folder/f"worker_w{wid:02d}.stdout.log").read_text()
    check(f"pid={pid} private=True exited=1 rec=0 bridge={digest(BRIDGE)}" in stdout, path)
    fac = SIDES.index(name)
    check(all(x in content for x in ("FASTSIM_ACTIVE burst=8", "GYM_POLICY explore=0 ",
          f"TACTICAL_LOAD ep=1 fac={fac} base={row['gen']} gen={meta['gen']} sample={int(meta['sample'])}",
          f"TACTICAL_COMMIT ep=1 fac={fac} gen={meta['gen']} decisions={meta['decisions']}",
          f"GYM_EP_END ep=1 fac={fac} win={row['sign']} ")) and not any(
          x in content for x in ("FATAL_"," ERR:","fallback fresh init","fallback=error")),path)
    if row["diff"]==3:
        check("isAI=true aiEnabled=true reqDiff=3 actualDiff=3" in content and
              f"team=0 race={name} aiEnabled=false oppRace={SIDES[1-fac]}" in content and
              "SLOT_RATES ownDiff=0 ownFuel=4.00" in content, path)
    else:
        check("ai=false,false resources=1.0,1.0 fog=standard blind=2" in content and
              "SELFPLAY_COMMIT ep=1" in content and "OPP_AI_VERIFIED" not in content, path)
    records = defaultdict(lambda: defaultdict(list))
    for n,line in enumerate(content.splitlines(),1):
        m = EVENT.search(line)
        if not m or m[2]!=name:
            continue
        f = dict(FIELDS.findall(line))
        records[int(f["id"])][m[1]].append((n,f,line[m.start():]))
    check(sorted(records)==list(range(1,meta["decisions"]+1)),path)
    return path,records


def audit_decisions(path,records,meta,identity):
    acts,statuses,confirmed = [],[],[]
    results,finances = [],[]
    for i,events in records.items():
        (start,pick,_), = events["PICK"]
        act,mask = int(pick["act"]),int(pick["mask"])
        check(mask in (3,5,9) and mask&(1<<act) and float(pick["logp"])<=0,(path,start))
        acts.append(act)
        if not act:
            check(not events["READ"],(path,start))
            statuses.append(0)
            continue
        last,r,text = events["READ"][-1]
        check(all(f["sid"]==pick["sid"] and int(f["act"])==act for _,f,_ in events["READ"]),(path,last))
        statuses.append(int(r["status"]))
        if r["status"]=="2":
            confirmed.append(act)
            check(events["READ"][0][1]["status"]=="1" and float(r["t"])>float(pick["t"]),(path,last))
            if act==1:
                check(float(r["gain"])>7 and float(r["dot"])>=.85 and float(r["front"])>=.94
                      and r["reverse"]=="complete",(path,last))
            if act==2:
                check(pick["at"]=="NONE" and (("pull" in r and float(r["pull"])>=3 and
                    float(r["d1"])-float(r["d0"])>=1.99) or ("escort" in r and r["armorLock"]=="0")),(path,last))
            if act==3:
                olds = {f["old"] for _,f,_ in events["START"]}
                check(any(p["old"] in olds and p["old"]!=p["new"]==r["new"]
                    and p["progress"]=="1" for _,p,_ in events["PRODUCT"]) and
                    r["before"]!="2" and r["cover"]=="2" and float(r["distance"])<=3.5,(path,last))
        results.append(dict(**identity,id=i,pick_line=start,read_line=last,
            pick=events["PICK"][0][2],outcome=text))
        if act==3:
            (_,cost,_), = events["COST"]
            check(cost["kind"] in ("bag","fence") and float(cost["immediate"])==0,(path,start))
            settlement = [f for _,f,_ in events["READ"] if "net" in f]
            check(len(settlement)==1,(path,start))
            f = settlement[0]
            if "samples" in f:
                check(int(f["samples"])==round((float(f["t"])-float(cost["t"]))*8) and
                    abs(float(cost["mu"])+float(f["income"])-float(f["endMu"])-float(f["net"]))<.001,(path,start))
            if f["clean"]=="true":
                check(abs(float(f["net"]))<.01,(path,start))
            finances.append(dict(**identity,id=i,kind=cost["kind"],start=cost["t"],end=f["t"],
                immediate=cost["immediate"],initial=cost["mu"],income=f.get("income",""),final=f.get("endMu",""),
                samples=f.get("samples",""),raw_net=f["net"],clean=f["clean"],
                transitions=" ".join(f"{n}@{p['t']}={p['delta']}" for n,p,_ in events["FUNDS"]
                                     if float(p["t"])<=float(f["t"]))))
    check(counts(acts,4)==meta["choices"] and counts(confirmed,4)==meta["effective"] and
          counts(statuses,6)==meta["statuses"] and meta["logp_verified"],path)
    return results,finances


def main():
    seats,events,costs,updates = [],[],[],[]
    for run in RUNS:
        folder = ROOT/run/"batch_00001"
        for src in ("experts","pairs"):
            f = folder/(src+".json")
            if not f.exists():
                continue
            for g in json.loads(f.read_text())["episodes"]:
                for name in SIDES:
                    if name not in g:
                        continue
                    r = g[name]
                    path,records = proof(folder,g,r)
                    t = r["tactical"]
                    key = dict(run=run,pid=g["pid"],side=name)
                    selected,money = audit_decisions(path,records,t,key)
                    events.extend(selected)
                    costs.extend(money)
                    seats.append(dict(**key,map=g["map"],diff=r["diff"],train=r["train"],win=r["sign"]>0,
                        vp=r["vp"],game_sec=r["seconds"],base=r["gen"],gen=t["gen"],temp=t["temperature"],
                        n=t["decisions"],masks=t["masks"],choices=t["choices"],effects=t["effective"],
                        statuses=t["statuses"],log=str(path.relative_to(ROOT).as_posix()),log_sha=digest(path),
                        v4_sha=r["sha256"],ttraj_sha=t["sha256"]))
        report = folder/"updates.json"
        if run in ("warm","funds"):
            check(not report.exists(),run)
            continue
        for name,r in json.loads(report.read_text()).items():
            j = SIDES.index(name)
            src,dst = [checkpoint(folder.parent/d,j) for d in ("initial","round_00001")]
            gen,w = load(dst,j)
            matching = [x for x in seats if x["run"]==run and x["side"]==name and x["train"]]
            check(gen==r["gen"]==r["before"]+1 and r["sha256"]==digest(dst) and digest(src)!=digest(dst)
                  and adam(dst,gen)[0]==r["clock"] and r["decisions"]==sum(x["n"] for x in matching)
                  and len(matching)==r["eps"] and r["finite"] and 0<=r["kl"]<=r["kl_limit"]
                  and r["actor_delta"]>0 and r["deleted"],report)
            updates.append(dict(run=run,side=name,initial=digest(src),final=digest(dst),
                adam=digest(dst.with_suffix(".bin.opt")),**r))
    check(len(seats)==24 and sum(s["train"] for s in seats)==20 and len(updates)==6,"incomplete run")
    check(all(x["choices"][0]==x["n"] for x in seats if x["run"]=="warm"),"warm start")
    # The extra read-only run logged all original P4 events plus HQ upgrade balances.
    def crossing(run):
        path, = (ROOT/run/"batch_00001"/"job_w02"/"native_logs").glob("coh2_frame_bridge_*.log")
        text = path.read_text("utf8",errors="replace")
        return [l[m.start():] for l in text.splitlines() if (m:=EVENT.search(l))],text
    previous,_ = crossing("mixed")
    repeat,detail = crossing("funds")
    check(len(previous)==121 and previous==repeat and
          "eid=33332 kind=bunker_med call=true mu=60.940548 after=0.940548" in detail and
          "P4_HEAL_CONFIRMED t=403.375 bunker=33332" in detail,"medical upgrade audit")
    print("crossing tactical event lines matched",len(previous))
    check(not any(f.is_file() for pattern in ("*.rec","*.traj*","*.ttraj*") for f in ROOT.rglob(pattern)),ROOT)
    write("seats.csv",seats)
    write("selected.csv",events)
    write("construction.csv",costs)
    (ROOT/"updates.json").write_text(json.dumps(updates,indent=2,allow_nan=False),encoding="utf8")
    for run in (*RUNS,"training"):
        rows = [x for x in seats if (x["train"] if run=="training" else x["run"]==run)]
        print(run,len(rows),sum(x["n"] for x in rows),
              {k:list(map(sum,zip(*(r[k] for r in rows)))) for k in ("masks","choices","effects","statuses")})
    print("clean construction windows",Counter((c["kind"],c["clean"]) for c in costs if c["run"]!="funds"))


if __name__=="__main__":
    main()
