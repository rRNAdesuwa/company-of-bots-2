"""Scripted, private one-mechanism worlds. Never run a worker, policy or optimizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import reverse_smoke
import tactical_v2_scar as scar
from tactical_v2_ppo import ACTIONS, BRIDGE, ROOT
from selfplay import digest


def prepare(base, action):
    key = 'local enabled = requested.controller == "computer"'
    if base.count(key)!=1 or action not in range(1,8):
        raise ValueError("Unexpected private probe initializer")
    return (base.replace(key,"local enabled = false"),
            scar.library()+f"\nlocal probeAction={action}\n"+(ROOT/"tactical_v2_probe.scar").read_text("utf8"))


def cover_proof(log, action, key, sid, reads):
    """Cross-check the last two observations independently of the summary."""
    timed = key.replace(r"t=[\d.]+", r"t=([\d.]+)")
    (start, target, before, source), = re.findall(
        r"TTC2_PICK "+timed+r".* target=(\d+) before=(-?\d+) .* source=(\S+)", log)
    if (int(target)<=0 or target!=reads[0][1] or int(before)>=2 or reads[0][2]!="call=true"
            or f"TTC2_SENT t={start} sid={sid} op=TTC2 target={target} sent=1" not in log):
        return False
    wall, bp, earliest = target, source, float(start)
    if action==4:
        if earliest<35 or f"TTC2_POINT id={target} " not in log:
            return False
        (finished, old, wall), = re.findall(
            r"TTC2_READ "+timed+rf"status=4 target={target} old=(\d+) product=(\d+)\b", log)
        if (int(old)<=0 or int(wall)<=0 or old==wall or float(finished)<=earliest
                or not re.search(rf"\bproduct={wall}\b", reads[-1][2])):
            return False
        bp, earliest = "sand_bag_soviet_mp", float(finished)
    samples = re.findall(r"TTC2_COVER "+timed+r"(.*)", log)
    if len(samples)<2:
        return False
    end, = re.findall(r"TTC2_READ "+timed+r"status=2 ", log)
    for stamp, detail in samples[-2:]:
        sample = re.fullmatch(rf"wall={wall} bp={re.escape(bp)} cover=2 distance=([\d.]+) "
                              r"moving=0 protected=1 valid=1 .*", detail)
        if not sample or float(sample[1])>2.8 or float(stamp)<=earliest:
            return False
        earliest = float(stamp)
    return earliest==float(end)


def verify(log,action):
    """Fail on a missing opportunity, dispatch-only, wrong sid or incomplete evidence."""
    if (log.count("TTC2_SCRIPT AI=false,false")!=1 or log.count(f"PROBE_DONE act={action} ")!=1
            or any(x in log for x in ("PROBE_ERROR","FATAL_"," ERR:","GYM_STEP #","TACTICAL_LOAD "))):
        raise ValueError("Missing scripted isolation or clean termination")
    sid, = re.findall(rf"TTC2_FIXTURE act={action} sid=(\d+) scripted=1",log)
    if action in (3,4) and f"PROBE_DONE act={action} selected=nil" in log:
        scans = re.findall(r"TTC2_SCAN .*",log)
        raise ValueError("No legal candidate. "+(scans[-1] if scans else "No scan"))
    ident, = re.findall(rf"PROBE_DONE act={action} selected=(\d+)\b",log)
    key = rf"side=soviet t=[\d.]+ id={ident} sid={sid} act={action} "
    pick, = re.findall(r"TTC2_PICK "+key+r"bp=\S+ mask=(\d+) ",log)
    reads = re.findall(r"TTC2_READ "+key+r"status=(\d) target=(\d+) (.*)",log)
    if action in (3,4) and reads and reads[-1][0] in ("3","5"):
        samples = re.findall(r"TTC2_COVER "+key+r"(.*)",log)
        raise ValueError(f"{reads[-1][2]} target={reads[-1][1]} "+(samples[-1] if samples else ""))
    if (int(pick)&(1|1<<action)!=(1|1<<action) or len({target for _,target,_ in reads})!=1
            or [s for s,_,_ in reads]!=(["1","4","2"] if action==4 else ["1","2"])):
        raise ValueError("Missing legal candidate, dispatch, product or effect")
    detail = reads[-1][2]
    values = dict(re.findall(r"(\w+)=([-\d.]+)",detail))

    def num(k):
        return float(values[k])

    if action==1:
        ok = num("gain")>=7.5 and num("dot")>=.766 and num("front")>=.766 and bool(
            re.search(r"TTC2_LOCK "+key+"blocked=MOVE ",log))
    elif action==2:
        ok = num("arc")==0 and num("d1")>=num("d0")+2 and 22<=num("d1")<=32
    elif action in (3,4):
        ok = (num("cover")==2 and num("samples")>=2 and "side=protected" in detail
              and cover_proof(log,action,key,sid,reads))
    elif action==5:
        ok = num("crew")>0 and num("weapon")==int(reads[-1][1])>0
    elif action==6:
        ok = (num("hp1")>=.88 and num("hp1")>num("hp0")+.02 and num("hq")>50
              and num("helper")==int(reads[-1][1]) and bool(re.search(r"TTC2_REPAIR "+key,log)))
    else:
        ok = num("after")>num("before") and num("donor0")>num("donor1")>=3
    if not ok:
        raise ValueError(f"Unconfirmed {ACTIONS[action]}: {detail}")
    return dict(sid=int(sid),decision=int(ident),effect=detail)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",action="store_true",required=True,help="Start isolated scripted experiments")
    p.add_argument("--action",type=int,choices=range(1,8),help="Single mechanism, defaults to all seven")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    root = (a.out or ROOT/time.strftime("probe_ttc2_%Y%m%d_%H%M%S")).resolve()
    root.mkdir(parents=True,exist_ok=False)
    results = dict(scripted=True,bridge=str(BRIDGE),sha256=digest(BRIDGE),cases={})
    for k in ([a.action] if a.action else range(1,8)):
        folder = root/f"{k}_{ACTIONS[k]}"
        try:
            reverse_smoke.run(folder,scripted_probe=lambda base:prepare(base,k),probe_bridge=BRIDGE)
            if digest(BRIDGE)!=results["sha256"]:
                raise RuntimeError("TTC2 probe bridge changed")
            log, = (folder/"job/native_logs").glob("coh2_frame_bridge_*.log")
            result = verify(log.read_text("utf8",errors="replace"),k)
            results["cases"][k] = dict(passed=True,log=str(log),**result)
        except (ValueError,KeyError,TimeoutError,RuntimeError) as e:
            results["cases"][k] = dict(passed=False,error=str(e) or "Missing evidence")
            # A failed scenario may be isolated. Never continue on lifecycle or authorization errors.
            if isinstance(e,RuntimeError) and not any(s in str(e) for s in ("PROBE_ERROR ","Gym_Init ERR")):
                raise
        finally:
            (root/"probe.json").write_text(json.dumps(results,indent=2),"utf8")
        print(ACTIONS[k],results["cases"][k],flush=True)
    return 0 if all(v["passed"] for v in results["cases"].values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
