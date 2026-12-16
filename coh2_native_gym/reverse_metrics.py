"""Verify consecutive 8 Hz engine samples from reverse_smoke.py and export per-case metrics."""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import dataclass
import csv
from math import hypot,isfinite
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    t: float
    eid: float
    x: float
    z: float
    hx: float
    hz: float
    moving: float
    squad_moving: float
    tx: float
    tz: float
    visible: float
    can_attack: float
    target: float
    attacking: float
    setup: float
    threat_eid: float


def summarize(index, bp, mode, samples):
    a,b=samples[0],samples[-1]
    requested = (10,18,10,38)[(index-1)//10] if index<=40 else 55 if index<=44 else 27 if index==51 else 20
    if b.t!=(24 if requested>=38 else 16) or any(
            r.t!=i/8 or not all(map(isfinite,vars(r).values())) or
            r.eid!=a.eid or r.threat_eid!=a.threat_eid or not .9<hypot(r.hx,r.hz)<1.1
            for i,r in enumerate(samples)):
        raise ValueError(f"Invalid timing, heading or entity identity in case {index}")
    gun="gun" in bp
    h=hypot(a.hx,a.hz)
    delta=((b.x-a.x)*a.hx+(b.z-a.z)*a.hz)/h
    minimum=min((a.hx*r.hx+a.hz*r.hz)/(h*hypot(r.hx,r.hz)) for r in samples)
    distance=lambda r:hypot(r.tx-r.x,r.tz-r.z)
    front=((a.tx-a.x)*a.hx+(a.tz-a.z)*a.hz)/(h*distance(a))
    gain=distance(b)-distance(a)
    drift=max(hypot(r.tx-a.tx,r.tz-a.tz) for r in samples)
    moving=[i for i,r in enumerate(samples) if r.moving]
    last=moving[-1] if moving else -1
    stop=samples[last+1].t if 0<=last<len(samples)-1 else None
    def valid(r):
        return r.visible and r.can_attack and r.target and (not gun or r.setup)
    # Confirm for two consecutive samples after the last movement (including any reorientation).
    ready=next((samples[i].t for i in range(last+1,len(samples)-1)
                if valid(samples[i]) and valid(samples[i+1])),None) if stop is not None else None
    firing=next((r.t for r in samples if ready is not None and r.t>=ready and r.attacking),None)
    passed=bool(a.visible and front>.94 and moving and drift<.5 and delta<-.8*requested and
                gain>.8*requested and minimum>.9 and stop is not None and ready is not None)
    return dict(case=index,bp=bp,mode=mode,requested=requested,samples=len(samples),
                entity=int(a.eid),threat=int(a.threat_eid),initial_front=round(front,4),
                dot=round(delta,3),min_heading=round(minimum,4),distance_gain=round(gain,3),
                threat_drift=round(drift,3),moving_samples=len(moving),stop_s=stop,ready_s=ready,
                after_stop_s=round(ready-stop,3) if ready is not None else None,
                attack_flag_s=firing,visible_end=bool(b.visible),passed=passed)


def analyze(log):
    groups=defaultdict(list)
    if ("PROBE_DONE" not in log or "PROBE_SCRIPT soviet,german AI=false,false" not in log or
            any(s in log for s in ("GYM_STEP #","PROBE_ERROR","AT_AUDIT error","Gym_Init ERR"))):
        raise ValueError("Incomplete or mixed probe")
    for line in log.splitlines():
        if "REV|" in line:
            index,bp,mode,*rest=line.split("REV|",1)[1].split("|")
            groups[int(index),bp,mode].append(Sample(*map(float,rest)))
    rows=[summarize(*key,samples) for key,samples in sorted(groups.items())]
    identifiers=list(range(1,49))
    if [r["case"] for r in rows] not in (identifiers,identifiers+[50,51]):
        raise ValueError("Incomplete case matrix")
    for offset in range(0,40,10):
        if [r["mode"] for r in rows[offset:offset+10]] != (["move","reverse"]*2+
                                                             ["move","reverse","facing"]*2):
            raise ValueError("Invalid control sequence")
    if len(rows)==50:
        if ("reason=stalled" not in log or "intent=hq" not in log or
                not all("source="+name+" " in log for name in ("AUTO","ATK","AMOVE","CAP"))):
            raise ValueError("Missing engine fallback or audit evidence")
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    root=parser.parse_args().directory
    log,=(root/"job/native_logs").glob("coh2_frame_bridge_*.log")
    text=log.read_text("utf8",errors="replace")
    rows=analyze(text)
    with (root/"metrics.csv").open("w",encoding="utf8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("cases",len(rows),"samples",sum(r["samples"] for r in rows))
    # Long tank controls move beyond observed engagement range and are not short-segment gates.
    required=[r for r in rows if r["mode"]!="move" and (r["requested"]<=27 or "gun" in r["bp"])]
    print("short explicit, long gun and integrated pass",sum(r["passed"] for r in required),"/",len(required))
    if not all(r["passed"] for r in required) or text.count("reason=complete")!=(5 if len(rows)==50 else 4):
        raise SystemExit("Inspect failures before enabling")
