"""Align headerless state JSONL and parsed replay-command JSONL by nearest tick."""
import argparse, bisect, json
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument("states", type=Path); p.add_argument("actions", type=Path); p.add_argument("output", type=Path); p.add_argument("--tolerance", type=int, default=2); a=p.parse_args()
states=[json.loads(x) for x in a.states.read_text(encoding="utf-8").splitlines() if x.strip()]; ticks=[x["tick"] for x in states]
with a.output.open("w", encoding="utf-8") as out:
    for line in a.actions.read_text(encoding="utf-8").splitlines():
        action=json.loads(line); i=min(bisect.bisect_left(ticks, action["tick"]), len(ticks)-1)
        candidates=[j for j in (i-1,i) if 0 <= j < len(states)]; j=min(candidates,key=lambda n:abs(ticks[n]-action["tick"]))
        if abs(ticks[j]-action["tick"]) <= a.tolerance: out.write(json.dumps({"state":states[j],"action":action},separators=(",",":"))+"\n")
