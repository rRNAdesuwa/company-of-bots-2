"""Compact policy samples and public score signals for natural model-controlled matches."""
import math

import numpy as np

from .corpus import digest


def public_scores(frame):
    facts = {(f["subject"],f["field"]):f["value"] for f in frame["facts"]
             if f["domain"] == "objectives_supply" and f["knowledge"] == "current"}
    own = facts.get(("public_vp:own_team","victory_points"))
    enemy = facts.get(("public_vp:opposing_team","victory_points"))
    ticket_margin = (own-enemy)/500 if all(type(x) in (int,float) and 0 <= x <= 500 for x in (own,enemy)) else math.nan
    owners = [facts.get((subject,"owner_team_relation")) for (subject,field),kind in facts.items()
              if field == "kind" and kind == "victory"]
    valid = owners and all(o in ("own_team","opposing_team","neutral") for o in owners)
    point_margin = (owners.count("own_team")-owners.count("opposing_team"))/len(owners) if valid else math.nan
    return ticket_margin,point_margin,len(owners)


class Rollout:
    def __init__(self):
        self.rows = []

    def add(self, frame, seq, sample):
        tick = frame["completed_tick"]
        if self.rows and (seq <= self.rows[-1]["seq"] or tick <= self.rows[-1]["tick"]):
            raise ValueError("Duplicate rollout observation")
        tickets,points,point_count = public_scores(frame)
        self.rows.append(dict(sample,tick=tick,seq=seq,tickets=tickets,points=points,point_count=point_count))

    def commit(self, file):
        if not self.rows:
            raise ValueError("Empty training rollout")
        arrays = {k:np.asarray([r[k] for r in self.rows]) for k in
                  ("tick","seq","tickets","points","point_count","old_logp","value","state")}
        arrays.update(offsets=np.cumsum([0,*[len(r["actors"]) for r in self.rows]]),
                      actors=np.concatenate([r["actors"] for r in self.rows]),
                      selected=np.concatenate([r["selected"] for r in self.rows]))
        temp = file.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez_compressed(stream,**arrays)
        temp.replace(file)
        return dict(path=str(file),sha256=digest(file),observations=len(self.rows),
                    ticket_frames=int(np.isfinite(arrays["tickets"]).sum()),
                    point_frames=int(np.isfinite(arrays["points"]).sum()))
