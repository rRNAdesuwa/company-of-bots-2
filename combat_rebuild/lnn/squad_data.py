"""Contiguous replay sequences with per-unit orders and observed capture objectives."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json

import numpy as np

from ..actions import OPS
from .corpus import digest
from .features import CANDIDATE_NAMES, TICKS_PER_SECOND
from .train import Window


POINT, OWN_TEAM, NEUTRAL, OPPOSING = (CANDIDATE_NAMES.index(k) for k in
                                    ("point", "own_team", "neutral", "opposing_team"))
CAPTURE, MOVE = OPS.index(42), OPS.index(38)


@dataclass
class SquadWindow(Window):
    # Rows contain the local frame, the acting squad and its demonstrated point.
    objectives: np.ndarray
    opening: np.ndarray


def objective_labels(labels, pos, ids, units, offsets, ticks, source):
    """Future observations supervise earlier moves only; these labels never enter the encoder."""
    goals = {}
    confirmed = set()
    approach = set()
    orders = defaultdict(list)
    points = []
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        points.append({int(ids[lo+k]):int(k) for k in np.flatnonzero(units[lo:hi, POINT])})
    for i, (t, a, op, _, _, _) in enumerate(labels):
        if op == MOVE or units[offsets[t]+a, CANDIDATE_NAMES.index("squad")]:
            orders[t, int(ids[offsets[t]+a])].append(i)
    for t, a, op, _, dest, _ in labels:
        if op != CAPTURE or dest < 0:
            continue
        point = units[offsets[t]+dest]
        if not (point[POINT] and (point[NEUTRAL] or point[OPPOSING])):
            continue
        key = (int(t), int(a))
        if key in goals and goals[key] != dest:
            continue
        goals[key] = int(dest)
        squad_id, point_id = int(ids[offsets[t]+a]), int(ids[offsets[t]+dest])
        for j in range(t+1, len(ticks)):
            if source[j] != source[j-1]+1 or ticks[j]-ticks[t] > 90*TICKS_PER_SECOND:
                break
            k = points[j].get(point_id)
            if k is None:
                break
            if not units[offsets[j]+k, OWN_TEAM]:
                continue
            confirmed.add(key)
            for prev in range(t-1, -1, -1):
                if source[prev]+1 != source[prev+1] or ticks[t]-ticks[prev] > 60*TICKS_PER_SECOND:
                    break
                actions = orders.get((prev, squad_id), ())
                if not actions:
                    continue
                k = points[prev].get(point_id)
                if k is None or any(labels[i, 2] != MOVE or labels[i, 4] >= 0 for i in actions):
                    break
                a0 = int(labels[actions[0], 1])
                origin, target = units[offsets[prev]+a0], units[offsets[prev]+k]
                if not (origin[2] and target[2] and (target[NEUTRAL] or target[OPPOSING])):
                    break
                distance = np.linalg.norm(origin[:2]-target[:2])
                if all(np.linalg.norm(pos[i, [0, 2]]-target[:2]) < distance for i in actions):
                    earlier = (prev, a0)
                    if earlier not in goals:
                        goals[earlier] = k
                        approach.add(earlier)
            break
    rows = np.asarray([(t,a,k) for (t,a),k in sorted(goals.items())], dtype=np.int64).reshape(-1,3)
    return rows, len(confirmed), len(approach)


def load_game(folder, key, split, templates, length=12):
    file = folder/(key+".npz")
    receipt = json.loads((folder/(key+".json")).read_bytes())
    if receipt["key"] != key or receipt["split"] != split or digest(file) != receipt["sha256"]:
        raise ValueError(f"Replay split or feature digest mismatch for {key}")
    with np.load(file, allow_pickle=False) as z:
        g, units, bp, offsets, ticks, events, raw, pos, ids, source = (
            z[k] for k in ("global_x","units","bp","offsets","ticks","events","labels","positions",
                           "runtime_ids","source_frames"))
        local = z["templates"].tolist()
    if (len(ticks) != len(g) or len(source) != len(ticks) or np.any(np.diff(source) <= 0)
            or np.any(np.diff(ticks) < 0) or offsets[-1] != len(ids) or len(ids) != len(units)):
        raise ValueError(f"Inconsistent replay chronology for {key}")
    vocab = {name:i for i,name in enumerate(templates)}
    op = np.asarray([OPS.index(json.loads(s)["opcode"]) for s in local], dtype=np.int64)
    variant = np.asarray([vocab.get(s, -1) for s in local], dtype=np.int64)
    labels = np.column_stack((raw[:, :2], op[raw[:,2]], variant[raw[:,2]], raw[:,3:])).astype(np.int64)
    goals, confirmed, approach = objective_labels(labels, pos, ids, units, offsets, ticks, source)
    windows = []
    breaks = [0, *(np.flatnonzero(np.diff(source) != 1)+1), len(source)]
    for left,right in zip(breaks[:-1], breaks[1:]):
        for start in range(left, right, length):
            end = min(start+length, right)
            n = int(np.diff(offsets[start:end+1]).max())
            u = np.zeros((end-start,n,units.shape[-1]), dtype=np.float32)
            b = np.zeros((end-start,n), dtype=np.int32)
            for t in range(start,end):
                lo,hi = offsets[t:t+2]
                u[t-start,:hi-lo], b[t-start,:hi-lo] = units[lo:hi], bp[lo:hi]
            take = (labels[:,0] >= start) & (labels[:,0] < end)
            y = labels[take].copy()
            y[:,0] -= start
            objectives = goals[(goals[:,0] >= start) & (goals[:,0] < end)].copy()
            objectives[:,0] -= start
            seconds = np.diff(ticks[start:end], prepend=ticks[start]).astype(np.float32)/TICKS_PER_SECOND
            windows.append(SquadWindow(g[start:end],u,b,seconds,events[start:end],y,pos[take],
                                       objectives,ticks[start:end] <= 300*TICKS_PER_SECOND))
    stats = Counter(games=1, frames=len(g), opening_frames=receipt["opening_frames"], orders=len(labels),
                    unknown_templates=int((labels[:,3]<0).sum()), objectives=len(goals),
                    observed_following_ownership=confirmed, earlier_moves=approach)
    return windows, stats
