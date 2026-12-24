"""Reproducible, fixed game splits. Only local snapshots. Metadata never enters the network."""
import hashlib
import json
from pathlib import Path

import torch

import data
from legacy import ROOT, CHECKPOINTS
from train import prepare, OUT

WARM = CHECKPOINTS / "soviet_lnn_moe.bin"
DIR = OUT/"phase2"
from architecture import PATHS
PUB = PATHS["phase2"]
CORPUS = PATHS["corpus"]
SPLIT = PATHS["split"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    target = path.resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("outside project")
    target.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def manifest():
    rows = json.loads(SPLIT.read_text(encoding="utf8"))
    ids = set()
    for item in rows:
        path = (OUT/item["path"]).resolve()
        if not path.is_relative_to(OUT) or sha(path) != item["sha256"] or item["sha256"] in ids:
            raise ValueError("missing, duplicate or altered trajectory")
        ids.add(item["sha256"])
    if {x["map"] for x in rows if x["set"]=="train"} & {x["map"] for x in rows if x["set"] in ("test","v1test")}:
        raise ValueError("maps overlap")
    return rows


def dataset(net, fold):
    files, batches, info = manifest(), [], []
    for n, f in enumerate(files):
        if f["set"] != fold:
            continue
        d, meta = data.real(OUT/f["path"], 911, raw=True)
        if meta["faction"] != 0 or meta["map_idx"] != f["map"] or meta["model_gen"] != f["generation"]:
            raise ValueError("wrong episode")
        info.append(dict(**meta, episode=n, sha256=f["sha256"]))
        d["episode"] = torch.full_like(d["tick"], n)
        # This tag is for validating downstream point association only.
        d["point_order"] = torch.where(d["pmask"].any(1), d["choice"][:, 1], -1)
        for i in range(0, len(d["tick"]), 512):
            batches.append(prepare(net, data.select(d, slice(i, i+512))))
    return {k: torch.cat([b[k] for b in batches]) for k in batches[0]}, info


def consecutive(d, horizon):
    index = {(e, s, t): i for i, (e, s, t) in enumerate(zip(
        d["episode"].tolist(), d["squad"].tolist(), d["tick"].tolist()))}
    if len(index) != len(d["tick"]):
        raise ValueError("ambiguous window")
    seq = torch.tensor([[index.get((e,s,t+j), -1) for j in range(horizon)] for e,s,t in index])
    return seq[(seq >= 0).all(1)]


def groups(name):
    # Only human annotations are grouped. No matching of raw input strings at inference.
    return [line.split("｜") for line in (CORPUS/name).read_text(encoding="utf8").splitlines() if line]


def conditions(d):
    """Pre-action predicates for annotated strategy families, in corpus row order."""
    x, s = d["mx"][:, 0], d["sx"][:, 0]
    return torch.stack((
        x[:, 10] < .125, x[:, 14] == 0, x[:, 43] < 0, x[:, 43] == 0, x[:, 43] > 0,
        (x[:, 19] == 0) & (x[:, 17:19].amax(1) == 1) & (x[:, 1] >= .5),
        (x[:, 19] == 1) & (x[:, 20] == 0),
        (x[:, 51] > .1) & (x[:, 25] == 0), x[:, 25] > 0,
        (s[:, 2] < .45) & (s[:, 7] == 0), s[:, 5] > 0,
        (s[:, 14] > 0) & (s[:, 24] < 0), s[:, 19] > 0, s[:, 20] > 0,
        (s[:, 7] > 0) & (s[:, 2] < .72), x[:, 30] >= .5,
        x[:, 16] > 0, (x[:, 51] > .1) & (x[:, 1] < .5),
        (x[:, 22] >= .75) & (x[:, 23] == 0), s[:, 24] > .3,
        (s[:, 0] == 0) & (s[:, 30] < 1.5), x[:, 42] > 0,
        x[:, 7] < .35, (x[:, 1] < .25) & (x[:, 11] >= x[:, 12])
    ), 1)


def alignment(d):
    masks = conditions(d)
    rows = []
    for text, mask in zip(groups("攻略.txt"), masks.T, strict=True):
        row = dict(situation=text[0], windows=int(mask.sum()))
        if mask.any():
            x = d["mx"][mask]
            row.update(episodes=int(d["episode"][mask].unique().numel()),
                       return_mean=float(d["value_target"][mask].mean()),
                       vp_margin_change_2=float(500*(x[:, 2, 9]-x[:, 0, 9]).mean()),
                       historical_micro_counts=torch.bincount(d["choice"][mask, 1], minlength=12).tolist())
        rows.append(row)
    return rows


def spoken_class(d, ix, act):
    """Annotation index for training and scoring ONLY. No text lookup in deployment."""
    m = ix[:, 1]
    balance = d["mx"][:, 0, 43].sign().long()+1
    # Rows 0..2 general VP move, 3..5 directed fuel move, 6..8 territory move.
    k = m.clamp(0, 2)*3 + balance
    k = torch.where((m == 1) & (act[:, 32] == 1), 9+balance, k)
    k = torch.where((m == 0) & (act[:, 31] == 1) & (act[:, 35] < .4), 12+balance, k)
    return torch.where(m >= 3, m+12, k)


def extrema(d):
    dist = d["pf"][:, :, 4]
    lo = dist.masked_fill(~d["pmask"], torch.inf).argmin(1)
    hi = dist.masked_fill(~d["pmask"], -torch.inf).argmax(1)
    return lo, hi


def targets(d):
    """Requested axis and target pairs, never network inputs."""
    lo, hi = extrema(d)
    out = []
    for axis, a, b in ((0, 4, 5), (1, 1, 2), (2, lo, hi), (1, 0, 4), (1, 0, 10)):
        if axis == 2:
            ok = (lo != hi) & (d["pmask"].sum(1) > 1)
        else:
            mask = d[("mmask", "smask")[axis]]
            ok = mask[:, a] & mask[:, b]
            a, b = torch.full_like(lo, a), torch.full_like(hi, b)
        out.append((axis, ok, a, b))
    return out

