"""Controlled text interventions on replayed states. No claim of a human reference action."""
import argparse
import json
from pathlib import Path

import torch

import data
from export import load_model
from model import pack
from train import OUT, distributions, prepare
from experiment import digest


@torch.inference_mode()
def replay_contrast(net, d, cap=256):
    # A GYM2 point row belongs to the logged order. Only compare two distances
    # with that order fixed, and restrict labels to points of the requested kind.
    fuel = (d["choice"][:, 1] == 1)
    land = (d["choice"][:, 1] == 2)
    kind = (fuel[:, None] & (d["pf"][:, :, 1] == 1)) | (
        land[:, None] & (d["pf"][:, :, :3].abs().sum(-1) == 0))
    kind = kind & d["pmask"]
    distance = d["pf"][:, :, 4]
    near = distance.masked_fill(~kind, torch.inf).argmin(1)
    far = distance.masked_fill(~kind, -torch.inf).argmax(1)
    eligible = (d["mmask"][:, 4:6].all(1), d["smask"][:, 1:3].all(1),
                (kind.sum(1) >= 2) & (near != far))
    summary = {}
    for i, (name, valid) in enumerate(zip(("macro", "micro", "point"), eligible)):
        idx = torch.where(valid)[0][:cap]
        if len(idx) == 0:
            summary[name] = {"eligible": 0}
            continue
        batch = prepare(net, data.select(d, idx))
        state = net.online.observe(batch["field"][:, 0], batch["dt"][:, 0])
        a, b = ((4, 5), (1, 2), (near[idx], far[idx]))[i]
        rows = torch.arange(len(idx))
        other = rows % 8
        if i == 2:
            other = (other & 4) | (2*land[idx].long())
        codes = other & ~(4 >> i)
        metrics = {"eligible": int(valid.sum()), "tested": len(idx)}
        for lang in ("zh",):
            probabilities = []
            for v in (0, 4 >> i):
                text = pack([data.instruction(c) for c in (codes | v).tolist()])
                out = net.control(state, batch["previous"], batch["prior"], batch["pf"],
                                  batch["point_prior"], data=text)
                probabilities.append(distributions(out, batch)[0][i].exp())
            p, q = probabilities
            # Probability change for each target under its own prompt versus the swap.
            change = torch.cat((p[rows, a]-q[rows, a], q[rows, b]-p[rows, b]))
            matches = torch.cat((p.argmax(1) == a, q.argmax(1) == b))
            metrics[lang] = dict(mean_target_delta=float(change.mean()),
                                 increase_rate=float((change > 0).float().mean()),
                                 top1=float(matches.float().mean()))
        summary[name] = metrics
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("test", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    net = load_model(OUT/"inference.pt")
    d, info = data.real(args.test, 911)
    if info["faction"] != 0:
        raise ValueError("requires Soviet replay")
    result = dict(weights=digest(OUT/"inference.pt"), test=digest(args.test),
                  contrast=replay_contrast(net, d))
    print(result)
    (OUT/"contrast.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
