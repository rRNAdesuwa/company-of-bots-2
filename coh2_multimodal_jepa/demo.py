"""One offline call, no command parser, game process, or IPC."""
import argparse
import json
from pathlib import Path

import torch

import data
from export import load_model
from model import pack
from train import OUT, prepare, distributions


@torch.no_grad()
def demo(net, text, path=None, row=0):
    if row < 0:
        raise ValueError("row must be nonnegative")
    if path:
        d, info = data.real(path, 911, row+1)
        if info["faction"] != 0:
            raise ValueError("the example deployment weights are Soviet")
    else:
        d = data.synthetic(1024, 19872)
    if row >= len(d["mx"]):
        raise ValueError("row not present")
    d = prepare(net, data.select(d, slice(row, row+1)))
    state = net.online.observe(d["field"][:, 0], d["dt"][:, 0])
    raw = pack([text])
    policy = net.control(state, d["previous"], d["prior"], d["pf"], d["point_prior"], data=raw)
    reply = net.generate(state, raw, limit=40)[0]
    cat, gates = distributions(policy, d)
    choice = [int(x.argmax(1)) if x.exp().sum() > 0 else None for x in cat]
    if path and choice[1] != int(d["choice"][0, 1]):
        # The recorded point set belongs only to its logged micro order.
        choice[2] = None
    return {"source": "GYM2 replay" if path else "synthetic fixture", "text": text,
            "mp": round(500*float(d["mx"][0, 0, 0])), "fuel": round(150*float(d["mx"][0, 0, 1])),
            "vp_difference": round(500*float(d["mx"][0, 0, 9])),
            "generated": reply.decode(errors="replace"), "raw_bytes_hex": reply.hex(),
            "macro_index": choice[0], "order_index": choice[1], "point_slot": choice[2],
            "gate_probabilities": gates.sigmoid()[0].tolist(), "value": policy.value.item()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("text")
    default = OUT / "inference.pt"
    if not default.exists():
        default = OUT.parent / "verified" / "inference.pt"
    p.add_argument("--weights", type=Path, default=default)
    p.add_argument("--traj", type=Path)
    p.add_argument("--row", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(demo(load_model(a.weights), a.text, a.traj, a.row), indent=2, ensure_ascii=False))
