"""Export only the single online inference graph. The training state is separate."""
import argparse
from pathlib import Path
import struct
import torch
from model import Unified
from reply import Anchored
from train import OUT


def online_tensors(net):
    for layer in (net.online.field, net.online.sensory, net.online.loop,
                  net.online.router, net.online.experts, net.online.project,
                  net.action, net.actor.trunk, net.actor.motor, net.actor.value,
                  net.readout, net.predictor):
        yield from layer.parameters()


def flat(tensors):
    return torch.cat([p.detach().cpu().flatten() for p in tensors]).numpy().astype("<f4", copy=False)


def export(net, faction, name="unified.mja"):
    if faction not in (0, 1) or (net.meta and net.meta.faction != faction):
        raise ValueError("unexpected faction")
    if Path(name).name != name or Path(name).suffix != ".mja":
        raise ValueError("use a local .mja filename")
    import numpy as np
    native, extra = flat(net.base.packed()), flat(online_tensors(net))
    if not (np.isfinite(native).all() and np.isfinite(extra).all()):
        raise ValueError("nonfinite weights")
    payload = native.tobytes()+extra.tobytes()
    magic = b"MJA2" if isinstance(net, Anchored) else b"MJA1"
    header = struct.pack("<4sIII", magic, faction, native.size, extra.size)
    h = 2166136261
    for b in header + payload:
        h = ((h ^ b) * 16777619) & 0xffffffff
    OUT.mkdir(exist_ok=True)
    dest = OUT / name
    temp = dest.with_suffix(".mja.tmp")
    temp.write_bytes(header + struct.pack("<I", h) + payload)
    temp.replace(dest)
    return dest


def load_model(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights.get("format") == "MJA2":
        net = Anchored()
        weights = weights["weights"]
    else:
        net = Unified()
    net.load_state_dict(weights)
    return net.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("--faction", type=int, choices=[0, 1], required=True)
    a = p.parse_args()
    print(export(load_model(a.weights), a.faction))
