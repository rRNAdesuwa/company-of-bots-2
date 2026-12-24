"""Paired offline runs. No access to active worker directories."""
from dataclasses import asdict
import hashlib
import json
import time
import torch

from train import OUT, make_set, fit
from model import Unified
from legacy import CHECKPOINTS, ROOT

WARM = CHECKPOINTS / "soviet_lnn_moe.bin"
ARMS = {"multimodal": (True, .3), "action_only": (False, .3), "demand_only": (True, 0.)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature():
    return {p: digest(ROOT / p) for p in ("model.py", "train.py", "legacy.py", "sadl.py", "data.py", "trajectory.py")}


def fit_arms(train_path, seeds, steps, arms=ARMS, reuse=False):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    for seed in seeds:
        torch.manual_seed(seed)
        dataset, info = make_set(Unified(WARM), 2048, 42, train_path, 768)
        for name in arms:
            multimodal, supply = ARMS[name]
            label = f"{name}_{seed}"
            dest = OUT / ("compat_"+label+".pt")
            meta = OUT / ("compat_"+label+".json")
            config = dict(seed=seed, steps=steps, arm=name, supply_weight=supply, batch=64,
                          fixed_synthetic_seed=42, train_sha=digest(train_path) if train_path else None,
                          warm_sha=digest(WARM), source=signature())
            if reuse and dest.exists() and meta.exists():
                previous = json.loads(meta.read_text(encoding="utf-8"))
                if previous["config"] == config and previous["model_sha"] == digest(dest):
                    print("reuse", label, flush=True)
                    yield label, previous
                    continue
            print(label, config, info, flush=True)
            torch.manual_seed(seed)
            model = Unified(WARM)
            start = time.perf_counter()
            log = fit(model, dataset, steps, seed, multimodal=multimodal, supply_weight=supply)
            elapsed = time.perf_counter()-start
            torch.save(model.state_dict(), dest)
            report = dict(config=config, train=info, warm=asdict(model.meta), model_sha=digest(dest),
                          seconds=elapsed, history=log)
            meta.write_text(json.dumps(report, indent=2), encoding="utf-8")
            yield label, report


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    list(fit_arms(a.train, a.seeds, a.steps, reuse=a.reuse))
