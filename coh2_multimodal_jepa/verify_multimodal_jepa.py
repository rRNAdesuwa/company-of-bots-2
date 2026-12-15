"""Six offline audits. No worker discovery, process control or writes to any training tree."""
import argparse
import json
from pathlib import Path
import platform
import sys
from statistics import mean

import numpy as np
import torch

import data
from audit import no_embedding
from evaluate import accuracy, answers, evaluate, fusion, time_policy
from experiment import ARMS, WARM, digest, fit_arms
from export import load_model
from legacy import CHECKPOINTS, ROOT
from model import Unified, Policy
from native import native_audit
from train import OUT, prepare, make_set
from reply import calibrate
from real_probe import replay_contrast


def protection_snapshot():
    paths = [WARM, CHECKPOINTS/"ostheer_lnn_moe.bin",
             ROOT.parent/"coh2_native_gym/hook/build/bin/Release/coh2_fastsim_bridge.dll"]
    return {p.name: {"sha256": digest(p), "mtime_ns": p.stat().st_mtime_ns}
            for p in paths if p.is_file()}


def summarize(runs, domains):
    summary = {}
    for arm in ARMS:
        rows = [row for row in runs.values() if row["fit"]["config"]["arm"] == arm]
        group = {}
        for key in domains:
            s = [r[key] for r in rows]
            metrics = {}
            for name in ("mse", "normalized_mse", "copy_mse", "permuted_action_mse"):
                metrics[name] = mean(m[name] for m in s)
            for sub in ("h", "z", "balance", "local", "goal2", "no_goal", "permuted_goal"):
                metrics[sub] = {field: mean(m[sub][field] for m in s)
                                if all(m[sub][field] is not None for m in s) else None
                                for field in s[0][sub]}
            group[key] = metrics
        summary[arm] = group
    return summary


@torch.no_grad()
def legacy_scores(d):
    p = Policy(d["prior"][:, :30], d["prior"][:, 30:], d["point_prior"], d["value_target"]*0)
    return accuracy(p, d)


def eval_set(path):
    obs, info = data.real(path, 911)
    if info["faction"] != 0:
        raise ValueError("this benchmark is Soviet")
    return obs, dict(**info, sha256=digest(path))


def verify(args):
    if sys.flags.optimize:
        raise RuntimeError("assertions must be enabled")
    if len(set(args.seeds)) != len(args.seeds) or args.steps <= 0:
        raise ValueError("distinct seeds, positive steps required")
    if (args.train is None) != (args.test is None):
        raise ValueError("provide both offline episodes or neither")
    if args.train and digest(args.train) == digest(args.test):
        raise ValueError("identical train and test episodes")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    before = protection_snapshot()
    baseline = Unified(WARM).eval()
    report = {"schema": 1, "environment": dict(python=sys.version, os=platform.platform(),
              torch=str(torch.__version__), numpy=np.__version__, device="cpu", threads=1),
              "audit1": no_embedding(baseline), "runs": {}, "legacy": {}}
    print("audit1", report["audit1"], flush=True)
    domains = {"synthetic": data.synthetic(1024, 19872)}
    if args.test:
        obs, info = eval_set(args.test)
        domains["real"] = obs
        report["test"] = info
    for key, batch in domains.items():
        # Frozen V1 weights are identical across the paired arms.
        domains[key] = data.combine(*(prepare(baseline, data.select(batch, slice(i, i+256)))
                                    for i in range(0, len(batch["mx"]), 256)))
        report["legacy"][key] = legacy_scores(domains[key])
    for label, fit in fit_arms(args.train, args.seeds, args.steps, reuse=args.reuse):
        net = load_model(OUT/("compat_"+label+".pt"))
        row = {"fit": fit}
        for key, batch in domains.items():
            result = evaluate(net, batch)
            row[key] = result
            if fit["config"]["arm"] == "multimodal":
                row[key+"_qa"] = answers(net, batch, count=256)
            print(label, key, "h rank", result["h"]["effective_rank"], "z rank",
                  result["z"]["effective_rank"], "mse", result["mse"],
                  "goal joint", result["goal2"]["joint"], flush=True)
        if fit["config"]["arm"] == "multimodal":
            row["fusion"] = fusion(net)
            row["prefix_transfer"] = fusion(net, variant=2)
        report["runs"][label] = row
    report["means"] = summarize(report["runs"], domains.keys())
    # Pre-declared deployment artifact, never pick a seed on the test episode.
    label = "multimodal_"+str(args.seeds[0])
    report["exported"] = label
    initial = load_model(OUT/("compat_"+label+".pt"))
    corpus, _ = make_set(initial, 2048, 42, args.train, 768)
    adjusted = calibrate(initial, corpus, seed=args.seeds[0])
    torch.save({"format": "MJA2", "weights": adjusted.state_dict()}, OUT/"inference.pt")
    net = load_model(OUT/"inference.pt")
    assert no_embedding(net) == report["audit1"]
    held = fusion(net)
    for lang in ("zh",):
        assert held[lang]["accuracy"] == report["runs"][label]["fusion"][lang]["accuracy"]
    report["readout_calibration"] = dict(
        steps=900, batch=96, fusion=held, prefix_transfer=fusion(net, variant=2),
        qa={key: answers(net, batch, count=256) for key, batch in domains.items()},
        non_readout_weights_unchanged=True, sha256=digest(OUT/"inference.pt"))
    report["timing"] = time_policy(net, domains.get("real", domains["synthetic"]))
    report["native"] = native_audit(net, domains.get("real"))
    if "real" in domains:
        report["text_on_replay"] = replay_contrast(net, domains["real"])
    report["export_sha"] = digest(OUT/"unified.mja")
    assert before == protection_snapshot(), "protected artifacts changed externally during audit"
    report["protected_readonly"] = before
    # Keep negative results in the report. Do not make improvements a pass criterion.
    report["checks"] = {}
    for key in domains:
        metrics = report["means"]["multimodal"][key]
        report["checks"][key+"_nonconstant"] = (
            metrics["z"]["variance"] > 1.e-6 and metrics["z"]["effective_rank"] > 1.1)
        report["checks"][key+"_action_conditioning"] = metrics["permuted_action_mse"] != metrics["mse"]
    report["checks"]["native_reply_match"] = (report["native"]["runtime"]["reply_matches"] ==
                                                report["native"]["runtime"]["n"])
    path = OUT / "metrics.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("Wrote", path, report["checks"], flush=True)
    if not all(report["checks"].values()):
        raise AssertionError(report["checks"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, help="completed offline training .traj")
    p.add_argument("--test", type=Path, help="different held-out .traj")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 73])
    p.add_argument("--reuse", action="store_true", help="require identical config, code and weights hash for reuse")
    verify(p.parse_args())
