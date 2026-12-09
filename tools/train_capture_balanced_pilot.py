"""Fixed three-epoch control-balancing experiment on a trusted local feature cache.

The cache is a self-created local torch artifact, loaded with weights_only=False.
Do not supply downloaded/untrusted pickle files. No game/runtime integration.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time

WS = Path(__file__).absolute().parents[1]
REPO = WS / "moved/C/Users/rRNA/Documents/ChatGPT/Promoter"
sys.path.insert(0, str(REPO / "src"))
import numpy as np
import torch
from torch.nn import functional as F
from promoter_coh2.skill_policy import (SKILL_CONTRACT, CONTROL_NAMES, CaptureSequence,
    CaptureSkillPolicy, collate_capture_sequences, capture_skill_loss, validate_replay_splits)
from promoter_coh2.skill_segments import split_episodes

spec = importlib.util.spec_from_file_location("capture_original_trainer", REPO / "tools/train_skill_policy.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

CONFIG = {"seed": 20260922, "width": 64, "batch_size": 32, "epochs": 3,
          "device": "cuda", "cpu_threads": 2, "learning_rate": 3e-4,
          "optimizer": "AdamW", "weight_decay": 0.01, "gradient_clip_norm": 1.0,
          "checkpoint_selection": "fixed_final_epoch_3_no_validation_selection",
          "control_weight_formula": "n / (3 * n_class), training known valid controls only",
          "control_reduction": "torch cross_entropy weighted mean",
          "action_losses": "unchanged original joint/actor_partial/point_partial",
          "validation_metrics": "unchanged original unweighted evaluation"}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def value_hash(value):
    """Deterministic content identity for arrays, tensors and JSON-like values."""
    h = hashlib.sha256()
    def add(v):
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        if isinstance(v, np.ndarray):
            h.update(b"array:"); h.update(str(v.dtype).encode()); h.update(str(v.shape).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            h.update(b"dict:")
            for k in sorted(v):
                add(k); add(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b"list:"); h.update(str(len(v)).encode())
            for item in v:
                add(item)
        else:
            h.update(json.dumps(v, sort_keys=True, allow_nan=False).encode()); h.update(b";")
    add(value)
    return h.hexdigest()


def sequence_hash(sequences):
    return value_hash([{"metadata": s.metadata, "frames": s.frames} for s in sequences])


def source_hashes():
    paths = [Path(__file__), REPO / "tools/train_skill_policy.py"]
    paths += [REPO / "src/promoter_coh2" / n for n in
              ("skill_policy.py", "skill_segments.py", "large_observation.py", "command_binding.py", "action_parameters.py")]
    return {str(p): file_hash(p) for p in paths}


def check_index_contracts(rows, manifest):
    validate_replay_splits(rows)
    episodes = split_episodes(manifest)
    assignments = {e["replay_sha256"]: e["split"] for e in episodes}
    normalize = lambda s: "validation" if s == "val" else s
    for row in rows:
        if row["replay_sha256"] not in assignments or normalize(assignments[row["replay_sha256"]]) != normalize(row["split"]):
            raise ValueError("segment differs from original replay split")
    return {r["segment_id"]: r for r in rows}


def load_trusted_cache(cache_path):
    cache_path = Path(cache_path).absolute()
    before = file_hash(cache_path)
    # Explicitly authorized self-generated local cache; numpy metadata requires pickle.
    artifact = torch.load(cache_path, map_location="cpu", weights_only=False)
    if artifact.get("contract") != SKILL_CONTRACT:
        raise ValueError("feature cache contract mismatch")
    identity = artifact["dataset_identity"]
    if identity.get("contract") != SKILL_CONTRACT or identity.get("original_replay_splits_preserved") is not True or identity.get("test_states_read") is not False:
        raise ValueError("feature cache lacks original split/held-out contract")
    on_disk = json.loads((cache_path.parent / "dataset_identity.json").read_text(encoding="utf-8-sig"))
    if identity != on_disk:
        raise ValueError("cache and dataset identity JSON differ")
    if identity.get("source_code_sha256") != file_hash(REPO / "src/promoter_coh2/skill_policy.py"):
        raise ValueError("current skill policy differs from feature-cache encoder version")
    segments_path = Path(identity["segments_path"])
    segment_bytes = segments_path.read_bytes()
    if hashlib.sha256(segment_bytes).hexdigest() != identity["segments_sha256"]:
        raise ValueError("segment SHA256 mismatch")
    summary_path = segments_path.parent / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    if summary.get("segments_sha256") != identity["segments_sha256"]:
        raise ValueError("extraction summary segment SHA256 mismatch")
    manifest_path = Path(summary["manifest"])
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != summary["manifest_sha256"]:
        raise ValueError("original manifest SHA256 mismatch")
    rows = [json.loads(line) for line in segment_bytes.splitlines() if line.strip()]
    index = check_index_contracts(rows, json.loads(manifest_bytes))
    sequences = {}
    for cached in artifact["sequences"]:
        metadata = cached["metadata"]
        sid = metadata["segment_id"]
        if sid in sequences or sid not in index or metadata.get("contract") != SKILL_CONTRACT:
            raise ValueError("duplicate/unknown cached segment or contract mismatch")
        row = index[sid]
        if metadata["replay_sha256"] != row["replay_sha256"] or metadata["split"] != row["split"]:
            raise ValueError("cached segment changed replay/split identity")
        if metadata["split"] not in {"train", "validation", "val"}:
            raise ValueError("held-out sequence was cached for this training experiment")
        if not len(cached["inputs"]) == len(cached["targets"]) == len(row["steps"]):
            raise ValueError("cache input/target/segment lengths differ")
        frames = []
        for inputs, targets, step in zip(cached["inputs"], cached["targets"], row["steps"]):
            if set(inputs) & {"labels", "loss_valid"} or set(targets) != {"labels", "loss_valid"}:
                raise ValueError("cache input/target separation changed")
            if inputs["decision_tick"] != step["decision_tick"]:
                raise ValueError("cached decision clock differs from segment index")
            frames.append({**inputs, **targets})
        sequences[sid] = CaptureSequence(frames, metadata)
    train_ids, val_ids = identity["train_segment_ids"], identity["validation_segment_ids"]
    if not train_ids or not val_ids or len(set(train_ids + val_ids)) != len(train_ids + val_ids):
        raise ValueError("empty or overlapping retained segment IDs")
    train = [sequences[s] for s in train_ids]
    validation = [sequences[s] for s in val_ids]
    if any(s.metadata["split"] != "train" for s in train) or any(s.metadata["split"] not in {"validation", "val"} for s in validation):
        raise ValueError("cached retained split assignments disagree")
    train_replays = sorted({s.metadata["replay_sha256"] for s in train})
    validation_replays = sorted({s.metadata["replay_sha256"] for s in validation})
    if set(train_replays) & set(validation_replays):
        raise ValueError("train and validation share a replay")
    if before != file_hash(cache_path):
        raise ValueError("feature cache changed while loading")
    provenance = {"feature_cache": str(cache_path), "feature_cache_sha256": before,
        "segments_path": str(segments_path), "segments_sha256": identity["segments_sha256"],
        "extraction_summary_path": str(summary_path), "extraction_summary_sha256": file_hash(summary_path),
        "original_manifest": str(manifest_path), "original_manifest_sha256": summary["manifest_sha256"],
        "original_dataset_identity": identity, "train_replay_sha256s": train_replays,
        "validation_replay_sha256s": validation_replays, "original_replay_splits_verified": True,
        "test_states_read": False, "raw_state_sources_reread": False,
        "cache_load_weights_only": False, "cache_trust_basis": "self-created local policy_v1 artifact",
        "cached_sequence_count": len(sequences), "train_sequences": len(train), "validation_sequences": len(validation)}
    return train, validation, provenance


def control_weights(train):
    if any(s.metadata["split"] != "train" for s in train):
        raise ValueError("class weights may use training split only")
    counts = Counter(f["labels"]["control"] for s in train for f in s.frames
                     if f["loss_valid"] and f["labels"]["control"] >= 0)
    if set(counts) != set(range(len(CONTROL_NAMES))) or any(counts[c] <= 0 for c in range(len(CONTROL_NAMES))):
        raise ValueError("every control class requires positive training support")
    total = sum(counts.values())
    return torch.tensor([total / (len(CONTROL_NAMES) * counts[c]) for c in range(len(CONTROL_NAMES))], dtype=torch.float32), counts


def balanced_loss(output, batch, weights):
    base = capture_skill_loss(output, batch)
    known = batch["loss_valid"] & batch["inputs"]["step_valid"] & (batch["labels"]["control"] >= 0)
    losses = dict(base["losses"])
    if known.any():
        losses["control"] = F.cross_entropy(output["control_logits"][known], batch["labels"]["control"][known],
                                            weight=weights.to(output["control_logits"].device))
    return {**base, "losses": losses, "loss": sum(losses.values()), "unweighted_control_loss": base["losses"]["control"]}


def fit_one(train, validation, out, config, provenance, weights, counts, *, name, use_memory):
    torch.manual_seed(config["seed"])
    model = CaptureSkillPolicy(config["width"]).to(config["device"])
    initial_model_sha = value_hash(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    majority = max(range(3), key=lambda c: (counts[c], -c))
    evidence = {"requested_device": config["device"], "model_parameter_device": str(next(model.parameters()).device),
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "cuda_device_name": torch.cuda.get_device_name() if config["device"] == "cuda" else None,
        "parameter_count": sum(p.numel() for p in model.parameters()), "use_memory": use_memory}
    initial = original.evaluate(model, validation, config["batch_size"], config["device"], use_memory=use_memory, majority=majority)
    history, steps = [], 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = list(range(len(train))); random.Random(config["seed"] + epoch).shuffle(order)
        order_sha = value_hash([train[i].metadata["segment_id"] for i in order])
        started, epoch_steps, norms, denominators = time.monotonic(), 0, [], Counter()
        for start in range(0, len(order), config["batch_size"]):
            batch = collate_capture_sequences([train[i] for i in order[start:start + config["batch_size"]]], device=config["device"])
            output = model(**batch["inputs"], use_memory=use_memory)
            result = balanced_loss(output, batch, weights)
            if not any(result["counts"].values()):
                raise ValueError("retained training batch unexpectedly has no supervision")
            if not torch.isfinite(result["loss"]):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True); result["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step(); steps += 1; epoch_steps += 1
            norms.append(float(norm)); denominators.update(result["counts"])
            if steps == 1:
                evidence.update(first_input_device=str(batch["inputs"]["actors"].device),
                                first_gradient_device=str(model.control.weight.grad.device), first_gradient_norm=norms[-1])
                original.emit("optimizer_step", name=name, step=steps, loss=float(result["loss"].detach()), **evidence)
        metrics = original.evaluate(model, validation, config["batch_size"], config["device"], use_memory=use_memory, majority=majority)
        expected = math.ceil(len(train) / config["batch_size"])
        if epoch_steps != expected:
            raise ValueError("optimizer budget differs from preregistered full epoch")
        row = {"epoch": epoch, "optimizer_steps": steps, "epoch_optimizer_steps": epoch_steps,
            "training_order_sha256": order_sha, "train_label_denominators": dict(denominators),
            "gradient_norm_min": min(norms), "gradient_norm_max": max(norms), "all_gradients_finite": True,
            "validation": metrics, "seconds": time.monotonic() - started}
        history.append(row)
        original.atomic_json(out / f"{name}_training.json", {"contract": SKILL_CONTRACT, "config": config,
            "completed_epochs": epoch, "optimizer_steps": steps, "device_evidence": evidence, "history": history,
            "control_weights": weights.tolist(), "control_train_counts": dict(counts), "initial_model_sha256": initial_model_sha})
        original.emit("epoch_complete", name=name, **row)
    checkpoint = out / f"{name}_epoch{config['epochs']}.pt"
    original.atomic_torch(checkpoint, {"artifact_kind": "experimental_capture_skill_expert", "contract": SKILL_CONTRACT,
        "model_spec": {"width": config["width"], "use_memory": use_memory},
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "epoch": config["epochs"], "selected_epoch": config["epochs"], "selection_rule": config["checkpoint_selection"],
        "optimizer_steps": steps, "validation": history[-1]["validation"], "dataset_identity": provenance,
        "control_weights": weights.tolist(), "control_train_counts": dict(counts), "config": config,
        "native_opcode_contract": "native_cmd_type", "capture_opcode": 42, "runtime_integrated": False})
    return {"name": name, "selected_epoch": config["epochs"], "selection_rule": config["checkpoint_selection"],
        "optimizer_steps": steps, "initial_model_sha256": initial_model_sha, "device_evidence": evidence,
        "initial_validation": initial, "final_validation": history[-1]["validation"], "history": history,
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Trusted self-generated policy_v1/causal_features.pt only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="Read/cache identity and train-only weights; no model or optimizer")
    args = parser.parse_args(argv)
    if not args.validate_only and (args.out is None or args.out.exists()):
        parser.error("training requires a new --out directory; historical experiments are never overwritten")
    sources = source_hashes()
    train, validation, provenance = load_trusted_cache(args.cache)
    weights, counts = control_weights(train)
    dataset_sha = sequence_hash(train + validation)
    provenance.update(source_code_sha256s=sources, sequence_content_sha256=dataset_sha)
    description = {"config": CONFIG, "train_sequences": len(train), "validation_sequences": len(validation),
        "train_replays": len(provenance["train_replay_sha256s"]), "validation_replays": len(provenance["validation_replay_sha256s"]),
        "control_train_counts": {CONTROL_NAMES[c]: counts[c] for c in range(3)},
        "control_weights": dict(zip(CONTROL_NAMES, weights.tolist())), "expected_steps_per_model": 3 * math.ceil(len(train) / 32),
        "feature_cache_sha256": provenance["feature_cache_sha256"], "segments_sha256": provenance["segments_sha256"]}
    original.emit("cache_validated", **description)
    if args.validate_only:
        return 0
    if not torch.cuda.is_available():
        parser.error("fixed experiment requires CUDA; no CPU fallback")
    torch.set_num_threads(CONFIG["cpu_threads"])
    args.out.mkdir(parents=True, exist_ok=False)
    original.atomic_json(args.out / "experiment.json", {**description, "dataset_identity": provenance,
        "validation_used_for_class_weights": False, "runtime_integrated": False})
    try:
        results = [fit_one(train, validation, args.out, CONFIG, provenance, weights, counts, name=name, use_memory=memory)
                   for name, memory in [("policy", True), ("flat", False)]]
        if results[0]["initial_model_sha256"] != results[1]["initial_model_sha256"]:
            raise ValueError("recurrent/flat initialization differs")
        if [r["training_order_sha256"] for r in results[0]["history"]] != [r["training_order_sha256"] for r in results[1]["history"]]:
            raise ValueError("recurrent/flat training orders differ")
        if results[0]["optimizer_steps"] != results[1]["optimizer_steps"]:
            raise ValueError("recurrent/flat optimizer budgets differ")
        if dataset_sha != sequence_hash(train + validation) or provenance["feature_cache_sha256"] != file_hash(args.cache):
            raise ValueError("cache/features changed during experiment")
        if sources != source_hashes():
            raise ValueError("source code changed during experiment")
        report = {"ok": True, "artifact_kind": "experimental_capture_skill_expert", "contract": SKILL_CONTRACT,
            "config": CONFIG, "dataset_identity": provenance, "results": results,
            "control_train_counts": description["control_train_counts"], "control_weights": description["control_weights"],
            "features_unchanged": True, "same_initialization_and_order_and_budget": True,
            "validation_used_for_class_weights": False, "validation_used_for_checkpoint_selection": False,
            "runtime_integrated": False, "gameplay_improvement_proven": False,
            "limitations": ["Offline teacher-forced imitation; no autonomous rollout or new live game.",
                "Control balancing is the only loss change. One fixed three-epoch trial per model.",
                "Validation uses the unchanged unweighted evaluator; frozen test states are not read.",
                "Capture proposals still require native validation; continue is not an optimal-duration label."]}
        original.atomic_json(args.out / "report.json", report)
        original.emit("experiment_complete", report=str(args.out / "report.json"), checkpoints=[r["checkpoint"] for r in results])
        return 0
    except Exception as exc:
        original.atomic_json(args.out / "failure.json", {"ok": False, "error": repr(exc), "source_code_sha256s": sources})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
