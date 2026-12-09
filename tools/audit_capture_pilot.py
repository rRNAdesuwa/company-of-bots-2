"""Independently audit trusted local capture-pilot artifacts on CPU; never train.

The feature cache is explicitly a self-generated local torch pickle. Do not use
this utility with downloaded/untrusted caches. Raw state files are not reread.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

WS = Path(__file__).absolute().parents[1]
REPO = WS / "moved/C/Users/rRNA/Documents/ChatGPT/Promoter"
sys.path.insert(0, str(REPO / "src"))
import numpy as np
import torch
from promoter_coh2.skill_policy import (SKILL_CONTRACT, CONTROL_NAMES, CaptureSkillPolicy,
                                      collate_capture_sequences)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# This loader was independently reviewed for cache/index/manifest identity and
# original replay split validation; metric counting and baselines below are new.
loader = load_module("capture_audit_loader", WS / "tools/train_capture_balanced_pilot.py")
original = load_module("capture_audit_reference_evaluator", REPO / "tools/train_skill_policy.py")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def control_summary(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    classes, scores = {}, []
    for i, name in enumerate(CONTROL_NAMES):
        support, predicted, correct = int(matrix[i].sum()), int(matrix[:, i].sum()), int(matrix[i, i])
        precision, recall = correct / predicted if predicted else 0., correct / support if support else 0.
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        classes[name] = dict(support=support, precision=precision, recall=recall, f1=f1)
        if support:
            scores.append(f1)
    return dict(accuracy=float(np.trace(matrix) / max(1, matrix.sum())),
                macro_f1_present_classes=sum(scores) / len(scores) if scores else None,
                confusion=matrix.tolist(), support=int(matrix.sum()), per_class=classes)


def ratio(correct, support):
    return dict(correct=correct, support=support, accuracy=correct / support if support else None)


def split_summary(sequences):
    controls, phases, action = Counter(), Counter(), Counter()
    for sequence in sequences:
        for frame in sequence.frames:
            phases[frame["phase"]] += 1
            if not frame["loss_valid"]:
                continue
            labels = frame["labels"]
            if labels["control"] >= 0:
                controls[CONTROL_NAMES[labels["control"]]] += 1
            has_pair = len(frame["actors"]) > 0 and bool(frame["point_eligible"].any())
            action["actor"] += int(has_pair and labels["actor"] >= 0)
            action["point"] += int(has_pair and labels["point"] >= 0)
            action["joint_action"] += int(has_pair and labels["actor"] >= 0 and labels["point"] >= 0)
    replays = sorted({s.metadata["replay_sha256"] for s in sequences})
    return dict(sequences=len(sequences), replays=len(replays), replay_sha256s=replays,
                phases=dict(phases), control_support=dict(controls), action_support=dict(action))


def candidate_statistics(sequences):
    hist = {k: Counter() for k in ("actors", "visible_points", "eligible_points", "eligible_pairs")}
    supervised_hist = {k: Counter() for k in hist}
    supports, uniform, closest, ties_credit, geometry_support = Counter(), Counter(), Counter(), Counter(), Counter()
    selected, supervised, ties, missing_geometry = 0, 0, 0, 0
    distances, labelled_distances = [], []
    for sequence in sequences:
        for frame in sequence.frames:
            if frame["phase"] != "capture_selection":
                continue
            selected += 1
            actors, points = np.asarray(frame["actors"]), np.asarray(frame["points"])
            eligible = np.flatnonzero(frame["point_eligible"])
            na, np_ = len(actors), len(eligible)
            counts = dict(actors=na, visible_points=len(points), eligible_points=np_, eligible_pairs=na*np_)
            for key, count in counts.items():
                hist[key][count] += 1
            labels = frame["labels"]
            if not frame["loss_valid"] or not na or not np_:
                continue
            a, p = labels["actor"], labels["point"]
            known = dict(actor=a >= 0, point=p >= 0, joint_action=a >= 0 and p >= 0)
            if not any(known.values()):
                continue
            supervised += 1
            for key, count in counts.items():
                supervised_hist[key][count] += 1
            expected = dict(actor=1/na, point=1/np_, joint_action=1/(na*np_))
            for key in known:
                if known[key]:
                    supports[key] += 1
                    uniform[key] += expected[key]
            # Position known masks follow 27 features + 5 relations + past-goal.
            if not (actors[:, 33:35].all() and points[eligible, 33:35].all()):
                missing_geometry += 1
                continue
            delta = actors[:, None, :2].astype(np.float64) - points[None, eligible, :2].astype(np.float64)
            squared = (delta * delta).sum(-1)
            ai, epi = np.unravel_index(squared.argmin(), squared.shape)
            pi = int(eligible[epi])
            minima = np.argwhere(np.isclose(squared, squared.min(), rtol=0, atol=1e-12))
            ties += int(len(minima) > 1)
            distances.append(float(np.sqrt(squared.min())))
            if a >= 0 and p >= 0:
                labelled_distances.append(float(np.linalg.norm(actors[a, :2].astype(np.float64) - points[p, :2])))
            matched = dict(actor=ai == a, point=pi == p, joint_action=ai == a and pi == p)
            tie_matched = dict(actor=float((minima[:, 0] == a).mean()),
                point=float((eligible[minima[:, 1]] == p).mean()),
                joint_action=float(((minima[:, 0] == a) & (eligible[minima[:, 1]] == p)).mean()))
            for key in known:
                if known[key]:
                    geometry_support[key] += 1
                    closest[key] += int(matched[key])
                    ties_credit[key] += tie_matched[key]
    def describe(histograms, total):
        return {k: dict(histogram={str(n): c for n, c in sorted(v.items())},
                        single_candidate_count=v[1], single_candidate_fraction=v[1]/total if total else None,
                        mean=sum(n*c for n,c in v.items())/total if total else None) for k,v in histograms.items()}
    def expected_result(values, denominator):
        return {k: dict(expected_correct=values[k], support=denominator[k],
                       expected_accuracy=values[k]/denominator[k] if denominator[k] else None) for k in ("actor", "point", "joint_action")}
    return dict(selection_frames=selected, supervised_selection_frames=supervised,
                all_selection=describe(hist, selected), supervised_selection=describe(supervised_hist, supervised),
                uniform_eligible_pair_baseline=expected_result(uniform, supports),
                nearest_eligible_pair_baseline={k:ratio(closest[k], geometry_support[k]) for k in ("actor","point","joint_action")},
                nearest_tie_uniform_expected=expected_result(ties_credit, geometry_support),
                nearest_tie_frames=ties, missing_geometry_frames=missing_geometry,
                distance_units="normalized x,z feature coordinates; fixed [-512,512] envelope, not path distance",
                mean_nearest_distance=float(np.mean(distances)) if distances else None,
                mean_demonstrated_pair_distance=float(np.mean(labelled_distances)) if labelled_distances else None,
                baseline_scope="Offline diagnostics only. Nearest pair uses current candidate positions, never labels for selection; deterministic row-major tie break. Not integrated in game.")


@torch.no_grad()
def independent_counts(model, sequences, batch_size, use_memory):
    model.eval()
    control = np.zeros((3,3), np.int64)
    correct, support = Counter(), Counter()
    buckets = {key:{"correct":Counter(),"support":Counter()} for key in ("one_eligible_point", "multiple_eligible_points")}
    for start in range(0, len(sequences), batch_size):
        selected = sequences[start:start+batch_size]
        batch = collate_capture_sequences(selected, device="cpu")
        output = model(**batch["inputs"], use_memory=use_memory)
        pairs = output["pair_logits"].cpu().numpy()
        pred_control = output["control_logits"].argmax(-1).cpu().numpy()
        eligible = output["pair_eligible"].cpu().numpy()
        for bi, sequence in enumerate(selected):
            for ti, frame in enumerate(sequence.frames):
                if not frame["loss_valid"]:
                    continue
                labels = frame["labels"]
                if labels["control"] >= 0:
                    control[labels["control"], pred_control[bi,ti]] += 1
                if not eligible[bi,ti].any():
                    continue
                flat = int(pairs[bi,ti].argmax())
                ai, pi = divmod(flat, pairs.shape[-1])
                a, p = labels["actor"], labels["point"]
                masks = dict(actor=a>=0, point=p>=0, joint_action=a>=0 and p>=0)
                matches = dict(actor=ai==a, point=pi==p, joint_action=ai==a and pi==p)
                bucket = buckets["one_eligible_point" if sum(frame["point_eligible"]) == 1 else "multiple_eligible_points"]
                for key, known in masks.items():
                    if known:
                        support[key] += 1; correct[key] += int(matches[key])
                        if frame["phase"] == "capture_selection":
                            bucket["support"][key] += 1; bucket["correct"][key] += int(matches[key])
    return dict(control=control_summary(control),
                capture_selection={k:ratio(correct[k],support[k]) for k in ("actor","point","joint_action")},
                candidate_strata={name:{k:ratio(v["correct"][k],v["support"][k]) for k in ("actor","point","joint_action")} for name,v in buckets.items()})


def compare(expected, actual, *, path="", atol=1e-5, rtol=1e-5):
    errors = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            return [dict(path=path, reason="mapping keys differ")]
        for key in expected:
            errors.extend(compare(expected[key], actual[key], path=path+"/"+key, atol=atol, rtol=rtol))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return [dict(path=path, reason="sequence length differs")]
        for i,(left,right) in enumerate(zip(expected,actual)):
            errors.extend(compare(left,right,path=path+"/"+str(i),atol=atol,rtol=rtol))
    elif isinstance(expected, float) and isinstance(actual,(float,int)):
        if not math.isclose(expected, actual, abs_tol=atol, rel_tol=rtol):
            errors.append(dict(path=path, expected=expected, actual=actual))
    elif expected != actual:
        errors.append(dict(path=path, expected=expected, actual=actual))
    return errors


def audit(cache, run, *, loaded=None):
    started = time.monotonic()
    report_path = run / "report.json"
    report_sha = sha(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("ok") is not True or report.get("contract") != SKILL_CONTRACT:
        raise ValueError("only completed matching-contract reports may be audited")
    train, validation, provenance = loaded if loaded is not None else loader.load_trusted_cache(cache)
    counts = split_summary(train)["control_support"]
    majority = max(range(3), key=lambda i:(counts.get(CONTROL_NAMES[i],0),-i))
    results, all_errors = [], []
    for result in report["results"]:
        checkpoint = Path(result["checkpoint"])
        if checkpoint.resolve().parent != run.resolve():
            raise ValueError("checkpoint is outside the audited run directory")
        digest = sha(checkpoint)
        if digest != result["checkpoint_sha256"]:
            raise ValueError("checkpoint SHA256 does not match report")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("contract") != SKILL_CONTRACT:
            raise ValueError("checkpoint contract mismatch")
        identity = saved["dataset_identity"]
        if "original_dataset_identity" in identity:
            if identity["feature_cache_sha256"] != provenance["feature_cache_sha256"]:
                raise ValueError("balanced checkpoint feature-cache hash differs")
            identity = identity["original_dataset_identity"]
        if identity != provenance["original_dataset_identity"]:
            raise ValueError("checkpoint and feature cache dataset identities differ")
        spec = saved["model_spec"]
        model = CaptureSkillPolicy(spec["width"])
        model.load_state_dict(saved["model_state_dict"], strict=True)
        batch_size = report.get("arguments", report.get("config", {})).get("batch_size", 32)
        reevaluated = original.evaluate(model, validation, batch_size, "cpu", use_memory=spec["use_memory"], majority=majority)
        independently_counted = independent_counts(model, validation, batch_size, spec["use_memory"])
        expected = result.get("best_validation",result.get("final_validation"))
        errors = compare(expected,reevaluated,path="report") + compare(saved["validation"],reevaluated,path="checkpoint")
        errors += compare(reevaluated["control"], independently_counted["control"], path="independent/control")
        errors += compare(reevaluated["capture_selection"], independently_counted["capture_selection"], path="independent/actions")
        if sha(checkpoint) != digest:
            raise ValueError("checkpoint changed during audit")
        results.append(dict(name=result["name"], checkpoint=str(checkpoint), checkpoint_sha256=digest,
            report_checkpoint_hash_matches=True, model_spec=spec,
            selected_epoch=saved.get("best_epoch",saved.get("selected_epoch")), optimizer_steps=saved["optimizer_steps"],
            evaluation_device="cpu", reevaluated=reevaluated, independently_counted=independently_counted,
            matches_saved_metrics=not errors, comparison_errors=errors))
        all_errors.extend(dict(model=result["name"], **error) for error in errors)
    if sha(report_path) != report_sha or sha(cache) != provenance["feature_cache_sha256"]:
        raise ValueError("source report/cache changed during audit")
    return dict(schema="coh2-capture-pilot-independent-audit-v1", ok=not all_errors,
        run=str(run), report_sha256=report_sha, feature_cache=str(cache), feature_cache_sha256=provenance["feature_cache_sha256"],
        dataset_identity_sha256=sha(Path(cache).parent/"dataset_identity.json"),
        segments_sha256=provenance["segments_sha256"], original_manifest_sha256=provenance["original_manifest_sha256"],
        original_replay_splits_verified=True, test_states_read=False, raw_states_reread=False,
        train=split_summary(train), validation=split_summary(validation),
        validation_candidates=candidate_statistics(validation), results=results, errors=all_errors,
        tolerances=dict(floating_absolute=1e-5,floating_relative=1e-5,integer_counts="exact"),
        limitations=["Validation is demonstration imitation, not autonomous closed-loop skill.",
            "Maintenance receives demonstrated past goals (teacher forcing).",
            "Continue/interrupted are demonstrated intent labels, not optimal timing or confirmed engine cancellation.",
            "Complete is observed ownership, not proof that this actor caused capture.",
            "Candidates have observational gates; native capability/pathing remain unverified.",
            "All report variants retained; no model is selected by this audit."],
        source_hashes={str(p):sha(p) for p in (Path(__file__),WS/"tools/train_capture_balanced_pilot.py",REPO/"src/promoter_coh2/skill_policy.py",REPO/"tools/train_skill_policy.py")},
        elapsed_seconds=time.monotonic()-started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--additional-run", type=Path)
    parser.add_argument("--additional-out", type=Path)
    args = parser.parse_args(argv)
    if bool(args.additional_run) != bool(args.additional_out):
        parser.error("additional run and output must be supplied together")
    jobs = [(args.run,args.out)] + ([(args.additional_run,args.additional_out)] if args.additional_run else [])
    if any(out.exists() for _,out in jobs) or len({out.resolve() for _,out in jobs}) != len(jobs):
        parser.error("audit output exists; preserve original evidence")
    torch.set_num_threads(2)
    loaded = loader.load_trusted_cache(args.cache)
    all_ok = True
    for run,out in jobs:
        report = audit(args.cache, run, loaded=loaded)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x",encoding="utf-8") as stream:
            stream.write(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        print(json.dumps(dict(ok=report["ok"],out=str(out),train_replays=report["train"]["replays"],validation_replays=report["validation"]["replays"],elapsed_seconds=report["elapsed_seconds"])),flush=True)
        all_ok &= report["ok"]
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
