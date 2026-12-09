"""Tiny CPU-only regressions for the isolated balanced-pilot runner."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location("balanced_pilot", Path(__file__).with_name("train_capture_balanced_pilot.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def sequence(split="train", sid="a", controls=(0, 0, 1, 2)):
    frames = []
    for index, control in enumerate(controls):
        frames.append({"actors": np.ones((2, 66), np.float32) * .1,
            "points": np.ones((2, 66), np.float32) * .2,
            "point_eligible": np.array([True, True]), "context": np.zeros(76, np.float32),
            "reset": index == 0, "loss_valid": True,
            "labels": {"actor": 0 if index == 0 else -1, "point": 1 if index == 0 else -1, "control": control},
            "actor_ids": [1, 2], "point_ids": [3, 4], "decision_tick": 10 + index,
            "phase": "capture_selection" if index == 0 else "maintenance", "active_actor_id": None,
            "active_target_id": None})
    return runner.CaptureSequence(frames, {"split": split, "segment_id": sid, "replay_sha256": sid * 64})


def test_weights_use_only_known_valid_train_labels_and_reject_missing_class():
    train = sequence(controls=(0, 0, 0, 0, 1, 2, -1, 2))
    train.frames[-1]["loss_valid"] = False
    weights, counts = runner.control_weights([train])
    assert counts == {0: 4, 1: 1, 2: 1}
    torch.testing.assert_close(weights, torch.tensor([.5, 2., 2.]))
    with pytest.raises(ValueError, match="training split only"):
        runner.control_weights([train, sequence("validation", "b")])
    with pytest.raises(ValueError, match="positive training support"):
        runner.control_weights([sequence(controls=(0, 0, 1))])


def test_only_control_loss_changes_and_inputs_remain_identical():
    torch.manual_seed(5)
    seq = sequence(controls=(0, 0, 0, 0, 1, 2))
    before = runner.sequence_hash([seq])
    batch = runner.collate_capture_sequences([seq])
    input_before = runner.value_hash(batch["inputs"])
    output = runner.CaptureSkillPolicy(16)(**batch["inputs"])
    base = runner.capture_skill_loss(output, batch)
    weights, _ = runner.control_weights([seq])
    weighted = runner.balanced_loss(output, batch, weights)
    known = batch["loss_valid"] & batch["inputs"]["step_valid"] & (batch["labels"]["control"] >= 0)
    expected = F.cross_entropy(output["control_logits"][known], batch["labels"]["control"][known], weight=weights)
    torch.testing.assert_close(weighted["losses"]["control"], expected)
    for name in ("joint_action", "actor_partial", "point_partial"):
        assert weighted["losses"][name] is base["losses"][name] or torch.equal(weighted["losses"][name], base["losses"][name])
    torch.testing.assert_close(weighted["loss"] - base["loss"], expected - base["losses"]["control"])
    weighted["loss"].backward()
    assert before == runner.sequence_hash([seq]) and input_before == runner.value_hash(batch["inputs"])
    batch["loss_valid"].zero_()
    masked = runner.balanced_loss(output, batch, weights)
    assert masked["loss"].item() == 0 and masked["counts"]["control"] == 0


def test_original_replay_split_mismatch_is_rejected():
    row = {"schema": runner.original.SKILL_CONTRACT.replace("causal_pointer_gru_experiment", "skill_segment"),
           "segment_id": "a", "replay_sha256": "a" * 64, "split": "train"}
    row["schema"] = "coh2_capture_skill_segment_v1"
    manifest = {"splits": {"train": [0], "validation": [1]}, "episodes": [
        {"index": 0, "split": "train", "replay_sha256": "a" * 64},
        {"index": 1, "split": "validation", "replay_sha256": "b" * 64}]}
    assert runner.check_index_contracts([row], manifest)["a"] == row
    row["split"] = "validation"
    with pytest.raises(ValueError, match="original replay split"):
        runner.check_index_contracts([row], manifest)


def test_tiny_cpu_models_have_same_initialization_order_budget_and_final_selection(tmp_path):
    torch.set_num_threads(1)
    train = [sequence(sid="a"), sequence(sid="b")]
    val = [sequence("validation", "c")]
    weights, counts = runner.control_weights(train)
    config = {**runner.CONFIG, "device": "cpu", "width": 16, "batch_size": 1}
    before = runner.sequence_hash(train + val)
    recurrent = runner.fit_one(train, val, tmp_path, config, {}, weights, counts, name="policy", use_memory=True)
    flat = runner.fit_one(train, val, tmp_path, config, {}, weights, counts, name="flat", use_memory=False)
    assert recurrent["optimizer_steps"] == flat["optimizer_steps"] == 6
    assert recurrent["selected_epoch"] == flat["selected_epoch"] == 3
    assert recurrent["initial_model_sha256"] == flat["initial_model_sha256"]
    assert [r["training_order_sha256"] for r in recurrent["history"]] == [r["training_order_sha256"] for r in flat["history"]]
    assert before == runner.sequence_hash(train + val)
    for result in (recurrent, flat):
        saved = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
        assert saved["epoch"] == 3 and saved["selection_rule"] == runner.CONFIG["checkpoint_selection"]
        assert saved["artifact_kind"] == "experimental_capture_skill_expert"
        assert saved["model_spec"]["width"] == 16 and saved["model_state_dict"]
        assert runner.file_hash(result["checkpoint"]) == result["checkpoint_sha256"]
        assert result["device_evidence"]["first_gradient_device"] == "cpu"

