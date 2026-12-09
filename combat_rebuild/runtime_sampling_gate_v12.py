"""Require evidence for the exact sampled policy before a bounded diagnosis."""
import json
from pathlib import Path
from .compact import sha


def validate(training, *, temperature=None, actor_temperature=None, seed=None, query_temperature=1., query_seed=20261020):
    root = Path(training)
    result = json.loads((root / "RESULT.json").read_bytes())
    audit_path = root / "MENU_POLICY_AUDIT.json"
    audit = json.loads(audit_path.read_bytes())
    assert result["completed"] and result["checkpoint"]["reloaded_exact"]
    assert audit["completed"] and audit["bounded_diagnostic_only"]
    assert audit["query_sampling_candidate"]
    assert audit["query_handler_version"] == 3
    assert audit["query_temperature"] == query_temperature
    assert audit["query_sampling_seed"] == query_seed
    assert audit["auditor_sha256"] == sha(Path(__file__).with_name("audit_menu_sampling_v11.py"))
    assert audit["predictor_sha256"] == sha(Path(__file__).with_name("learning_query_v4.py"))
    assert audit["capture_binding_sha256"] == sha(Path(__file__).with_name("actions_public_capture_v2.py"))
    assert audit["availability_sha256"] == sha(Path(__file__).with_name("queried_option_availability_v1.py"))
    assert audit["encoder_sha256"] == sha(Path(__file__).with_name("policy_information_v5.py"))
    assert not audit["combat_ability_proved"]
    assert audit["checkpoint_sha256"] == result["checkpoint"]["sha256"]
    assert sha(result["checkpoint"]["path"]) == audit["checkpoint_sha256"]
    assert audit["independent_query_model"]
    assert not audit["teacher_actor_or_action_in_inference"]
    metrics = audit["actual_sampling_policy_metrics"]
    assert metrics["unique_frames"] == 830 and metrics["rows"] == 4682
    assert metrics["sequential_memory"] and not metrics["expected_action_in_inference"]
    opcodes = metrics["predicted_opcodes_per_frame"]
    families = {"production": (3,), "construction": (79,), "research": (15, 45),
                "skills": (13, 48), "attack": (43, 47)}
    for family, ops in families.items():
        count = sum(opcodes.get(str(op), 0) for op in ops)
        assert count > 0 and count == audit["emitted_action_families"][family], family
    assert metrics["query_counts"].get("skills", 0) > 0
    assert metrics["query_counts"].get("technology", 0) > 0
    for name in ("opcode.weight", "argument_query.weight", "target_query.weight",
                 "ground.0.weight", "direction.weight"):
        proof = result["parameters"]["combat"][name]
        assert proof["requires_grad"] and proof["changed"] and proof["nonzero_gradient_steps"] > 0, name
    for key, requested in (("temperature", temperature), ("actor_temperature", actor_temperature),
                           ("sampling_seed", seed)):
        if requested is not None:
            assert requested == audit[key], "runtime differs from audited configuration: " + key
    return {"path": str(audit_path), "sha256": sha(audit_path),
            "checkpoint_sha256": audit["checkpoint_sha256"],
            "temperature": audit["temperature"], "actor_temperature": audit["actor_temperature"],
            "sampling_seed": audit["sampling_seed"],
            "emitted_action_families": audit["emitted_action_families"],
            "query_temperature": audit["query_temperature"],"query_sampling_seed": audit["query_sampling_seed"],
            "combat_ability_proved": False}
