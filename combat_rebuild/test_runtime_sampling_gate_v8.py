import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from .compact import sha
from .runtime_sampling_gate_v8 import validate


class SamplingGate(unittest.TestCase):
    def test_configuration_and_semantic_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cp = root / "weights.bin"
            cp.write_bytes(b"synthetic gate fixture, not a checkpoint")
            heads = ("opcode.weight", "argument_query.weight", "target_query.weight",
                     "ground.0.weight", "direction.weight")
            result = dict(completed=True, checkpoint=dict(path=str(cp), sha256=sha(cp), reloaded_exact=True),
                          parameters=dict(combat={k: dict(requires_grad=True, changed=True,
                              nonzero_gradient_steps=1) for k in heads}))
            audit = dict(completed=True, bounded_diagnostic_only=True, combat_ability_proved=False,
                         independent_query_model=True, teacher_actor_or_action_in_inference=False,
                         checkpoint_sha256=sha(cp), temperature=.6, actor_temperature=.8,
                         sampling_seed=20261020, auditor_sha256=sha(Path(__file__).with_name("audit_runtime_sampling_v7.py")),
                         emitted_action_families={k: 1 for k in ("production", "construction", "research", "skills", "attack")},
                         actual_sampling_policy_metrics=dict(unique_frames=830, rows=4682, sequential_memory=True,
                             expected_action_in_inference=False, query_counts=dict(skills=1, technology=1),
                             predicted_opcodes_per_frame={"3": 1, "79": 1, "45": 1, "48": 1, "47": 1}))
            (root / "RESULT.json").write_text(json.dumps(result))
            path = root / "RUNTIME_POLICY_AUDIT.json"
            path.write_text(json.dumps(audit))
            self.assertFalse(validate(root, temperature=.6, actor_temperature=.8, seed=20261020)["combat_ability_proved"])
            with self.assertRaises(AssertionError):
                validate(root, temperature=1.)
            with self.assertRaises(AssertionError):
                validate(root, seed=42)
            wrong = deepcopy(audit)
            wrong["actual_sampling_policy_metrics"]["predicted_opcodes_per_frame"] = {
                "3": 1, "79": 1, "45": 1, "48": 1, "52": 1}
            path.write_text(json.dumps(wrong))
            with self.assertRaises(AssertionError):
                validate(root)  # UNLOAD never qualifies as attack.
            path.write_text(json.dumps(audit))
            cp.write_bytes(b"replaced weights")
            with self.assertRaises(AssertionError):
                validate(root)


if __name__ == "__main__":
    unittest.main()
