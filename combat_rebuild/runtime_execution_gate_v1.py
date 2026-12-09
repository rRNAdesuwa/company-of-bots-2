"""Separate audit for optional execution assistance; no training qualification."""
import json
from pathlib import Path
from .compact import sha
from .runtime_sampling_gate_v13 import validate as base_validate


def validate(training, **kwargs):
    result = base_validate(training, **kwargs)
    root = Path(__file__).parent
    path = root/'CONSTRUCTION_SCRIPT_OFFLINE_QA_20261022.json'
    qa = json.loads(path.read_bytes())
    assert qa['model_checkpoint']['sha256'] == result['checkpoint_sha256']
    assert len(qa['real_inputs']) == 10 and qa['no_job_policy_identical'] and qa['retreat_mask_preserved']
    assert all(sha(root/n) == h for n,h in qa['source_sha256'].items())
    result.update(execution_script_qa=dict(path=str(path),sha256=sha(path)),
        active_task_mask_changes_policy=True, base_sampling_audit_is_not_assisted_policy_validation=True,
        live_script_effects_require_actual_verification=True)
    return result
