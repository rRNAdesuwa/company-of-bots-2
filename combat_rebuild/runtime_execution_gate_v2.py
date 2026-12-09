"""Validate the independent once-per-match script and its real-record replay."""
import json
from pathlib import Path
from .compact import sha
from .runtime_execution_gate_v1 import validate as previous_validate


def validate(training, **kwargs):
    result = previous_validate(training, **kwargs)
    root = Path(__file__).parent
    path = root/'BARRACKS_ONCE_QA_20261022.json'
    qa = json.loads(path.read_bytes())
    assert qa['passed'] and qa['historical_sequential_duplicate_orders_blocked'] >= 2
    assert qa['native_insufficient_resources_does_not_consume_limit']
    assert all(sha(root/n) == h for n, h in qa['source_sha256'].items())
    result.update(barracks_once_per_match_qa=dict(path=str(path), sha256=sha(path)),
                  once_limit_live_tested=False, all_model_heads_remain_trainable=True)
    return result
