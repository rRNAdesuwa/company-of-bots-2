"""Bounded callback-query diagnosis requires real boundary verification."""
import json
from pathlib import Path
from .compact import sha
from .runtime_sampling_gate_v12 import validate as previous_validate


def validate(training, **kwargs):
    result = previous_validate(training, **kwargs)
    root = Path(__file__).parent
    qa = root/"CALLBACK_QUERY_BASIC_QA_20261020.json"
    proof = json.loads(qa.read_bytes())
    assert proof["all_control_callbacks"] == 21
    assert proof["no_ui_frame_created"] and proof["no_unrequested_details_exposed"]
    assert proof["source_sha256"] == sha(root/"callback_query_source_v1.py")
    assert set(proof["invalid_callbacks_rejected"]) == {
        "wrong_owner", "backward_wall_span", "raw_callback_disagrees"}
    result.update(basic_callback_qa=dict(path=str(qa), sha256=sha(qa)),
                  basic_callback_runtime_sha256=sha(root/"query_online_v6.py"),
                  acquisition_latency_requires_actual_measurement=True,
                  new_input_distribution_not_claimed_identical=True)
    return result
