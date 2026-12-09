"""Separate E-volume model records from the existing isolated F game runtime.

No reparse point, mutable profile sharing, native reuse or changes to the old
backend. Native trace readers keep the actual PID-bound F source pathname.
"""
import hashlib
from pathlib import Path
import shutil
from .compact import W,write_json
from fresh_start_20261006_trial.learner.human_input_v68.backend_model_v112 import DATA
from fresh_start_20261006_trial.learner.human_input_v68.private_files import check_private
from fresh_start_20261006_trial.evaluation.human_native_collector_v69 import NativeTraceTail


def native_output_for(model_output):
    model_output=Path(model_output).absolute()
    if not model_output.is_relative_to(W/'combat_rebuild/train_cycle_20261026'):
        raise ValueError('model records outside this authorized training cycle')
    key=hashlib.sha256(str(model_output).casefold().encode('utf8')).hexdigest()[:24]
    target=DATA/'diagnostics/direct_model_runs_20261026'/key
    check_private(target)
    if target.exists():raise ValueError('native runtime for this model attempt already exists; retain and use a new attempt')
    if shutil.disk_usage(DATA).free<50*2**30:raise RuntimeError('private game volume below 50GiB; no data is deleted')
    write_json(model_output/'NATIVE_RUNTIME_LOCATION.json',dict(model_record_root=str(model_output),native_runtime_root=str(target),
        deterministic_attempt_identity=key,native_runtime_reused=False,ordinary_profile_shared=False,
        original_backend_source_unchanged=True,no_reparse_link_created=True))
    return target


def bind_native_tail(capture,native_output):
    source=Path(native_output)/f'native_logs/coh2_player_render_semantic_{capture.pid}.jsonl'
    capture.tail=NativeTraceTail(source,pid=capture.pid)
    write_json(capture.output/'ACTUAL_NATIVE_TRACE_BINDING.json',dict(path=str(source),pid=capture.pid,
        create_time=capture.bound['process_create_time'],model_record_root=str(capture.output),
        original_native_bytes_copied=False,reader='NativeTraceTail',no_synthetic_native_frames=True))
