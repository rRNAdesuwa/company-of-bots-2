"""Verify a closed private V80 raw stream without admitting terminal UI facts."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time

import psutil

PRIVATE_ROOT = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68')
V80_STATUS = 'PRIVATE_HUMAN_MODEL_UI_CANDIDATE_V110'
LEGACY_STATUSES = frozenset(('PRIVATE_BOUND_DISPLAY_CONTROL_CANDIDATE_V74',
                           'PRIVATE_BOUND_DISPLAY_CONTROL_CANDIDATE_V79'))
COUNTERS = ('attempted_records', 'committed_records', 'committed_bytes',
    'last_attempted_sequence', 'last_committed_sequence', 'open_failures',
    'size_failures', 'write_failures', 'short_writes', 'flush_failures',
    'retries', 'terminal_failures', 'last_error')


def require(value, reason):
    if not value:
        raise ValueError('closed native trace: ' + reason)


def private_path(path):
    path = Path(path).absolute()
    root = PRIVATE_ROOT.absolute()
    require(path != root and path.is_relative_to(root), 'path outside private worker namespace')
    for part in (path, *path.parents):
        if part.exists():
            flags = getattr(os.lstat(part), 'st_file_attributes', 0)
            require(not part.is_symlink() and not flags & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0),
                    'private path crosses reparse point')
    return path.resolve()


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def verify_closed_native_trace(output, *, pid, create_time, executable, cleanup,
                               native_candidate_status, formal):
    """Return an evidence receipt only after exact owned native lifetime ended.

    V74/V79 diagnostics may be reported as unsupported legacy; no legacy
    receipt qualifies a formal worker. No normal-UI decoder is called here.
    """
    output = private_path(output)
    require(type(pid) is int and pid > 0 and type(create_time) in (int, float)
            and math.isfinite(create_time) and create_time > 0, 'invalid native lifetime identity')
    executable = private_path(executable)
    require(executable == output/'physical_instance/engine/Coh2Battle.exe', 'native executable outside exact worker')
    require(executable.is_file(), 'private native executable absent')
    require(all(cleanup.get(key) is True for key in ('private_native_gone', 'ports_released', 'loose_files_restored')),
            'owned cleanup has not completed')
    try:
        require(psutil.Process(pid).create_time() != create_time, 'owned native lifetime still alive')
    except psutil.NoSuchProcess:
        pass
    receipt = dict(schema='closed_model_native_trace_integrity_v111', output=str(output),
        pid=pid, create_time=create_time, native_executable=str(executable),
        cleanup=dict(cleanup), native_lifetime_ended=True, checked_at=time.time(),
        candidate_status=native_candidate_status, terminal_frames_not_admitted_as_active_input=True)
    if native_candidate_status in LEGACY_STATUSES:
        require(formal is False, 'formal worker requires V80 stream proof')
        return dict(receipt, status='legacy_integrity_status_unsupported', verified=False, formal_eligible=False)
    require(native_candidate_status == V80_STATUS, 'unsupported native integrity contract')
    candidate=Path(__file__).resolve().parents[1]/'native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json'
    native,ready_sha=read_json(candidate)
    require(ready_sha=='ea467b5d03f64424aa3d619ae7951e1c36c1feef0e911688ddca3600d5815a7b','model native contract SHA differs')
    require(all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in native['source_pins'].items()),'model native source changed')
    log_root = private_path(output/'native_logs')
    marker = private_path(log_root/'TRACE_IO_FAILURE_V80.json')
    require(not marker.exists(), 'native writer failure marker present')
    status_path = private_path(log_root/'TRACE_IO_STATUS_V80.json')
    status, status_sha = read_json(status_path)
    require(status.get('schema') == 'reliable_native_trace_io_v80'
            and type(status.get('pid')) is int and status['pid'] == pid,
            'IO status PID/schema mismatch')
    require(status.get('poisoned') is False and status.get('terminal_failures') == 0,
            'native writer ended with poisoned/failure state')
    require(all(type(status.get(key)) is int and status[key] >= 0 for key in COUNTERS), 'invalid IO counters')
    count = status['committed_records']
    require(count > 0 and status['attempted_records'] == count
            and status['last_attempted_sequence'] == count and status['last_committed_sequence'] == count,
            'IO record/sequence counts differ')
    semantic_path = private_path(log_root/'RENDER_SEMANTIC_STATUS_V74.json')
    semantic, semantic_sha = read_json(semantic_path)
    require(semantic.get('schema') == 'native_semantic_display_observer_v74'
            and semantic.get('stopped') is True and type(semantic.get('snapshots')) is int
            and semantic['snapshots'] == count, 'native observer did not stop with matching committed count')
    trace = private_path(log_root/f'coh2_player_render_semantic_{pid}.jsonl')
    digest = hashlib.sha256(); records = total = 0; first_at = last_at = None
    with trace.open('rb') as stream:
        before = os.fstat(stream.fileno())
        for raw in stream:
            require(raw.endswith(b'\n'), 'incomplete final JSONL record')
            require(bool(raw.strip()), 'empty JSONL record')
            frame = json.loads(raw)
            require(isinstance(frame, dict) and frame.get('schema') == 'native_display_tree_semantic_v88_candidate',
                    'raw frame schema mismatch')
            require(type(frame.get('pid')) is int and frame['pid'] == pid, 'raw frame PID mismatch')
            require(type(frame.get('sequence')) is int and frame['sequence'] == records + 1,
                    'raw frame sequence missing/repeated')
            filetime = frame.get('filetime')
            require(type(filetime) is int and filetime > 0, 'raw frame FILETIME invalid')
            if first_at is None:
                first_at = filetime
            last_at = filetime
            records += 1; total += len(raw); digest.update(raw)
        after = os.fstat(stream.fileno())
    identity = lambda s: (s.st_size, s.st_mtime_ns, s.st_ino)
    require(identity(before) == identity(after) and total == after.st_size, 'trace changed during closed verification')
    require(records == count, 'JSONL record count differs from committed records')
    require(total == status['committed_bytes'], 'JSONL byte count differs from committed bytes')
    require(not marker.exists(), 'native writer failure marker appeared during verification')
    require(read_json(status_path)[1] == status_sha and read_json(semantic_path)[1] == semantic_sha,
            'native stopped status changed during verification')
    return dict(receipt, status='verified_complete_closed_raw_stream', verified=True, formal_eligible=bool(formal),
        path=str(trace), sha256=digest.hexdigest(), trace_path=str(trace), trace_sha256=digest.hexdigest(), records=records, bytes=total,
        first_sequence=1, last_sequence=records, first_filetime=first_at, last_filetime=last_at,
        io_status_path=str(status_path), io_status_sha256=status_sha, io_status=status,
        semantic_status_path=str(semantic_path), semantic_status_sha256=semantic_sha,
        native_capture_exceptions=semantic.get('exceptions'), missing_or_incomplete_records=0)
