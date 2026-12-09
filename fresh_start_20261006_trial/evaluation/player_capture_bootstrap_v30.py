"""Private capture continuity with complete Python callable defaults preserved."""
from pathlib import Path
from types import FunctionType, MethodType
import json
import time

from .player_capture_bootstrap_v29 import wrap_loader


def clone_with_globals(original, **updates):
    clone = FunctionType(original.__code__, dict(original.__globals__, **updates),
                         original.__name__, original.__defaults__, original.__closure__)
    clone.__kwdefaults__ = None if original.__kwdefaults__ is None else dict(original.__kwdefaults__)
    clone.__annotations__ = dict(original.__annotations__)
    return clone


def install(adapter, session, create_time, output, history):
    import psutil
    root = Path(output).resolve()
    expected = (root / 'physical_instance/engine/Coh2Battle.exe').resolve()
    if (not root.name.startswith('player_view_v23_') or
            history.ready['baseline_sequence'] != 0 or history.ready['baseline_failures'] != 0):
        raise ValueError('private capture registration required')

    def guard(pid):
        process = psutil.Process(pid)
        if (pid != session.pid or process.create_time() != create_time or
                Path(process.exe()).resolve() != expected):
            raise ValueError('private bootstrap capture identity differs')
        history.check()

    guard(session.pid)
    original = adapter.bootstrap.__func__

    def receipt(value):
        with (root / 'BOOTSTRAP_CAPTURE_CONTINUITY.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(value, separators=(',', ':')) + '\n')
            f.flush()

    wrapped = wrap_loader(original.__globals__['request_scripted_session'], guard, receipt)
    adapter.bootstrap = MethodType(clone_with_globals(original, request_scripted_session=wrapped), adapter)
    return dict(installed_at=time.time(), pid=session.pid, create_time=create_time,
                scope='this exact private adapter instance', registered_baseline=history.ready,
                policy_input_added=False, simulation_command_changed=False)
