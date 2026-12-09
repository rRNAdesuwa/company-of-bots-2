"""New games only: one verified reread after a missing completion boundary."""
from contextlib import contextmanager
from pathlib import Path
from . import collect_storage_v20261026 as previous
from .completion_poll_recovery_v20261027 import install

runtime=previous.runtime
original_open=runtime.open_ai_match
@contextmanager
def open_with_completed_boundary_recovery(options):
    with original_open(options) as bound:
        install(bound)
        yield bound
runtime.open_ai_match=open_with_completed_boundary_recovery
original_sources=previous.base.collection.source_paths
previous.base.collection.source_paths=lambda:list(dict.fromkeys([*original_sources(),Path(__file__),
    Path(__file__).with_name('completion_poll_recovery_v20261027.py')]))
if __name__=='__main__':raise SystemExit(previous.main())
