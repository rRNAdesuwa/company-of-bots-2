"""Fresh collector with bounded recovery of an unavailable FOW read."""
from contextlib import contextmanager
from pathlib import Path
from . import collect_standard_20261025_v3 as previous
from .rich_poll_recovery_20261025 import install

base=previous.previous.base
runtime=previous.previous.runtime
_open=runtime.open_ai_match

@contextmanager
def open_with_read_recovery(options):
    with _open(options) as bound:
        install(bound)
        yield bound

runtime.open_ai_match=open_with_read_recovery
_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([
    *_sources(),Path(__file__),Path(__file__).with_name('rich_poll_recovery_20261025.py')]))

if __name__=='__main__':raise SystemExit(previous.previous.main())
