"""Late replay flush allowance and preservation of the primary capture failure."""
from contextlib import contextmanager
from pathlib import Path
from . import collect_standard_20261025_v4 as previous
from .terminal_archive_wait_20261025 import install
from .preserve_capture_error_20261025 import guarded_sweep

base=previous.base;runtime=previous.runtime
_open=runtime.open_ai_match
@contextmanager
def open_with_terminal_wait(options):
    with _open(options) as bound:
        install(bound)
        yield bound
runtime.open_ai_match=open_with_terminal_wait

class Capture(base.collection.JournalCapture):pass
Capture.sweep=guarded_sweep(base.collection.JournalCapture.sweep)
base.collection.JournalCapture=Capture
_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([*_sources(),Path(__file__),
    Path(__file__).with_name('terminal_archive_wait_20261025.py'),Path(__file__).with_name('preserve_capture_error_20261025.py')]))

if __name__=='__main__':raise SystemExit(previous.previous.previous.main())
