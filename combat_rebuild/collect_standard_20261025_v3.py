"""Independent collector successor; retain strict original bracket semantics."""
from pathlib import Path
from . import collect_standard_20261025_v2 as previous
from .frame_wait_v20261025 import frame


class Capture(previous.base.collection.JournalCapture):
    pass


Capture.frame = frame
previous.base.collection.JournalCapture = Capture
_sources = previous.base.collection.source_paths
previous.base.collection.source_paths = lambda: list(dict.fromkeys([
    *_sources(), Path(__file__), Path(__file__).with_name('frame_wait_v20261025.py')]))

if __name__ == '__main__':
    raise SystemExit(previous.main())
