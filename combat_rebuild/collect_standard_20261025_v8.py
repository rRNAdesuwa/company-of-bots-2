"""Bounded receipt wait and proven non-dispatch recovery; all input gates retained."""
from pathlib import Path
from . import collect_standard_20261025_v7 as previous
from .view_dispatch_wait_20261025 import install

base=previous.base
base.collection.JournalCapture=install(base.collection.JournalCapture)
_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([*_sources(),Path(__file__),
    Path(__file__).with_name('view_dispatch_wait_20261025.py')]))

if __name__=='__main__':raise SystemExit(previous.previous.foundation.main())
