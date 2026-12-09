"""Continuous compressed Standard-AI demonstrations with shared archives."""
from pathlib import Path
from . import collect_standard_20261023 as previous
from . import ai_runtime as runtime
from .shared_archive_backend_v1 import make_ai_backend
from .shared_archive_staging_v1 import MANIFEST

runtime.ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261023/standard_continuous_002'
runtime.make_ai_backend=make_ai_backend
_sources=previous.previous.collection.source_paths
previous.previous.collection.source_paths=lambda:[*_sources(),Path(__file__).resolve(),
    Path(__file__).with_name('shared_archive_staging_v1.py'),Path(__file__).with_name('shared_archive_backend_v1.py'),MANIFEST]

if __name__=='__main__':raise SystemExit(previous.main())
