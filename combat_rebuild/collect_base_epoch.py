"""Fresh full-input standard AI games: shared base and real view epoch fixed."""
from pathlib import Path
from . import collect_standard as collection
from . import ai_runtime as runtime
from .base_runtime import make_ai_backend
from .view_epoch import Capture

runtime.ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261016/standard_base_epoch'
runtime.make_ai_backend=make_ai_backend
collection.JournalCapture=Capture
_sources=collection.source_paths
def sources():
    return _sources()+[Path(__file__),Path(__file__).with_name('base_runtime.py'),Path(__file__).with_name('base_preservation.scar'),Path(__file__).with_name('view_epoch.py')]
collection.source_paths=sources

if __name__=='__main__':raise SystemExit(collection.main())
