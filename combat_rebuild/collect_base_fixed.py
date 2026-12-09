"""Standard-v-standard successor with the shared command territory retained."""
from pathlib import Path
from . import collect_standard as collection
from . import ai_runtime as runtime
from .base_runtime import make_ai_backend

runtime.ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261016/standard_base_fixed'
runtime.make_ai_backend=make_ai_backend
_sources=collection.source_paths
def sources():
    return _sources()+[Path(__file__),Path(__file__).with_name('base_runtime.py'),Path(__file__).with_name('base_preservation.scar')]
collection.source_paths=sources

if __name__=='__main__':raise SystemExit(collection.main())
