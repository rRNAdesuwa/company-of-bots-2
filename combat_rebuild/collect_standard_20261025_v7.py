"""Strict Standard AI collection without per-game copying of research outputs."""
from pathlib import Path
from . import collect_standard_20261025_v6 as previous
from .shared_archive_backend_v3 import make_ai_backend

# Keep the owned-shutdown wrapper; change its new-private-instance backend only.
previous._backend=make_ai_backend
base=previous.base
_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([*_sources(),Path(__file__),
    Path(__file__).with_name('runtime_files_20261025.py'),Path(__file__).with_name('shared_archive_staging_v3.py'),
    Path(__file__).with_name('shared_archive_backend_v3.py')]))

if __name__=='__main__':raise SystemExit(previous.foundation.main())
