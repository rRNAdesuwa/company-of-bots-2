"""Fresh Standard-versus-Standard AI demonstrations; no model or script tactics."""
from pathlib import Path
from . import collect_base_epoch as previous
from . import ai_runtime as runtime

runtime.ROOT = runtime.DATA/'diagnostics/combat_rebuild_20261022/standard_continuous_001'
_sources = previous.collection.source_paths
previous.collection.source_paths = lambda: [*_sources(), Path(__file__).resolve()]

if __name__ == '__main__':
    raise SystemExit(previous.collection.main())
