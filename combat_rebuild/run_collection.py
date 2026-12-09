"""Fresh bounded standard-AI batch namespace; old pilot sources stay frozen."""
from pathlib import Path
from . import collect_standard as collector
from . import ai_runtime as runtime

ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261016/standard_batch_001'
runtime.ROOT=ROOT
_sources=collector.source_paths
collector.source_paths=lambda:[*_sources(),Path(__file__).resolve()]

if __name__=='__main__':raise SystemExit(collector.main())
