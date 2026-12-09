"""New games retain all input checks and wait for the original trace ACK."""
from pathlib import Path
from . import collect_standard_20261025_v8 as previous
from .trace_receipt_wait_20261026 import install
from . import collect_standard_20261025_v2 as foundation
base=previous.base
install(base.collection)
_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([*_sources(),Path(__file__),
    Path(__file__).with_name('trace_receipt_wait_20261026.py')]))
if __name__=='__main__':raise SystemExit(foundation.main())
