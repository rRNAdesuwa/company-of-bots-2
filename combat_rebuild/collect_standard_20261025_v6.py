"""Preserve strict collection and await asynchronous owned process shutdown."""
from pathlib import Path
from . import collect_standard_20261025_v5 as previous
from . import collect_standard_20261025_v2 as foundation
from .owned_shutdown_wait_20261025 import install

scope=foundation._open.__wrapped__.__globals__
_backend=scope['make_ai_backend']
def backend(output,*args,**kwargs):
    adapter,request,script,receipt=_backend(output,*args,**kwargs)
    install(adapter,output)
    return adapter,request,script,receipt
scope['make_ai_backend']=backend
base=previous.base
_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([*_sources(),Path(__file__),
    Path(__file__).with_name('owned_shutdown_wait_20261025.py'),Path(__file__).with_name('owned_cleanup_reconcile_20261025.py')]))

if __name__=='__main__':raise SystemExit(foundation.main())
