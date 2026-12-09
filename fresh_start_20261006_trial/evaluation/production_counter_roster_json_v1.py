"""Exact roster protocol collections expressed as JSON lists; no native IO.

The original SessionObserverEvidence has three tuple fields. Only those three
specified fields are converted; root JSON type/depth/finite/byte guards remain
unchanged. Original roster bytes/SHA/FileInfo and all scalar fields are retained
by the caller independently of this representation.
"""
from dataclasses import asdict
from .production_counter_root_serialization_v1 import _validate_json
from .production_cost_diagnostic_receipt_v4 import require

def observer_evidence_json(evidence):
    from promoter_coh2.session_observer import SessionObserverEvidence
    require(type(evidence) is SessionObserverEvidence, 'original parsed SessionObserverEvidence required')
    for name in ('initial_tickers','tickers','players'):
        value=getattr(evidence,name)
        require(type(value) is tuple and len(value)<=8, 'original roster collection type and eight-slot bound')
    value=asdict(evidence)
    for name in ('initial_tickers','tickers','players'):
        value[name]=list(value[name])
    _validate_json(value)
    return value
