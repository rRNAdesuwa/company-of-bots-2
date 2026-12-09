"""Cleanup-gated successor for the three diagnosed visibility-read failures."""
import hashlib
import json
from pathlib import Path
import psutil
from .collection_recovery_v20261025_v2 import recovery_permission as previous
from .collection_recovery_v20261025 import available_launches
from .rich_poll_recovery_20261025 import timeout_detail


def recovery_permission(report,episode):
    answer=previous(report,episode)
    if answer['allowed']:return answer
    failure=report.get('failure','')
    if not failure.startswith('ValueError: ') or timeout_detail(ValueError(failure[len('ValueError: '):])) is None:return answer
    p=Path(episode);proof=Path(__file__).parent/'target_2000_20261025/RICH_READ_TIMEOUT_ACTUAL_QA.json'
    records=json.loads(proof.read_bytes())['records'] if proof.exists() else {}
    row=records.get(str(p),{})
    if not row.get('authentic_later_complete_read_proved'):return answer
    if hashlib.sha256((p/'COLLECTION_RESULT.json').read_bytes()).hexdigest()!=row['result_sha256']:return answer
    cleanup=report.get('cleanup') or {};session=report.get('session') or {}
    if not all(cleanup.get(k) is True for k in ('private_native_gone','ports_released','loose_files_restored')) or not session:return answer
    try:
        if abs(psutil.Process(session['pid']).create_time()-session['create_time'])<.01:return answer
    except psutil.NoSuchProcess:pass
    return dict(allowed=True,reason='proved_transient_visibility_read_fresh_successor_only',proof=str(proof))
