"""Allow a fresh successor only for diagnosed lost-buffer failures after cleanup."""
import hashlib
import json
from pathlib import Path
import psutil
from .collection_recovery_v20261025 import recovery_permission as previous
from .collection_recovery_v20261025 import available_launches


def recovery_permission(report, episode):
    answer=previous(report,episode)
    if answer['allowed']:return answer
    if report.get('failure')!='TimeoutError: selection UI unavailable beyond bounded recovery or simulation not advancing':return answer
    p=Path(episode);proof=Path(__file__).parent/'target_2000_20261025/FRAME_WAIT_ACTUAL_QA.json'
    records=json.loads(proof.read_bytes())['records'] if proof.exists() else {}
    row=records.get(str(p),{})
    if not row.get('lost_buffer_cases'):return answer
    if hashlib.sha256((p/'COLLECTION_RESULT.json').read_bytes()).hexdigest()!=row['result_sha256']:return answer
    cleanup=report.get('cleanup') or {};session=report.get('session') or {}
    if not all(cleanup.get(k) is True for k in ('private_native_gone','ports_released','loose_files_restored')) or not session:return answer
    try:
        if abs(psutil.Process(session['pid']).create_time()-session['create_time'])<.01:return answer
    except psutil.NoSuchProcess:pass
    return dict(allowed=True,reason='diagnosed_lost_buffer_fixed_in_v3_fresh_attempt_only',proof=str(proof))
