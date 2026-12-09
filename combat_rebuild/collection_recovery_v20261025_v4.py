"""Release only diagnosed terminal-archive failures into fresh successor games."""
import hashlib
import json
from pathlib import Path
import psutil
from .collection_recovery_v20261025_v3 import recovery_permission as previous
from .collection_recovery_v20261025 import available_launches

def recovery_permission(report,episode):
    answer=previous(report,episode)
    if answer['allowed']:return answer
    p=Path(episode);proof=Path(__file__).parent/'target_2000_20261025/TERMINAL_ARCHIVE_ACTUAL_QA.json'
    if not proof.exists():return answer
    row=json.loads(proof.read_bytes())['records'].get(str(p),{})
    if not row.get('first_terminal_verified') or not row.get('late_private_replay_present'):return answer
    if report.get('failure')!=row.get('failure'):return answer
    if hashlib.sha256((p/'COLLECTION_RESULT.json').read_bytes()).hexdigest()!=row['result_sha256']:return answer
    cleanup=report.get('cleanup') or {};session=report.get('session') or {}
    if not all(cleanup.get(k) is True for k in ('private_native_gone','ports_released','loose_files_restored')) or not session:return answer
    try:
        if abs(psutil.Process(session['pid']).create_time()-session['create_time'])<.01:return answer
    except psutil.NoSuchProcess:pass
    return dict(allowed=True,reason='diagnosed_terminal_archive_failure_fresh_successor_only',proof=str(proof),
        failed_record_not_reclassified_as_complete=True)
