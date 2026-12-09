"""Fresh successors only for two inspected, never-launched staging workers."""
from pathlib import Path
from .collection_recovery_v20261025_v5 import recovery_permission as previous
from .collection_recovery_v20261025 import available_launches
from .owned_cleanup_reconcile_20261025 import read,digest,same_process

def recovery_permission(report,episode):
    if report.get('failure')!='RuntimeError: diagnosed non-runtime build staging stalled before native launch':
        return previous(report,episode)
    answer=dict(allowed=False,reason='prelaunch_staging_replacement_not_verified')
    proof=Path(__file__).parent/'target_2000_20261025/STAGING_PRELAUNCH_REPLACEMENTS.json'
    if not proof.exists():return answer
    row=read(proof).get('records',{}).get(str(Path(episode)),{})
    if not row.get('native_never_launched') or not row.get('worker_terminated'):return answer
    if report.get('failure')!='RuntimeError: diagnosed non-runtime build staging stalled before native launch':return answer
    if digest(Path(episode)/'COLLECTION_RESULT.json')!=row['result_sha256']:return answer
    if same_process(row['pid'],row['create_time']):return answer
    return dict(allowed=True,reason='diagnosed_prelaunch_research_copy_stall_fresh_successor_only',proof=str(proof))
