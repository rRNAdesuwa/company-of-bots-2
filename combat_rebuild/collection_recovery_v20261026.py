"""A closed failed trace-control attempt may yield to a fresh game only."""
from pathlib import Path
from .collection_recovery_v20261025_v6 import recovery_permission as previous
from .collection_recovery_v20261025 import available_launches
from .owned_cleanup_reconcile_20261025 import read,same_process


def recovery_permission(report,episode):
    if report.get('failure')!='TimeoutError: private UI trace receipt deadline':
        return previous(report,episode)
    answer=dict(allowed=False,reason='trace_timeout_owned_cleanup_unproven')
    ep=Path(episode);life=read(ep/'LIVE_AI_LIFECYCLE_V90.json');session=report.get('session') or {}
    if not session or session!=life.get('session'):return answer
    if Path(life.get('executable','')).resolve()!=ep.resolve()/'physical_instance/engine/Coh2Battle.exe':return answer
    if not all(report.get('cleanup',{}).get(k) is True and life.get('cleanup',{}).get(k) is True
               for k in ('private_native_gone','ports_released','loose_files_restored')):return answer
    if same_process(session['pid'],session['create_time']):return answer
    return dict(allowed=True,reason='trace_control_timeout_owned_cleanup_proved_fresh_game_only',
                failed_record_not_reclassified_as_complete=True)
