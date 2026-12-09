"""Race-safe process inventory and evidence-bounded fresh-attempt recovery."""
import json
from pathlib import Path
import psutil


def snapshot_native_lifetimes(iterator=None):
    result = {}
    for p in (iterator if iterator is not None else psutil.process_iter()):
        try:
            if p.name().lower() in ('coh2battle.exe', 'reliccoh2.exe'):
                result[p.pid] = p.create_time()
        except psutil.NoSuchProcess:
            # A disappearing process is not a failed new game; nothing was launched yet.
            continue
    return result


def recovery_permission(report, episode):
    episode=Path(episode)
    failure=report.get('failure') or ''
    life_path=episode/'LIVE_AI_LIFECYCLE_V90.json'
    life=json.loads(life_path.read_bytes()) if life_path.exists() else {}
    cleanup=report.get('cleanup') or life.get('cleanup') or {}
    session=report.get('session') or life.get('session')
    lease_path=episode/'FRONTEND_STARTUP_LEASE_V81.json'
    lease=json.loads(lease_path.read_bytes()) if lease_path.exists() else {}
    pre_world=not session and not any(p.get('name')=='native_launched' for p in lease.get('phases',[]))
    pre_world=pre_world and not report.get('journal_records') and not report.get('raw_read_records')
    if pre_world and failure.startswith(('NoSuchProcess:', 'TimeoutError: bounded cross-process frontend startup lease wait expired')):
        return dict(allowed=True,reason='no_native_launched_fresh_attempt_only')
    complete=all(cleanup.get(k) is True for k in ('private_native_gone','ports_released','loose_files_restored'))
    if not complete or not session:
        return dict(allowed=False,reason='owned_cleanup_not_proved')
    try:
        if abs(psutil.Process(session['pid']).create_time()-session['create_time']) < .01:
            return dict(allowed=False,reason='owned_native_still_alive')
    except psutil.NoSuchProcess:
        pass
    transient=(failure=='ValueError: ordinary LIVE view dispatch failed' or
               failure.startswith(('ValueError: real AI bootstrap failed:', 'NoSuchProcess:')))
    return dict(allowed=transient,reason='cleaned_transient_fresh_attempt_only' if transient else 'unclassified_error_requires_diagnosis')


def available_launches(target, complete, active, limit=8):
    """Reserve one possible natural result per running game; never overshoot target."""
    return max(0,min(limit-active,target-complete-active))
