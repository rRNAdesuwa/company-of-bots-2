"""Reconcile a failed private shutdown only from preserved ownership evidence."""
import hashlib
import json
import os
from pathlib import Path
import time
import psutil
from .compact import write_json

def read(p):return json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def same_process(pid,created):
    try:return abs(psutil.Process(pid).create_time()-created)<.01
    except psutil.NoSuchProcess:return False

def assess(marker,root):
    root=Path(root).resolve();receipt=Path(marker['receipt_path']).resolve();ep=receipt.parent
    if not ep.is_relative_to(root) or ep.parent.parent!=root or receipt.name!='FRONTEND_STARTUP_LEASE_V81.json':
        raise ValueError('cleanup receipt outside owned collection root')
    lease=read(receipt);life=read(ep/'LIVE_AI_LIFECYCLE_V90.json');result=read(ep/'COLLECTION_RESULT.json')
    assert lease['worker_pid']==marker['worker_pid'] and lease['lane']==marker['lane']
    assert lease['status']=='released' and lease['release_reason']=='failed_bootstrap_cleanup_incomplete_next_start_blocked'
    assert life['output']==str(ep) and life['stage']=='failed'
    assert life['failure'].startswith('ValueError: real AI bootstrap failed:')
    session=life['session'];assert session==result['session']
    assert Path(life['executable']).resolve()==ep/'physical_instance/engine/Coh2Battle.exe'
    launched=[p for p in lease['phases'] if p['name']=='native_launched']
    assert len(launched)==1 and launched[0]['native_pid']==session['pid']
    assert abs(launched[0]['create_time']-session['create_time'])<.01
    shutdown=life['shutdown']
    assert shutdown['loose_files_restored'] is True and not shutdown['residual_files'] and not shutdown['residual_ports']
    assert set(shutdown['residual_pids']) <= {session['pid']}
    if same_process(session['pid'],session['create_time']):return dict(verified=False,reason='owned_native_still_alive')
    try:
        if psutil.Process(marker['worker_pid']).create_time()<=marker['observed_at']:
            return dict(verified=False,reason='original_worker_still_alive')
    except psutil.NoSuchProcess:pass
    return dict(verified=True,episode=str(ep),session=session,checked_at=time.time(),
        result_sha256=digest(ep/'COLLECTION_RESULT.json'),lifecycle_sha256=digest(ep/'LIVE_AI_LIFECYCLE_V90.json'),
        cleanup=dict(private_native_gone=True,ports_released=True,loose_files_restored=True),
        ports_evidence='Original shutdown has no residual ports; owned process lifetime ended, matching adapter resource contract.',
        original_reports_unchanged=True,failed_game_not_counted=True)

def reconcile(blocked_path,root,evidence_dir):
    """Use the existing kernel lease; archive, never discard, a verified stale block."""
    import msvcrt
    blocked_path=Path(blocked_path);evidence_dir=Path(evidence_dir)
    if not blocked_path.exists():return dict(verified=False,reason='no_block_marker')
    lock_path=blocked_path.with_name('frontend_bootstrap_v81.lock')
    with lock_path.open('a+b') as lock:
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return dict(verified=False,reason='bootstrap_lease_held')
        try:
            if not blocked_path.exists():return dict(verified=False,reason='already_reconciled')
            raw=blocked_path.read_bytes();marker=json.loads(raw);key=hashlib.sha256(raw).hexdigest()
            try:proof=assess(marker,root)
            except (OSError,psutil.Error,AssertionError,KeyError,ValueError) as error:
                return dict(verified=False,reason='cleanup_proof_not_ready',detail=repr(error))
            if not proof['verified']:return proof
            evidence_dir.mkdir(parents=True,exist_ok=True)
            archived=blocked_path.with_name('frontend_bootstrap_v81.resolved.'+key+'.json')
            assert not archived.exists() and blocked_path.read_bytes()==raw
            proof.update(marker_sha256=key,archived_marker=str(archived),original_marker=str(blocked_path),
                marker_archived=False,scope='fresh attempts only, no retrospective successful game claim')
            write_json(evidence_dir/(key+'.json'),proof)
            os.rename(blocked_path,archived)
            proof['marker_archived']=True;write_json(evidence_dir/(key+'.json'),proof)
            return proof
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
