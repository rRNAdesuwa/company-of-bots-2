"""Recover verified stale cleanup blocks, preserving all failed attempt records."""
from pathlib import Path
from .collection_recovery_v20261025_v4 import recovery_permission as previous
from .collection_recovery_v20261025 import available_launches
from .owned_cleanup_reconcile_20261025 import read,digest,same_process

def recovery_permission(report,episode):
    answer=previous(report,episode)
    if answer['allowed']:return answer
    ep=Path(episode);root=ep.parent.parent
    # Derive DATA from the fixed diagnostics/<batch>/<root>/lane/episode hierarchy.
    marker=root.parents[2]/'locks/frontend_bootstrap_v81.blocked.json'
    if marker.exists():return answer
    proof_dir=Path(__file__).parent/'target_2000_20261025/CLEANUP_RECONCILIATIONS'
    proofs=[read(p) for p in proof_dir.glob('*.json')]
    proofs=[p for p in proofs if p.get('verified') and p.get('marker_archived') and Path(p['original_marker'])==marker
            and Path(p['archived_marker']).is_file() and digest(p['archived_marker'])==p['marker_sha256']]
    if not proofs:return answer
    life=read(ep/'LIVE_AI_LIFECYCLE_V90.json');lease=read(ep/'FRONTEND_STARTUP_LEASE_V81.json')
    no_native=not life.get('session') and not report.get('session') and not report.get('journal_records')
    no_native=no_native and not any(p['name']=='native_launched' for p in lease.get('phases',[]))
    expected='RuntimeError: frontend startup blocked by incomplete previous owned cleanup: '+str(marker)
    if no_native and report.get('failure')==expected and life.get('failure')==expected:
        return dict(allowed=True,reason='prelaunch_block_reconciled_no_native_ever_launched')
    for proof in proofs:
        if proof['episode']!=str(ep) or proof['result_sha256']!=digest(ep/'COLLECTION_RESULT.json'):continue
        session=proof['session']
        if same_process(session['pid'],session['create_time']):return answer
        if life.get('failure','').startswith('ValueError: real AI bootstrap failed:'):
            return dict(allowed=True,reason='failed_bootstrap_late_cleanup_verified_fresh_attempt_only',
                proof=str(proof_dir/(proof['marker_sha256']+'.json')))
    return answer
