"""Read-only live identity, difficulty, speed receipt and source-pin snapshot."""
import hashlib
import json
from pathlib import Path
import time
import psutil
from .compact import W, write_json


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def alive(pid, created):
    try:
        p = psutil.Process(pid)
        return created is not None and abs(p.create_time()-created)<.01
    except (psutil.Error,TypeError):
        return False


def run():
    out = W/'combat_rebuild/target_2000_20261025'
    progress = read(out/'PROGRESS.json')
    cache, rows = {}, []
    for lane in range(8):
        current=progress
        worker=progress.get('raw_jobs',{}).get(str(lane),{})
        if not worker:
            rows.append(dict(lane=lane,phase='no_worker',worker_alive=False,native_alive=False,ready_now=False,journal_records=0,actual_achieved_game_seconds_per_wall_second=None))
            continue
        episode=Path(worker['episode'])
        p = read(episode/'COLLECTION_PROGRESS.json') if episode else {}
        lifecycle = read(episode/'LIVE_AI_LIFECYCLE_V90.json') if episode else {}
        journal = read(episode/'JOURNAL_START_V94.json') if episode else {}
        roles = lifecycle.get('roles', {})
        role_proof = {k:{f:roles.get(k,{}).get(f) for f in ('human','ai_enabled','ai_is_ai_player','ai_difficulty')}
                      for k in ('own_role','enemy_role')}
        standard = all(r['human'] is False and r['ai_enabled'] is True and r['ai_is_ai_player'] is True
                       and r['ai_difficulty']==1 for r in role_proof.values())
        session = lifecycle.get('session', {})
        native_alive = alive(session.get('pid'),session.get('create_time'))
        proof = lifecycle.get('native_speed_proof', {})
        original = [json.loads(s) for s in (episode/'control_receipts.jsonl').open(encoding='utf-8')] if episode and (episode/'control_receipts.jsonl').exists() else []
        controls = proof.get('matched_controls', [])
        speed = bool(proof.get('verified') and controls and proof.get('requested_native_multiplier')==16)
        for c in controls:
            ack, request = c.get('ack', {}), c.get('request', {})
            speed = speed and c in original and ack.get('applied') is True and ack.get('pid')==session.get('pid')
            speed = speed and request.get('value')==16 and ack.get('token')==request.get('control_receipt_token')
        pins = journal.get('source_pins', {})
        changed = []
        for name, expected in pins.items():
            if name not in cache:
                cache[name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
            if cache[name] != expected:
                changed.append(name)
        row = dict(lane=lane,episode=str(episode),worker=worker,coordinator_pid=current['pid'],
            worker_alive=alive(worker['pid'],worker['create_time']),session=session,native_alive=native_alive,
            phase=p.get('phase',lifecycle.get('stage')),actual_roles=role_proof,standard_ai_vs_standard_ai=standard,
            native_16x_receipt_verified=bool(speed),source_pins=len(pins),changed_source_pins=changed,
            journal_records=p.get('journal_records',0),actual_achieved_game_seconds_per_wall_second=p.get('actual_achieved_game_seconds_per_wall_second'))
        from .compressed_raw_storage_v1 import compressed
        raw_paths=[episode/'CALLBACKS_V90.jsonl',episode/'native_logs',episode/'episode_0001'] if episode else []
        row['compressed_raw_storage']=bool(raw_paths) and all(f.exists() and compressed(f) for f in raw_paths)
        archive=read(episode/'physical_instance/SHARED_ARCHIVE_RECEIPT.json') if episode else {}
        row['shared_archive_links']=len(archive.get('links',[]))
        row['per_game_archive_copy']=archive.get('per_game_archive_copy')
        row['ready_now']=row['worker_alive'] and native_alive and standard and bool(speed) and bool(pins) and not changed and row['journal_records']>0 and row['compressed_raw_storage'] and row['shared_archive_links']>0 and row['per_game_archive_copy'] is False
        rows.append(row)
    report = dict(at=time.time(),historical_snapshot_only=True,coordinator_alive=alive(progress['pid'],progress['create_time']),
        coordinator=dict(pid=progress['pid'],create_time=progress['create_time']),lanes=rows,
        actual_ready_lanes=sum(r['ready_now'] for r in rows),all_eight_ready=all(r['ready_now'] for r in rows),
        converted_and_aligned=len(progress.get('converted',{})),offline_jobs=len(progress.get('offline_jobs',{})),
        queued_raw=progress['queued_raw'],failures=progress.get('failed_attempts',{}),free_disk_gib=progress['free_disk_gib'],
        model_loaded=False,model_training_started=False,script_controls_builtin_ai=False)
    report.update(natural_games=progress['natural_games'],target=progress['target'],remaining=progress['remaining'])
    write_json(out/'ACTUAL_READY.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('lanes','failures')}))
    for r in rows:
        print(json.dumps({k:r[k] for k in ('lane','phase','native_alive','ready_now','journal_records','actual_achieved_game_seconds_per_wall_second')}))


if __name__=='__main__':run()
