"""Eight Standard-AI lanes until 2,000 unique sealed natural games in total.

Fresh attempts after evidence-proved recoverable startup faults; originals stay
untouched. Offline conversion is independent. No model training or deletion.
"""
import argparse
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil
from .compact import W,write_json,sha
from .owned_cleanup_reconcile_20261025 import reconcile
from .collection_recovery_v20261026 import recovery_permission,available_launches

DATA=Path(r'F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261006_trial\human_input_v68')
ROOT=DATA/'diagnostics/combat_rebuild_20261025/standard_target_2000'
OUT=W/'combat_rebuild/target_2000_20261025'
READY=W/'fresh_start_20261006_trial/native_live_ui_candidate_v102/DIAGNOSTIC_NATIVE.json'
READY_SHA='48b9cc0de1b7719f06489a2f42f4c495280bbff18afeb9a728d6687a4ecd9f9c'
TARGET=2000


def read(path):return json.loads(path.read_bytes()) if path.exists() else {}


def alive(item):
    try:return abs(psutil.Process(item['pid']).create_time()-item['create_time'])<.01
    except (psutil.Error,KeyError,TypeError):return False


def game_identity(path):
    r=read(path/'RAW_COLLECTION_RESULT.json')
    assert r.get('natural_terminal') and r.get('raw_capture_closed') and all(r['cleanup'].values())
    c=read(path/'RAW_JOURNAL_CLOSED_V94.json');assert c['verified'] and all(c['cleanup'].values())
    ready=read(path/'CONVERSION_READY.json');assert sha(path/'RAW_COLLECTION_RESULT.json')==ready['raw_result_sha256']
    roles=r.get('runtime_report',{}).get('roles',{})
    assert all(roles[k]['ai_difficulty']==1 and roles[k]['ai_enabled'] and roles[k]['human'] is False for k in ('own_role','enemy_role'))
    replay=r['terminal_replay']
    if isinstance(replay,dict):replay=replay.get('path') or replay.get('replay_path')
    return sha(Path(replay))


def run(resume=False):
    OUT.mkdir(exist_ok=resume)
    lock=(OUT/'RUN.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    previous=read(OUT/'PROGRESS.json') if resume else {}
    if previous and alive(previous):raise RuntimeError('target coordinator already alive')
    # Never overlap old raw workers or another model/test owner.
    for p in psutil.process_iter(['name','cmdline']):
        cmd=p.info['cmdline'] or []
        if p.pid==os.getpid() or 'python' not in (p.info['name'] or '').lower() or '-m' not in cmd:continue
        module=cmd[cmd.index('-m')+1]
        if module.startswith(('combat_rebuild.collect_','combat_rebuild.live_')):
            assert resume and module in ('combat_rebuild.collect_standard_20261025','combat_rebuild.collect_standard_20261025_v2','combat_rebuild.collect_standard_20261025_v3','combat_rebuild.collect_standard_20261025_v4','combat_rebuild.collect_standard_20261025_v5','combat_rebuild.collect_standard_20261025_v6','combat_rebuild.collect_standard_20261025_v7','combat_rebuild.collect_standard_20261025_v8','combat_rebuild.collect_standard_20261026'), 'another game owner is active'
    baseline_path=OUT/'BASELINE.json'
    if not baseline_path.exists():
        inventory=read(W/'combat_rebuild/TRAINING_GAME_INVENTORY_20261025.json')
        baseline={}
        for row in inventory['attempts']:
            if row['natural']:
                p=Path(row['raw']);key=game_identity(p)
                assert key not in baseline,'duplicate baseline original game'
                baseline[key]=str(p)
        assert len(baseline)==501
        write_json(baseline_path,dict(games=baseline,count=len(baseline),created=time.time(),source='TRAINING_GAME_INVENTORY_20261025.json'))
    baseline=read(baseline_path)['games'];completed={};seen=set();jobs=previous.get('raw_jobs',{})
    offline=previous.get('offline_jobs',{});converted=previous.get('converted',{});failed=previous.get('failed_attempts',{})
    blocked=previous.get('blocked_lanes',{});backoff=previous.get('retry_after',{});attempts=previous.get('attempts_per_lane',{})
    cleanup_marker=DATA/'locks/frontend_bootstrap_v81.blocked.json'
    cleanup_status=reconcile(cleanup_marker,ROOT,OUT/'CLEANUP_RECONCILIATIONS')
    released={}
    for lane,item in list(blocked.items()):
        permission=recovery_permission(read(Path(item['episode'])/'COLLECTION_RESULT.json'),Path(item['episode']))
        if permission['allowed']:
            released[lane]=dict(previous=item,permission=permission)
            del blocked[lane]
    if released:write_json(OUT/'DIAGNOSED_LANES_RELEASED_V11.json',dict(at=time.time(),released=released))
    children={};start=time.time();last_start=0
    ROOT.mkdir(parents=True,exist_ok=True)

    def launch(key,args,low=False):
        with (OUT/(key+'_STDOUT.txt')).open('xb') as out,(OUT/(key+'_STDERR.txt')).open('xb') as err:
            child=subprocess.Popen([sys.executable,'-X','utf8','-B',*args],cwd=W,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        if low:psutil.Process(child.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        children[child.pid]=child
        return dict(pid=child.pid,create_time=psutil.Process(child.pid).create_time(),started=time.time())

    def running(item):
        child=children.get(item['pid'])
        return child.poll() is None if child else alive(item)

    while True:
        if cleanup_marker.exists():cleanup_status=reconcile(cleanup_marker,ROOT,OUT/'CLEANUP_RECONCILIATIONS')
        for lane,item in list(blocked.items()):
            permission=recovery_permission(read(Path(item['episode'])/'COLLECTION_RESULT.json'),Path(item['episode']))
            if permission['allowed']:
                with (OUT/'AUTOMATIC_CLEANUP_RECOVERY.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(at=time.time(),lane=lane,previous=item,permission=permission))+'\n')
                del blocked[lane];backoff[lane]=time.time()+5
        for rpath in ROOT.glob('lane_*/episode_*/RAW_COLLECTION_RESULT.json'):
            raw=rpath.parent
            if str(raw) in seen:continue
            key=game_identity(raw);seen.add(str(raw))
            if key not in baseline:completed.setdefault(key,str(raw))
        for lane,item in list(jobs.items()):
            if running(item):continue
            ep=Path(item['episode']);raw=read(ep/'RAW_COLLECTION_RESULT.json');result=raw or read(ep/'COLLECTION_RESULT.json')
            if raw and raw.get('raw_capture_closed'):
                pass
            else:
                permission=recovery_permission(result,ep)
                failed[str(ep)]=dict(failure=result.get('failure','worker exited without result'),recovery=permission,at=time.time())
                if permission['allowed']:backoff[lane]=time.time()+30
                else:blocked[lane]=dict(episode=str(ep),failure=result.get('failure'),reason=permission['reason'])
            del jobs[lane]
        for key,item in list(offline.items()):
            if running(item):continue
            compact=Path(item['compact'])
            if read(compact/'RESULT.json').get('completed') and (compact/'ALIGNMENT.json').exists():
                converted[key]=dict(compact=str(compact),finished=time.time())
            else:failed['conversion:'+key]=dict(compact=str(compact),at=time.time(),phase='conversion_failure_no_retry')
            del offline[key]
        queue=[]
        for marker in ROOT.glob('lane_*/episode_*/CONVERSION_READY.json'):
            raw=marker.parent;key=str(raw)
            if key not in converted and key not in offline and 'conversion:'+key not in failed:queue.append(raw)
        queue.sort(key=lambda p:read(p/'CONVERSION_READY.json')['queued_at'])
        for raw in queue:
            if len(offline)>=2:break
            claim=raw/'TARGET_COMPACT_CLAIM_20261025.json'
            if claim.exists():
                failed['conversion:'+str(raw)]=dict(phase='existing_claim_requires_diagnosis');continue
            with claim.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),at=time.time()),f)
            compact=raw.parent/raw.name.replace('episode_','compact_')
            item=launch('compact_'+raw.parent.name+'_'+raw.name,['-m','combat_rebuild.finish_lane',str(raw),str(compact)],True)
            offline[str(raw)]=dict(item,compact=str(compact))
        total=len(baseline)+len(completed)
        pending_results=sum(item['episode'] not in seen for item in jobs.values())
        assert total+pending_results<=TARGET,'reserved game total exceeded target'
        stopped=any((p/n).exists() for p in (ROOT,DATA) for n in ('STOP','STOP_AFTER_CURRENT'))
        free=shutil.disk_usage(ROOT).free/1024**3
        slots=max(0,min(8-len(jobs),TARGET-total-pending_results))
        # Short staggering reduces frontend contention; it does not alter game speed.
        if slots and not stopped and not cleanup_marker.exists() and free>=24 and time.time()-last_start>=5:
            for lane in map(str,range(8)):
                if lane in jobs or lane in blocked or backoff.get(lane,0)>time.time():continue
                lane_path=ROOT/f'lane_{int(lane):02d}'
                if any((lane_path/n).exists() for n in ('STOP','STOP_AFTER_CURRENT')):continue
                used=[int(p.name.split('_')[-1]) for p in lane_path.glob('episode_*')]
                index=max(used,default=0)+1;assert index<=999
                ep=lane_path/f'episode_{index:03d}'
                item=launch(f'raw_{lane}_{index:03d}',['-m','combat_rebuild.collect_standard_20261026','--run','--lane',lane,
                    '--episode-index',str(index),'--ready',str(READY),'--ready-sha256',READY_SHA])
                jobs[lane]=dict(item,episode=str(ep));attempts[lane]=attempts.get(lane,0)+1;last_start=time.time();break
        phase='collecting' if jobs else 'capacity_wait' if free<24 and total<TARGET else 'needs_attention'
        if total==TARGET:
            phase='capture_complete_converting' if offline or queue or jobs else 'completed'
            if not (OUT/'CAPTURE_COMPLETE.json').exists():
                write_json(OUT/'CAPTURE_COMPLETE.json',dict(completed=True,natural_games=total,target=TARGET,
                    baseline=len(baseline),new=len(completed),finished=time.time(),no_further_raw_launches=True,
                    raw_capture_is_not_training_qualification=True))
        state=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started=start,updated=time.time(),root=str(ROOT),
                   phase=phase,target=TARGET,baseline_unique_games=len(baseline),new_unique_games=len(completed),natural_games=total,
                   remaining=max(0,TARGET-total),requested_lanes=8,requested_native_speed=16,actual_difficulty=1,
                   raw_jobs=jobs,offline_jobs=offline,converted=converted,queued_raw=sum(str(p) not in offline for p in queue),
                   cleanup_reconciliation=cleanup_status,failed_attempts=failed,blocked_lanes=blocked,retry_after=backoff,attempts_per_lane=attempts,
                   free_disk_gib=free,explicit_stop_observed=stopped,training_started=False,no_data_deleted=True)
        write_json(OUT/'PROGRESS.json',state)
        if phase=='completed':write_json(OUT/'RESULT.json',state);break
        time.sleep(5.)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    try:run(args.resume)
    except BaseException as e:
        OUT.mkdir(exist_ok=True);write_json(OUT/'COORDINATOR_FAILURE.json',dict(error=repr(e),at=time.time()));raise
