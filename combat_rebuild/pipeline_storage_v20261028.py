"""Eight silent Standard-AI lanes with recoverable capacity/memory waits."""
import json,os,sys,time,subprocess,hashlib,traceback
from pathlib import Path
import psutil
from .compact import W,write_json,sha
from .collection_storage_policy_v20261026 import DATA,ROOT,OUT,MIN_FREE,START_FREE,INFLIGHT_RESERVE_PER_GAME,may_launch
from .pipeline_target_2000_v11 import game_identity
from .collection_recovery_v20261026 import recovery_permission
from .owned_cleanup_reconcile_20261025 import reconcile
from .collection_resource_gate_v20261028 import resource_gate, validate_capacity_handoff

def read(p):return json.loads(p.read_bytes()) if p.exists() else {}
def alive(r):
    try:return abs(psutil.Process(r['pid']).create_time()-r['create_time'])<.01
    except (psutil.Error,KeyError):return False
def finished_conversion(p):return bool(read(p/'RESULT.json').get('completed') and (p/'ALIGNMENT.json').is_file())
def run():
    if not (OUT/'AUTHORIZATION.json').exists():raise ValueError('new user authorization missing')
    OUT.mkdir(exist_ok=True)
    with (OUT/'SCHEDULER_CAPACITY_RESUME_V20261028_CLAIM.json').open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time(),created=time.time()),f)
    ROOT.mkdir(parents=True,exist_ok=True);(OUT/'converted').mkdir(exist_ok=True)
    handoff=read(OUT/'SCHEDULER_CAPACITY_RESUME_V20261028_HANDOFF.json')
    if not handoff.get('old_coordinator_exited') or alive(handoff['old_coordinator']):raise ValueError('old scheduler still active')
    if not all(sha(path)==digest for path,digest in handoff['successor_source_pins'].items()):raise ValueError('successor source fingerprint changed')
    old=handoff['state']
    stop_present=any((p/n).exists() for p in (OUT,ROOT) for n in ('STOP','STOP_AFTER_CURRENT')) or (DATA/'STOP').exists()
    stop_present=stop_present or any((ROOT/f'lane_{lane:02d}'/name).exists() for lane in range(8) for name in ('STOP','STOP_AFTER_CURRENT'))
    validate_capacity_handoff(old,handoff['closure'],authorization=read(OUT/'AUTHORIZATION.json'),stop_present=stop_present)
    jobs=old['raw_jobs'];offline=old['offline_jobs'];completed=old['completed_games'];converted=old['converted'];failed=old['failed']
    blocked=dict(old['blocked_lanes']);retry={};children={};last_launch=0;started=old['started'];ever_started=True;capture_closed=False
    closure_reason=None
    def exit_code(job):
        child=children.get(job['pid'])
        if child is not None:return child.poll()
        if 'episode' in job:
            result=read(Path(job['episode'])/'RAW_COLLECTION_RESULT.json')
            return 0 if result.get('raw_capture_closed') and not result.get('failure') else -1
        return 0 if finished_conversion(Path(job['output'])) else -1
    def launch(stem,module,args,low=False):
        with (OUT/(stem+'_STDOUT.txt')).open('xb') as o,(OUT/(stem+'_STDERR.txt')).open('xb') as e:
            p=subprocess.Popen([sys.executable,'-X','utf8','-B','-X','faulthandler','-m',module,*map(str,args)],cwd=W,stdout=o,stderr=e,stdin=subprocess.DEVNULL,
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),creationflags=subprocess.CREATE_NO_WINDOW|(subprocess.BELOW_NORMAL_PRIORITY_CLASS if low else 0))
        children[p.pid]=p;return dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),entry=module,started=time.time())
    psutil.cpu_percent(None)
    while True:
        for lane,job in list(jobs.items()):
            if alive(job):continue
            code=exit_code(job);ep=Path(job['episode']);r=read(ep/'RAW_COLLECTION_RESULT.json')
            if code==0 and r.get('raw_capture_closed'):
                key=game_identity(ep)
                if key in completed:raise ValueError('duplicate natural replay')
                completed[key]=dict(raw=str(ep),whole_game_split_key=key,finished=time.time())
            else:
                r=read(ep/'COLLECTION_RESULT.json');permission=recovery_permission(r,ep)
                failed[str(ep)]=dict(exit_code=code,failure=r.get('failure','worker ended without result'),recovery=permission)
                if permission['allowed']:retry[lane]=time.time()+30
                else:blocked[lane]=dict(episode=str(ep),failure=r.get('failure'),requires_diagnosis=True)
            del jobs[lane]
        for key,job in list(offline.items()):
            if alive(job):continue
            code=exit_code(job);target=Path(job['output'])
            if code==0 and finished_conversion(target):converted[key]=dict(raw=job['raw'],output=str(target),finished=time.time())
            else:
                failed['conversion:'+key]=dict(output=str(target),raw=job['raw'],exit_code=code,no_retry_in_place=True)
                capture_closed=True;closure_reason='conversion_failure'
            del offline[key]
        stop=any((p/n).exists() for p in (OUT,ROOT) for n in ('STOP','STOP_AFTER_CURRENT')) or (DATA/'STOP').exists()
        free=psutil.disk_usage('F:/').free;ram=psutil.virtual_memory().available;cpu=psutil.cpu_percent(None)
        if stop:capture_closed=True;closure_reason='explicit_stop'
        # Resource shortage blocks new starts, not future automatic recovery.
        gate=resource_gate(free,ram,len(jobs));capacity_wait=gate['waiting_for_disk']
        queue=[(key,r) for key,r in completed.items() if key not in converted and key not in offline and 'conversion:'+key not in failed]
        if ram>12*1024**3 and psutil.disk_usage('E:/').free>60*1024**3 and cpu<85:
            for key,r in queue:
                if len(offline)>=2:break
                output=OUT/'converted'/key[:24]
                if output.exists():raise ValueError('used conversion output, never retry in place')
                claim=Path(r['raw'])/'STORAGE_CONVERSION_CLAIM_20261026.json'
                with claim.open('x',encoding='utf8') as f:json.dump(dict(coordinator_pid=os.getpid(),created=time.time(),output=str(output)),f)
                job=launch('convert_'+key[:24],'combat_rebuild.finish_lane_v2',[r['raw'],output],True)
                offline[key]=dict(job,raw=r['raw'],output=str(output))
        marker=DATA/'locks/frontend_bootstrap_v81.blocked.json'
        if marker.exists():reconcile(marker,ROOT,OUT/'CLEANUP_RECONCILIATIONS')
        other_native=[]
        for proc in psutil.process_iter(['pid','name','exe']):
            try:
                if (proc.info['name']or'').lower() not in ('coh2battle.exe','reliccoh2.exe'):continue
                if not proc.info['exe'] or not Path(proc.info['exe']).resolve().is_relative_to(ROOT.resolve()):other_native.append(proc.info['pid'])
            except (psutil.AccessDenied,psutil.NoSuchProcess):continue
        if not capture_closed and not other_native and not marker.exists() and gate['can_launch'] and may_launch(free,len(jobs),ever_started) and time.time()-last_launch>=8:
            for lane in map(str,range(8)):
                if lane in jobs or lane in blocked or retry.get(lane,0)>time.time():continue
                path=ROOT/f'lane_{int(lane):02d}'
                if any((path/n).exists() for n in ('STOP','STOP_AFTER_CURRENT')):continue
                # Never start over an unrelated game on this lane or an actual model experiment.
                incompatible=False
                for p in psutil.process_iter(['name','cmdline']):
                    c=p.info['cmdline'] or []
                    if 'python' not in (p.info['name']or'').lower() or '-m' not in c:continue
                    module=c[c.index('-m')+1]
                    if module.startswith(('combat_rebuild.on_policy_','combat_rebuild.live_direct_')) and module.endswith(('.live','.experiment')):incompatible=True
                    if module.startswith('combat_rebuild.live_direct_'):incompatible=True
                if incompatible:break
                indexes=[int(p.name.split('_')[-1]) for p in path.glob('episode_*')];index=max(indexes,default=0)+1
                if index>999:raise ValueError('new explicit namespace required before episode rollover')
                ep=path/f'episode_{index:03d}'
                job=launch(f'raw_{lane}_{index:03d}','combat_rebuild.collect_storage_v20261027',['--run','--lane',lane,'--episode-index',index])
                jobs[lane]=dict(job,episode=str(ep));last_launch=time.time();ever_started=True;break
        phase='collecting' if jobs else 'waiting_safe_capacity' if not capture_closed else 'draining_conversion'
        state=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started=started,updated=time.time(),phase=phase,
            raw_jobs=jobs,offline_jobs=offline,natural_games=len(completed),completed_games=completed,converted=converted,failed=failed,blocked_lanes=blocked,
            queued_games=len(queue),requested_lanes=8,requested_native_speed=16,actual_requested_AI_difficulty=1,silent_startup=True,
            free_f_bytes=free,min_free_bytes=MIN_FREE,start_free_bytes=START_FREE,projected_capacity_wait=capacity_wait,capture_closed=capture_closed,unrelated_native_processes=other_native,
            coordinator_entry='combat_rebuild.pipeline_storage_v20261028',available_ram_bytes=ram,resource_gate=gate,waiting_for_memory=gate['waiting_for_memory'],capture_closed_reason=closure_reason,
            successor_source_pins=handoff['successor_source_pins'],handoff_path=str(OUT/'SCHEDULER_CAPACITY_RESUME_V20261028_HANDOFF.json'),
            raw_next_game_waits_for_conversion=False,game_archives_shared=True,raw_transparent_compression=True,conversion_output_drive='E',
            no_data_deleted=True,existing_training_continues=False,model_training_allowed=False,old_stop_files_preserved=True)
        write_json(OUT/'PROGRESS.json',state)
        if capture_closed and not jobs:
            if not (OUT/'CAPTURE_CLOSED_V20261028.json').exists():write_json(OUT/'CAPTURE_CLOSED_V20261028.json',dict(natural_games=len(completed),games=completed,at=time.time(),reason=closure_reason))
            if not queue and not offline:
                write_json(OUT/'RESULT.json',dict(state,phase='completed',completed=True,all_natural_games_converted=len(converted)==len(completed),finished=time.time()));break
        time.sleep(5)
if __name__=='__main__':
    try:run()
    except BaseException as e:
        OUT.mkdir(exist_ok=True);write_json(OUT/'SCHEDULER_CAPACITY_RESUME_V20261028_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),at=time.time()));raise
