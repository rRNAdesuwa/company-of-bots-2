"""User-authorized post-outage continuation of the preserved conversion queue."""
import json,os,sys,time,subprocess,hashlib
from pathlib import Path
import psutil
from .compact import W,write_json
from .drain_conversion_to_e_v1 import aligned
from .capture_status_read_v20261027 import read_capture_status

def converters():
    result=set()
    for process in psutil.process_iter(['cmdline']):
        command=process.info['cmdline'] or []
        for module in ('combat_rebuild.finish_lane','combat_rebuild.finish_lane_v2'):
            if module in command:
                index=command.index(module)
                if len(command)>index+1:result.add(os.path.normcase(os.path.abspath(command[index+1])))
    return result

def worker_limit(available_bytes,cpu_percent,*,collection_active=False,other_converters=0):
    if collection_active:
        # All already running converters finish; never suspend or kill a worker.
        # Newly collected games have their own immediate conversion queue.
        if available_bytes<14*1024**3 or cpu_percent>=90:return 0
        return max(0,2-other_converters)
    if available_bytes<10*1024**3:return 0
    return max(0,(6 if cpu_percent>=80 else 10)-other_converters)


ROOT=W/'combat_rebuild/train_cycle_20261026';OUT=ROOT/'remaining_converted'


def same_process(entry):
    try:return abs(psutil.Process(entry['pid']).create_time()-entry['create_time'])<.01
    except psutil.Error:return False


def dispatch_limit(memory,cpu,*,capture,other_converters):
    if capture is None:return 0
    active=bool(same_process(capture) and not capture['capture_closed'])
    return worker_limit(memory,cpu,collection_active=active,other_converters=other_converters)


def run():
    handoff=json.loads((ROOT/'E_CONVERSION_V6_HANDOFF.json').read_bytes())
    if same_process(handoff['old_coordinator']):raise RuntimeError('old coordinator still alive')
    if not all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
               for path,digest in handoff['successor_source_pins'].items()):
        raise RuntimeError('successor source fingerprint changed before handoff')
    with (ROOT/'E_CONVERSION_V6_CLAIM.json').open('x',encoding='utf8') as f:
        json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time()),f)
    inventory=json.loads((ROOT/'INVENTORY.json').read_bytes())
    records=[r for r in inventory['attempts'] if r['natural'] and not r['aligned']]
    old=handoff['progress'];jobs=dict(handoff['adopted_jobs']);done=dict(old['finished']);failed=dict(old['failed']);skipped=dict(old['skipped'])
    streams={};started=time.time();own={};psutil.cpu_percent(None)
    while len(done)+len(failed)+len(skipped)<len(records) or jobs:
        for raw,j in list(jobs.items()):
            process=own.get(raw);code=process.poll() if process is not None else None
            if same_process(j) and (process is None or code is None):continue
            for stream in streams.pop(raw,()):stream.close()
            target=done if aligned(Path(j['output'])) and code in (None,0) else failed
            target[raw]=dict(output=j['output'],exit_code=code,adopted_child=raw not in own,finished=time.time())
            jobs.pop(raw);own.pop(raw,None)
        busy=converters();free=psutil.disk_usage('E:/').free;memory=psutil.virtual_memory().available
        stop=(ROOT/'STOP_CONVERSION_V6').exists();cpu=psutil.cpu_percent(None)
        from .collection_storage_policy_v20261026 import OUT as CAPTURE_OUT
        cp=CAPTURE_OUT/'PROGRESS.json'
        capture,capture_read=read_capture_status(cp)
        collection_active=None if capture is None else bool(same_process(capture) and not capture['capture_closed'])
        other_converters=len(busy-{os.path.normcase(os.path.abspath(k)) for k in jobs})
        limit=dispatch_limit(memory,cpu,capture=capture,other_converters=other_converters)
        if not stop and free>=50*1024**3 and memory>=10*1024**3:
            for record in records:
                raw=record['raw']
                if raw in done or raw in failed or raw in skipped or raw in jobs:continue
                path=Path(raw);original=path.parent/path.name.replace('episode_','compact_')
                if aligned(original):skipped[raw]=dict(reason='original_conversion_finished',output=str(original));continue
                if os.path.normcase(os.path.abspath(raw)) in busy:continue
                if len(jobs)>=limit or psutil.virtual_memory().available<10*1024**3:break
                if not (path/'RAW_JOURNAL_CLOSED_V94.json').exists():
                    failed[raw]=dict(reason='raw_natural_closure_not_sealed_cannot_fabricate');continue
                key=hashlib.sha256(os.path.normcase(os.path.abspath(raw)).encode()).hexdigest()[:24];output=OUT/key
                if output.exists():failed[raw]=dict(reason='existing_output_not_overwritten',output=str(output));continue
                stdout=(OUT/(key+'_STDOUT.txt')).open('xb');stderr=(OUT/(key+'_STDERR.txt')).open('xb')
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
                process=subprocess.Popen([sys.executable,'-X','utf8','-B','-X','faulthandler','-m','combat_rebuild.finish_lane_v2',raw,str(output)],
                    cwd=W,stdout=stdout,stderr=stderr,env=env,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                entry=dict(pid=process.pid,create_time=psutil.Process(process.pid).create_time(),output=str(output),started=time.time())
                jobs[raw]=entry;streams[raw]=(stdout,stderr);own[raw]=process
                write_json(OUT/(key+'_SOURCE.json'),dict(raw=raw,original_compact=str(original),**entry))
        state=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started=started,updated=time.time(),planned=len(records),
            finished=done,failed=failed,skipped=skipped,jobs=jobs,maximum_parallel_workers=10,current_worker_limit=limit,system_cpu_percent=cpu,
            source_pins=handoff['successor_source_pins'],handoff_path=str(ROOT/'E_CONVERSION_V6_HANDOFF.json'),
            free_e_bytes=free,available_ram_bytes=memory,explicit_stop=stop,
            paused_for_e_disk=free<50*1024**3,waiting_for_memory=memory<10*1024**3,no_collection=True,no_deletion=True,collection_priority_active=collection_active,other_converters=other_converters,capture_status_read=capture_read)
        write_json(ROOT/'E_CONVERSION_V6_PROGRESS.json',state)
        if not jobs and (stop or free<50*1024**3):break
        if len(done)+len(failed)+len(skipped)==len(records) and not jobs:break
        time.sleep(10)
    write_json(ROOT/'E_CONVERSION_V6_RESULT.json',dict(state,completed=len(done)+len(skipped)==len(records),finished_at=time.time()))


if __name__=='__main__':
    try:run()
    except BaseException as error:
        write_json(ROOT/'E_CONVERSION_V6_FAILURE.json',dict(error=repr(error),at=time.time(),no_deletion=True));raise
