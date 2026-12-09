"""Adopt existing conversion workers, then use at most six low-priority slots."""
import json,os,sys,time,subprocess,hashlib
from pathlib import Path
import psutil
from .compact import W,write_json
from .drain_conversion_to_e_v1 import converters,aligned

ROOT=W/'combat_rebuild/train_cycle_20261026';OUT=ROOT/'remaining_converted'


def same_process(entry):
    try:return abs(psutil.Process(entry['pid']).create_time()-entry['create_time'])<.01
    except psutil.Error:return False


def run():
    handoff=json.loads((ROOT/'E_CONVERSION_V2_HANDOFF.json').read_bytes())
    if same_process(handoff['old_coordinator']):raise RuntimeError('old coordinator still alive')
    with (ROOT/'E_CONVERSION_V2_CLAIM.json').open('x',encoding='utf8') as f:
        json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time()),f)
    inventory=json.loads((ROOT/'INVENTORY.json').read_bytes())
    records=[r for r in inventory['attempts'] if r['natural'] and not r['aligned']]
    old=handoff['progress'];jobs=dict(handoff['adopted_jobs']);done=dict(old['finished']);failed=dict(old['failed']);skipped=dict(old['skipped'])
    streams={};started=time.time();own={}
    while len(done)+len(failed)+len(skipped)<len(records) or jobs:
        for raw,j in list(jobs.items()):
            process=own.get(raw);code=process.poll() if process is not None else None
            if same_process(j) and (process is None or code is None):continue
            for stream in streams.pop(raw,()):stream.close()
            target=done if aligned(Path(j['output'])) and code in (None,0) else failed
            target[raw]=dict(output=j['output'],exit_code=code,adopted_child=raw not in own,finished=time.time())
            jobs.pop(raw);own.pop(raw,None)
        busy=converters();free=psutil.disk_usage('E:/').free;memory=psutil.virtual_memory().available
        stop=(ROOT/'STOP_CONVERSION').exists()
        if not stop and free>=50*1024**3 and memory>=8*1024**3:
            for record in records:
                raw=record['raw']
                if raw in done or raw in failed or raw in skipped or raw in jobs:continue
                path=Path(raw);original=path.parent/path.name.replace('episode_','compact_')
                if aligned(original):skipped[raw]=dict(reason='original_conversion_finished',output=str(original));continue
                if os.path.normcase(os.path.abspath(raw)) in busy:continue
                if len(jobs)>=6 or psutil.virtual_memory().available<8*1024**3:break
                if not (path/'RAW_JOURNAL_CLOSED_V94.json').exists():
                    failed[raw]=dict(reason='raw_natural_closure_not_sealed_cannot_fabricate');continue
                key=hashlib.sha256(os.path.normcase(os.path.abspath(raw)).encode()).hexdigest()[:24];output=OUT/key
                if output.exists():failed[raw]=dict(reason='existing_output_not_overwritten',output=str(output));continue
                stdout=(OUT/(key+'_STDOUT.txt')).open('xb');stderr=(OUT/(key+'_STDERR.txt')).open('xb')
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
                process=subprocess.Popen([sys.executable,'-X','utf8','-B','-m','combat_rebuild.finish_lane',raw,str(output)],
                    cwd=W,stdout=stdout,stderr=stderr,env=env,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                entry=dict(pid=process.pid,create_time=psutil.Process(process.pid).create_time(),output=str(output),started=time.time())
                jobs[raw]=entry;streams[raw]=(stdout,stderr);own[raw]=process
                write_json(OUT/(key+'_SOURCE.json'),dict(raw=raw,original_compact=str(original),**entry))
        state=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started=started,updated=time.time(),planned=len(records),
            finished=done,failed=failed,skipped=skipped,jobs=jobs,maximum_parallel_workers=6,
            free_e_bytes=free,available_ram_bytes=memory,explicit_stop=stop,
            paused_for_e_disk=free<50*1024**3,waiting_for_memory=memory<8*1024**3,no_collection=True,no_deletion=True)
        write_json(ROOT/'E_CONVERSION_V2_PROGRESS.json',state)
        if not jobs and (stop or free<50*1024**3):break
        if len(done)+len(failed)+len(skipped)==len(records) and not jobs:break
        time.sleep(10)
    write_json(ROOT/'E_CONVERSION_V2_RESULT.json',dict(state,completed=len(done)+len(skipped)==len(records),finished_at=time.time()))


if __name__=='__main__':
    try:run()
    except BaseException as error:
        write_json(ROOT/'E_CONVERSION_V2_FAILURE.json',dict(error=repr(error),at=time.time(),no_deletion=True));raise
