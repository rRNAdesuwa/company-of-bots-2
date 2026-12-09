"""Finish already-collected natural games on E; never collect, train or delete."""
import json,os,time,subprocess,sys,hashlib
from pathlib import Path
import psutil
from .compact import W,write_json

ROOT=W/'combat_rebuild/train_cycle_20261026'
OUT=ROOT/'remaining_converted'


def converters():
    result=set()
    for p in psutil.process_iter(['cmdline']):
        cmd=p.info['cmdline'] or []
        if 'combat_rebuild.finish_lane' in cmd:
            i=cmd.index('combat_rebuild.finish_lane')
            if len(cmd)>i+1:result.add(os.path.normcase(os.path.abspath(cmd[i+1])))
    return result


def aligned(path):
    try:return bool(json.loads((path/'RESULT.json').read_bytes())['completed'] and (path/'ALIGNMENT.json').is_file() and (path/'LABELS.jsonl').is_file())
    except (OSError,ValueError,KeyError):return False


def run():
    OUT.mkdir(exist_ok=True);lock=ROOT/'E_CONVERSION_COORDINATOR_CLAIM.json'
    with lock.open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time(),at=time.time()),f)
    inventory=json.loads((ROOT/'INVENTORY.json').read_bytes())
    records=[r for r in inventory['attempts'] if r['natural'] and not r['aligned']]
    jobs={};done={};failed={};skipped={};started=time.time()
    try:
        while len(done)+len(failed)+len(skipped)<len(records) or jobs:
            for raw,j in list(jobs.items()):
                code=j['process'].poll()
                if code is None:continue
                for stream in j['streams']:stream.close()
                target=done if code==0 and aligned(j['output']) else failed
                target[raw]=dict(output=str(j['output']),exit_code=code,finished=time.time())
                del jobs[raw]
            busy=converters();free=psutil.disk_usage('E:/').free
            stopped=(ROOT/'STOP_CONVERSION').exists()
            if not stopped and free>=50*1024**3:
                for record in records:
                    raw=record['raw']
                    if raw in done or raw in failed or raw in skipped or raw in jobs:continue
                    p=Path(raw);old=p.parent/p.name.replace('episode_','compact_')
                    if aligned(old):skipped[raw]=dict(reason='original_conversion_finished',output=str(old));continue
                    if os.path.normcase(os.path.abspath(raw)) in busy:continue
                    if len(jobs)>=2:break
                    key=hashlib.sha256(os.path.normcase(os.path.abspath(raw)).encode()).hexdigest()[:24]
                    output=OUT/key
                    if output.exists():
                        failed[raw]=dict(reason='existing_output_not_overwritten',output=str(output));continue
                    stdout=(OUT/(key+'_STDOUT.txt')).open('xb');stderr=(OUT/(key+'_STDERR.txt')).open('xb')
                    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
                    process=subprocess.Popen([sys.executable,'-X','utf8','-B','-m','combat_rebuild.finish_lane',raw,str(output)],cwd=W,stdout=stdout,stderr=stderr,env=env,
                        creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    jobs[raw]=dict(process=process,streams=(stdout,stderr),output=output,started=time.time(),create_time=psutil.Process(process.pid).create_time())
                    write_json(OUT/(key+'_SOURCE.json'),dict(raw=raw,output=str(output),original_compact=str(old),pid=process.pid,create_time=jobs[raw]['create_time']))
            state=dict(pid=os.getpid(),started=started,updated=time.time(),planned=len(records),finished=done,failed=failed,skipped=skipped,
                jobs={r:dict(pid=j['process'].pid,create_time=j['create_time'],output=str(j['output']),started=j['started']) for r,j in jobs.items()},
                free_e_bytes=free,explicit_stop=stopped,paused_for_e_disk=free<50*1024**3,no_collection=True,no_deletion=True)
            write_json(ROOT/'E_CONVERSION_PROGRESS.json',state)
            if stopped and not jobs:break
            if not jobs and free<50*1024**3:break
            time.sleep(10)
        write_json(ROOT/'E_CONVERSION_RESULT.json',dict(state,completed=len(done)+len(skipped)==len(records),finished_at=time.time()))
    except BaseException as e:
        write_json(ROOT/'E_CONVERSION_FAILURE.json',dict(error=repr(e),at=time.time(),child_pids=[j['process'].pid for j in jobs.values()],no_deletion=True));raise

if __name__=='__main__':run()
