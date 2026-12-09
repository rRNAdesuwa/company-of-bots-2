"""One finite continuation of the current query lineage; no deployment/deletion."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from .compact import W,write_json


def run():
    out=W/'combat_rebuild/query_run_002/continuation';out.mkdir(parents=True,exist_ok=False)
    previous=W/'combat_rebuild/query_run_001/training'
    output=W/'combat_rebuild/query_run_002/training'
    report=dict(started=time.time(),pid=os.getpid(),phase='waiting_current_query_training',delete_data=False,launch_game=False)
    def save():write_json(out/'PROGRESS.json',dict(report,updated=time.time()))
    try:
        save()
        until=time.monotonic()+1800
        while not (previous/'RESULT.json').exists():
            assert not (out/'STOP').exists(),'explicit stop'
            assert time.monotonic()<until,'current segment did not complete in bounded wait'
            time.sleep(2)
        r=json.loads((previous/'RESULT.json').read_bytes());assert r['completed'] and r['from_scratch']
        assert not output.exists(),'next training directory already used'
        for p in psutil.process_iter(['pid','cmdline']):
            cmd=p.info['cmdline'] or []
            assert 'combat_rebuild.train_query_v2' not in cmd,'next segment already running'
        stdout=(out/'TRAIN_STDOUT.txt').open('wb');stderr=(out/'TRAIN_STDERR.txt').open('wb')
        cmd=[sys.executable,'-X','utf8','-B','-m','combat_rebuild.train_query_v2','--output',str(output),
             '--steps','800','--batch-size','2','--resume',str(previous)]
        p=subprocess.Popen(cmd,cwd=W,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
        report.update(phase='corrected_query_memory_training',training_pid=p.pid,training_create_time=psutil.Process(p.pid).create_time(),command=cmd);save()
        code=p.wait();stdout.close();stderr.close();report['exit_code']=code
        assert code==0,'corrected query segment failed; inspect TRAIN_STDERR'
        report.update(phase='completed',training_result=str(output/'RESULT.json'))
    except BaseException as e:
        report.update(phase='needs_repair',failure=type(e).__name__+': '+str(e),traceback=traceback.format_exc());raise
    finally:
        report['finished']=time.time();write_json(out/'RESULT.json',report)


if __name__=='__main__':run()
