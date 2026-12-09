"""Run the 32-expert capacity control after baseline; retain all datasets."""
import json,time,sys,subprocess,os
from pathlib import Path
import psutil
from .compact import W,write_json,sha

ROOT=W/'combat_rebuild/train_cycle_20261026'


def run():
    with (ROOT/'ARCHITECTURE_QUEUE_CLAIM.json').open('x',encoding='utf8') as f:
        json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time()),f)
    baseline=ROOT/'moe_run_001';candidate=ROOT/'moe_run_032';child=None
    while not (baseline/'RESULT.json').exists():
        if (ROOT/'STOP_ARCHITECTURE_EXPLORATION').exists():return
        if (baseline/'FAILURE.json').exists():
            write_json(ROOT/'ARCHITECTURE_QUEUE_RESULT.json',dict(completed=False,reason='baseline_failed',all_data_retained=True));return
        alive=psutil.pid_exists(70296) and abs(psutil.Process(70296).create_time()-1792943721.9005857)<.1
        if not alive:
            write_json(ROOT/'ARCHITECTURE_QUEUE_RESULT.json',dict(completed=False,reason='baseline_exited_without_result',all_data_retained=True));return
        write_json(ROOT/'ARCHITECTURE_QUEUE_PROGRESS.json',dict(phase='waiting_baseline',updated=time.time(),baseline_pid=70296,pid=os.getpid(),all_data_retained=True))
        time.sleep(20)
    result=json.loads((baseline/'RESULT.json').read_bytes())
    assert result['completed'] and sha(result['checkpoint']['path'])==result['checkpoint']['sha256']
    while psutil.virtual_memory().available<12*1024**3:
        write_json(ROOT/'ARCHITECTURE_QUEUE_PROGRESS.json',dict(phase='waiting_memory',updated=time.time(),all_data_retained=True))
        if (ROOT/'STOP_ARCHITECTURE_EXPLORATION').exists():return
        time.sleep(20)
    if (ROOT/'STOP_ARCHITECTURE_EXPLORATION').exists():return
    if candidate.exists():raise RuntimeError('candidate output already used; not overwritten')
    with (ROOT/'MOE32_TRAIN_STDOUT.txt').open('xb') as stdout,(ROOT/'MOE32_TRAIN_STDERR.txt').open('xb') as stderr:
        child=subprocess.Popen([sys.executable,'-X','utf8','-B','-m','combat_rebuild.train_moe_capacity32_v1','--inventory',str(ROOT/'INVENTORY.json'),'--output',str(candidate),'--steps','6000','--device','cpu'],cwd=W,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
        stamp=psutil.Process(child.pid).create_time()
        while child.poll() is None:
            if (ROOT/'STOP_ARCHITECTURE_EXPLORATION').exists() and candidate.exists():(candidate/'STOP').touch(exist_ok=True)
            write_json(ROOT/'ARCHITECTURE_QUEUE_PROGRESS.json',dict(phase='capacity32_training',updated=time.time(),candidate_pid=child.pid,create_time=stamp,pid=os.getpid(),all_data_retained=True))
            time.sleep(20)
    write_json(ROOT/'ARCHITECTURE_QUEUE_RESULT.json',dict(completed=child.returncode==0,candidate=str(candidate),exit_code=child.returncode,
        all_data_retained=True,final_architecture_selected=False,full_data_training_completed=False,live_test_started=False,finished=time.time()))

if __name__=='__main__':run()
