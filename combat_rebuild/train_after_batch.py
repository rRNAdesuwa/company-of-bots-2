"""One bounded scratch run after verified corrected batch; no automatic delete.

The first live check is a five-minute diagnostic. Eight natural games require
review of real effects; an optimizer exit code never starts that expensive run.
"""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from .compact import W,write_json,sha
from .batch_fixed import ROOT

OUT=W/'combat_rebuild/rebuild_run_001'

def run():
    OUT.mkdir(exist_ok=False);started=time.time();current=None
    report=dict(started=started,pid=os.getpid(),phase='waiting_corrected_batch',training_started=False,delete_data=False)
    def progress():write_json(OUT/'PROGRESS.json',dict(report,updated=time.time()))
    def execute(label,args):
        nonlocal current
        with (OUT/(label+'_STDOUT.txt')).open('xb') as stdout,(OUT/(label+'_STDERR.txt')).open('xb') as stderr:
            current=subprocess.Popen([sys.executable,'-X','utf8','-B',*args],cwd=W,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
        report.update(child_pid=current.pid,child_created=psutil.Process(current.pid).create_time());progress()
        return current.wait()
    try:
        while not (W/'combat_rebuild/batch_fixed/RESULT.json').exists():
            assert not (OUT/'STOP').exists(),'explicit stop'
            batch=json.loads((W/'combat_rebuild/batch_fixed/PROGRESS.json').read_bytes())
            assert not batch['failed'],'corrected batch has a real failure to repair'
            assert psutil.pid_exists(batch['pid']),'batch coordinator exited without completion'
            report['batch_counts']={k:len(batch[k]) for k in ('done','offline','failed')};progress();time.sleep(5)
        batch=json.loads((W/'combat_rebuild/batch_fixed/RESULT.json').read_bytes());assert batch['all_converted_and_aligned']
        roots=[str(ROOT/f'lane_{lane:02d}/compact_001') for lane in range(8)]
        for raw in [ROOT/f'lane_{lane:02d}/episode_001' for lane in range(8)]:
            result=json.loads((raw/'RAW_COLLECTION_RESULT.json').read_bytes())
            assert result['natural_terminal'] and all(result['cleanup'].values())
            roles=result['runtime_report']['roles']
            assert all(roles[k]['ai_difficulty']==1 and roles[k]['ai_enabled'] for k in ('own_role','enemy_role'))
        training=OUT/'training';report.update(phase='scratch_training',training_started=True,roots=roots);progress()
        code=execute('TRAIN',['-m','combat_rebuild.train','--roots',*roots,'--output',str(training),'--steps','6000'])
        assert code==0,'scratch training failed; preserve error and all data'
        result=json.loads((training/'RESULT.json').read_bytes());assert result['completed'] and result['from_scratch'] and result['data_retained']
        assert not (OUT/'STOP').exists(),'explicit stop'
        report.update(phase='bounded_actual_model_check',checkpoint=result['checkpoint']);progress()
        output=ROOT.parent/'model_short_001'
        code=execute('MODEL_SHORT',['-m','combat_rebuild.live_test','--training',str(training),'--output',str(output),'--seconds','300','--speed','1','--lane','0'])
        assert code==0,'short actual model check failed; inspect and fix before eight games'
        report.update(phase='analyzing_actual_effects');progress()
        code=execute('MODEL_BEHAVIOR',['-m','combat_rebuild.analyze_model_test',str(output)]);assert code==0
        review=json.loads((output/'BEHAVIOR_REVIEW.json').read_bytes())
        report.update(phase='short_result_ready_for_combat_review',review=str(output/'BEHAVIOR_REVIEW.json'),
            basic_production_and_combat_observed=review['basic_production_and_combat_observed'],
            eight_natural_games_started=False,all_data_retained=True,finished=time.time())
        write_json(OUT/'RESULT.json',report)
    except BaseException as error:
        report.update(phase='needs_repair',failure=type(error).__name__+': '+str(error),traceback=traceback.format_exc(),all_data_retained=True,finished=time.time())
        write_json(OUT/'RESULT.json',report);raise
    finally:progress()

if __name__=='__main__':run()
