"""One finite continuation: verified training, bounded model test, evidence.

No collection restart, data deletion, eight-game run or retry loop is included.
"""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from .compact import W,write_json


def run():
    training=W/'combat_rebuild/rebuild_run_003/training';output=training.parent/'continuation'
    output.mkdir(exist_ok=False)
    status=dict(started=time.time(),pid=os.getpid(),phase='waiting_current_training',delete_data=False)
    process=psutil.Process(4264);created=process.create_time()
    assert 'combat_rebuild.train_v3' in process.cmdline()
    def progress():write_json(output/'PROGRESS.json',dict(status,updated=time.time()))
    def execute(name,args):
        with (output/(name+'_STDOUT.txt')).open('xb') as out,(output/(name+'_STDERR.txt')).open('xb') as err:
            p=subprocess.Popen([sys.executable,'-X','utf8','-B',*args],cwd=W,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        status.update(child_pid=p.pid,child_create_time=psutil.Process(p.pid).create_time());progress()
        return p.wait()
    try:
        while not (training/'RESULT.json').exists():
            assert not (output/'STOP').exists() and not (training/'STOP').exists(),'explicit stop'
            assert process.is_running() and abs(process.create_time()-created)<.1,'trainer stopped without completed result'
            progress();time.sleep(5)
        r=json.loads((training/'RESULT.json').read_bytes())
        assert r['completed'] and r['from_scratch'] and not r['old_weights_loaded'] and r['data_retained']
        if not r['short_test_eligible']:
            status.update(phase='offline_validation_needs_repair',metrics=r['checkpoint']['validation'],live_started=False)
        else:
            status.update(phase='bounded_actual_model_check');progress()
            root=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/combat_rebuild_20261016/model_short_003')
            assert not root.exists(),'do not overwrite or repeat used test directory'
            status['test_output']=str(root)
            code=execute('LIVE',['-m','combat_rebuild.live_test_v3','--training',str(training),'--output',str(root),
                '--seconds','300','--speed','4','--lane','0','--temperature','0.6','--actor-temperature','0.8'])
            assert code==0,'bounded model test failed; preserve evidence'
            status.update(phase='analyzing_actual_model_effects');progress()
            assert execute('ANALYZE',['-m','combat_rebuild.analyze_model_test_v2',str(root)])==0,'evidence analysis failed'
            r=json.loads((root/'BEHAVIOR_REVIEW.json').read_bytes())
            status.update(phase='short_result_ready',checks=r['checks'],basic_production_and_combat_observed=r['basic_production_and_combat_observed'],
                eight_games_started=False,data_retained=True)
    except BaseException as error:
        status.update(phase='needs_repair',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        raise
    finally:
        status['finished']=time.time();write_json(output/'RESULT.json',status);progress()


if __name__=='__main__':run()
