"""Finish the whole retained dataset, then ten actual model-versus-Easy games and reward-driven model training.

No offline score gate and no deletion. A failed stage is recorded for diagnosis,
never overwritten/retried in place. Detailed tactical interpretation remains a
required follow-up on the actual match timelines.
"""
import json,os,sys,time,subprocess,traceback
from pathlib import Path
import psutil
from .compact import W,write_json,sha

ROOT=W/'combat_rebuild/train_cycle_20261026'


def same_process(record):
    try:return abs(psutil.Process(record['pid']).create_time()-record['create_time'])<.01
    except psutil.Error:return False


def natural_outcome(result):
    """Use the runtime's verified natural result, not ACKs or wall-time expiry."""
    from .stall_control_v1.policy import excluded
    if excluded(result):return None
    if result.get('censored') or not result.get('completed') or result.get('failure'):return None
    if not result.get('roles') or result.get('learned_policy') is not True:return None
    terminal=result.get('terminal') or {}
    if terminal.get('natural_model_game_qualified') is not True:return None
    if terminal.get('model_win') is True and terminal.get('model_loss') is not True:return 'win'
    if terminal.get('model_loss') is True and terminal.get('model_win') is not True:return 'loss'
    # An unattributed native winner cannot satisfy the ten-game outcome target.
    return None


def run():
    claim=ROOT/'FULL_TRAIN_THEN_TEN_V12_CLAIM.json'
    with claim.open('x',encoding='utf8') as stream:
        json.dump(dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started=time.time()),stream)
    progress_path=ROOT/'FULL_TRAIN_THEN_TEN_V12_PROGRESS.json';child=None
    def progress(phase,**extra):
        value=dict(phase=phase,pid=os.getpid(),create_time=psutil.Process().create_time(),updated=time.time(),
            data_deleted=False,offline_performance_gate=False,**extra)
        write_json(progress_path,value);return value
    def stopped():return (ROOT/'STOP_FULL_TRAIN_THEN_TEN_V12').exists()
    def launch(module,args,stem):
        stdout=(ROOT/(stem+'_STDOUT.txt')).open('xb');stderr=(ROOT/(stem+'_STDERR.txt')).open('xb')
        process=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-B','-m',module,*map(str,args)],
            cwd=W,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        return process,(stdout,stderr),dict(pid=process.pid,create_time=psutil.Process(process.pid).create_time(),entry=module)
    def wait_child(process,streams,record,phase,output):
        while process.poll() is None:
            if stopped() and output.exists():(output/'STOP').touch(exist_ok=True)
            progress(phase,child=record,output=str(output),explicit_stop=stopped());time.sleep(30)
        for stream in streams:stream.close()
        if process.returncode!=0:raise RuntimeError(phase+' failed with exit code '+str(process.returncode))
        if stopped():raise RuntimeError('explicit full-cycle stop')
    try:
        first=ROOT/'direct_moe_resume_002'
        initial=json.loads((ROOT/'DIRECT_RESUME_002_PROCESS.json').read_bytes())
        conversion=json.loads((ROOT/'E_CONVERSION_V5_CLAIM.json').read_bytes())
        while True:
            if stopped():raise RuntimeError('explicit full-cycle stop')
            if (first/'FAILURE.json').exists():raise RuntimeError('initial direct training failed; preserve checkpoint and diagnose')
            trained=(first/'RESULT.json').exists()
            if not trained and not same_process(initial):raise RuntimeError('initial trainer disappeared without final result')
            converted=(ROOT/'E_CONVERSION_V5_RESULT.json').exists()
            if not converted and not same_process(conversion):raise RuntimeError('conversion coordinator disappeared without final result')
            recovery_records=[json.loads(p.read_bytes()) for p in ROOT.glob('RECOVERY_*_PROCESS.json')]
            recovering=any(same_process(record) for record in recovery_records)
            from .collection_storage_policy_v20261026 import OUT as collection_out
            collection_result=collection_out/'RESULT.json'
            collection_finished=collection_result.exists()
            collection_ok=False
            if collection_finished:
                collection=json.loads(collection_result.read_bytes())
                collection_ok=collection.get('completed') and collection.get('all_natural_games_converted')
                if not collection_ok:raise RuntimeError('new collection sources require conversion diagnosis')
            elif (collection_out/'FAILURE.json').exists():
                raise RuntimeError('new collection coordinator failed; preserve records and diagnose')
            if trained and converted and not recovering and collection_ok:break
            progress('waiting_registered_training_and_all_conversion',initial_training_finished=trained,
                     conversion_queue_finished=converted,recovery_running=recovering,
                     additional_collection_finished=collection_finished,all_data_retained=True)
            time.sleep(30)
        initial_result=json.loads((first/'RESULT.json').read_bytes())
        if not initial_result.get('completed') or not initial_result.get('all_registered_labels_accounted_for'):
            raise RuntimeError('initial registered-source pass incomplete')
        inventory=ROOT/'DIRECT_FULL_INVENTORY_FINAL.json'
        from .prepare_direct_inventory_v3 import run as prepare
        audit=prepare(inventory)
        if not audit['all_sealed_natural_sources_accounted_for']:
            raise RuntimeError('unconverted or invalid sealed games remain; see final inventory')
        final=ROOT/'direct_moe_all_data_001'
        child,streams,identity=launch('combat_rebuild.train_direct_continue_v2',
            ['--parent',first,'--inventory',inventory,'--output',final,'--device','cuda'],'DIRECT_ALL_DATA_TRAIN')
        wait_child(child,streams,identity,'training_late_converted_games',final)
        result=json.loads((final/'RESULT.json').read_bytes())
        if not result.get('completed') or not result.get('all_collected_data_training_complete'):
            raise RuntimeError('all-data training receipt not complete')
        checkpoint=result['checkpoint']
        if sha(checkpoint['path'])!=checkpoint['sha256'] or not checkpoint['reloaded_exact']:
            raise RuntimeError('final checkpoint integrity failed')
        write_json(ROOT/'ALL_DATA_TRAINING_COMPLETED.json',dict(training=str(final),result_sha256=sha(final/'RESULT.json'),
            checkpoint=checkpoint,inventory_sha256=sha(inventory),data_deleted=False,combat_ability_proved=False,finished=time.time()))
        matches=[];test_root=ROOT/'direct_moe_ten_real_games_001';test_root.mkdir(exist_ok=False)
        attempt=0
        while len([r for r in matches if r['outcome'] is not None])<10:
            attempt+=1
            if stopped():raise RuntimeError('explicit full-cycle stop')
            # Do not close or commandeer a user-owned Steam game.
            while any((p.info['name'] or '').lower() in ('coh2battle.exe','reliccoh2.exe') for p in psutil.process_iter(['name'])):
                progress('waiting_existing_game_exit',completed_natural_games=len([r for r in matches if r['outcome']]))
                if stopped():raise RuntimeError('explicit full-cycle stop')
                time.sleep(30)
            output=test_root/f'attempt_{attempt:02d}'
            child,streams,identity=launch('combat_rebuild.live_direct_moe_v8',
                ['--training',final,'--output',output,'--natural','--lane','0','--seconds','1800','--speed','8','--seed',str(20261026+attempt)],
                f'DIRECT_REAL_MATCH_{attempt:02d}')
            wait_child(child,streams,identity,'actual_model_vs_easy_AI',output)
            value=json.loads((output/'RESULT.json').read_bytes())
            cleanup=value.get('cleanup') or {}
            if not all(cleanup.get(k) is True for k in ('loose_files_restored','ports_released','private_native_gone')) or not (value.get('native_trace_integrity') or {}).get('verified'):
                raise RuntimeError('actual match cleanup or trace verification failed')
            outcome=natural_outcome(value)
            matches.append(dict(path=str(output),result_sha256=sha(output/'RESULT.json'),outcome=outcome,
                censored=bool(value.get('censored')),timeline=str(output/'RTS_TIMELINE.jsonl'),
                excluded_from_statistics=bool(value.get('excluded_from_statistics')),
                excluded_from_training=bool(value.get('excluded_from_training')),reason=value.get('reason'),
                every_decision_review=str(output/'EVERY_MODEL_DECISION_REVIEW.jsonl')))
            natural=[r for r in matches if r['outcome'] is not None]
            write_json(ROOT/'TEN_REAL_GAMES_PROGRESS.json',dict(attempts=matches,natural_games=len(natural),
                wins=sum(r['outcome']=='win' for r in natural),data_deleted=False,updated=time.time()))
            if value.get('reason')=='verified_no_kill_stall' and value.get('excluded_from_training'):
                # Do not repeat ten tests on the same model after it demonstrated
                # inactivity. Preserve the cohort and return to demonstration learning.
                cohort=ROOT/f'STALLED_MODEL_COHORT_{attempt:03d}.json'
                write_json(cohort,dict(attempts=matches,checkpoint=checkpoint,created=time.time(),
                    idle_game_not_counted=True,retained_data_preserved=True))
                feedback=dict(actual_game=str(output),checkpoint=checkpoint,created=time.time(),
                    model_vs_Easy_only=True,AI_collection_stall_monitoring=False,
                    repeat_same_weights_forbidden=True,exclude_idle_game_from_training=True,
                    continue_Standard_AI_collection_when_storage_allows=True,
                    collection_free_space_floor_bytes=200*2**30,
                    storage_collection_followup='Collect new Standard-AI demonstrations in a fresh namespace if capacity permits; retain every existing source.')
                write_json(ROOT/'MODEL_STALL_RETRAIN_REQUEST.json',feedback)
                recovery=ROOT/f'direct_moe_stall_recovery_{attempt:03d}'
                child,streams,identity=launch('combat_rebuild.train_direct_combat_recovery_v1',
                    ['--inventory',inventory,'--parent',final,'--trigger',output,'--output',recovery,'--device','cuda'],
                    f'STALL_RECOVERY_TRAIN_{attempt:03d}')
                wait_child(child,streams,identity,'training_retained_demonstrations_after_model_stall',recovery)
                learned=json.loads((recovery/'RESULT.json').read_bytes())
                if not learned.get('completed') or not learned.get('all_collected_data_training_complete'):
                    raise RuntimeError('model-stall recovery training incomplete')
                final=recovery;checkpoint=learned['checkpoint']
                if sha(checkpoint['path'])!=checkpoint['sha256'] or not checkpoint['reloaded_exact']:
                    raise RuntimeError('retrained checkpoint integrity failed')
                matches=[]
                progress('model_stall_retraining_saved_next_test_uses_new_weights',training=str(final),
                    previous_cohort=str(cohort),additional_collection_followup=str(ROOT/'MODEL_STALL_RETRAIN_REQUEST.json'))
                continue
            if len(natural)==10:break
        natural=[r for r in matches if r['outcome'] is not None];wins=sum(r['outcome']=='win' for r in natural)
        write_json(ROOT/'TEN_REAL_GAMES_RESULT.json',dict(attempts=matches,natural_games=len(natural),wins=wins,
            ten_natural_games_completed=len(natural)==10,win_threshold_met=len(natural)==10 and wins>=3,
            detailed_tactical_review_required=True,data_deleted=False,finished=time.time()))
        progress('actual_match_records_ready_for_detailed_review',natural_games=len(natural),wins=wins,
            all_data_training_complete=True,all_data_retained=True,automatic_data_deletion=False)
        if len(natural)!=10:
            raise RuntimeError('ten natural model games not completed; preserve interrupted evidence for diagnosis')
        ready=json.loads((ROOT/'ONLINE_TARGET_RELATION_READY.json').read_bytes())
        if not ready.get('passed') or ready.get('ability_score') is not False:raise ValueError('online engineering contract not ready')
        if any(sha(p)!=h for p,h in ready['source_pins'].items()):raise ValueError('online source differs from engineering checks')
        online=ROOT/'on_policy_real_training_001'
        child,streams,identity=launch('combat_rebuild.on_policy_v7.coordinator',
            ['--training',final,'--baseline',ROOT/'TEN_REAL_GAMES_RESULT.json','--output',online,
             '--reward-config',W/'fresh_start_20261006_trial/reward/recovery_v13/reward_config.json'],'DIRECT_ON_POLICY_TRAIN')
        write_json(ROOT/'ON_POLICY_TRAIN_PROCESS.json',dict(identity,output=str(online),actual_rollout_not_yet_confirmed=True))
        wait_child(child,streams,identity,'on_policy_actual_model_training',online)
        write_json(ROOT/'FULL_TRAIN_THEN_TEN_V12_RESULT.json',dict(completed=True,training=str(final),
            natural_games=len(natural),wins=wins,online_training=str(online),data_deleted=False,finished=time.time()))
    except BaseException as error:
        write_json(ROOT/'FULL_TRAIN_THEN_TEN_V12_FAILURE.json',dict(error=repr(error),traceback=traceback.format_exc(),
            at=time.time(),data_deleted=False));raise


if __name__=='__main__':run()
