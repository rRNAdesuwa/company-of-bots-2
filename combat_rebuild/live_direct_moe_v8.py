"""Real direct-input model control versus verified Easy AI; no offline score gate."""
import argparse,gzip,hashlib,io,json,os,threading,time,traceback
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
from collections import Counter
import torch,psutil
from .compact import W,encode,sha,write_json
from .direct_player_moe_v1 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA
from .sparse_experts_v1 import MoEConfig
from .action_surfaces_v2.execution_v4 import predict,enrich
from .construction_tasks_v2 import ConstructionTasks
from .actions_public_capture_v2 import bind
from .alignment import relevant_input_gaps
from .stall_control_v1.capture import MonitoredCapture as DirectCapture
from .stall_control_v1.policy import Monitor, Policy
from .rts_timeline_v1 import Timeline
from .backend_silent_v1 import open_match
from .model_runtime_paths_v1 import native_output_for,bind_native_tail
from model_capture_v109 import NaturalTerminal
from model_terminal_v117 import finish_or_validate_poll
from ai_live_ui_replayer_v102 import append_original,digest
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import submit,verify_roles
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer,natural_result


class InferencePolicy:
    """Static public mechanics cache for this immutable inference checkpoint."""
    def __init__(self,model,public):self.model=model;self.cached_public=public
    def __getattr__(self,name):return getattr(self.model,name)
    def public(self,x):return self.cached_public


def load_checkpoint(training,*,candidate=False,snapshot_dir=None):
    training=Path(training);manifest=json.loads((training/'MANIFEST.json').read_bytes())
    best=json.loads((training/'LATEST_CHECKPOINT.json').read_bytes())
    assert manifest['schema']==SCHEMA and manifest['from_scratch'] and not manifest['old_network_weights_loaded']
    assert manifest['independent_query_model'] is False
    # The trainer may atomically replace partial.pt. Freeze one verified image
    # before creating a game; never compare a running game's weights to a later
    # optimizer snapshot at the same pathname.
    for attempt in range(3):
        best=json.loads((training/'LATEST_CHECKPOINT.json').read_bytes());blob=Path(best['path']).read_bytes()
        if hashlib.sha256(blob).hexdigest()==best['sha256']:break
        if attempt==2:raise ValueError('checkpoint replacement did not settle')
        time.sleep(.05)
    assert best['reloaded_exact']
    state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
    if snapshot_dir is not None:
        frozen=Path(snapshot_dir)/'MODEL_CHECKPOINT_SNAPSHOT.pt'
        with frozen.open('xb') as stream:stream.write(blob)
        best=dict(best,training_checkpoint_source=best['path'],path=str(frozen))
    assert state['schema']==SCHEMA and state['manifest_sha256']==sha(training/'MANIFEST.json')
    assert state['catalogue_sha256']==sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json'))
    if not candidate:
        result=json.loads((training/'RESULT.json').read_bytes())
        assert result['completed'] and not state['partial'] and result['all_collected_data_training_complete']
    for path,expected in manifest['source_pins'].items():assert sha(path)==expected,path
    contract=EncoderContract();contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
    assert contract.symbols==state['symbols']
    model=CombatPolicy(contract,state['width'],MoEConfig(**state['moe']));model.load_state_dict(state['model'],strict=True)
    assert all(p.requires_grad and bool(torch.isfinite(p).all()) for p in model.parameters())
    model.eval();public=contract.public_tensors('cpu')
    with torch.no_grad():cached=model.public(public)
    return InferencePolicy(model,cached),contract,public,best


def run(options):
    from fresh_start_20261006_trial.evaluation.human_native_speed_model_v112 import validate_requested_speed
    validate_requested_speed(options.speed)
    if options.seconds<=0:raise ValueError('positive inactivity-monitor start threshold required')
    if not options.candidate and not options.natural:raise ValueError('formal match must request a natural game')
    output=Path(options.output);output.mkdir(parents=True,exist_ok=False);(output/'inputs').mkdir()
    torch.set_num_threads(2)
    model,contract,public,best=load_checkpoint(options.training,candidate=options.candidate,snapshot_dir=output)
    timeline=Timeline(output);tasks=ConstructionTasks(contract.catalogue.symbols)
    pins={str(p):sha(p) for p in [*Path(__file__).parent.glob('*.py'),*(Path(__file__).parent/'action_surfaces_v2').glob('*.py'),*(Path(__file__).parent/'stall_control_v1').glob('*.py')]}
    generator=torch.Generator().manual_seed(options.seed)
    counts=Counter();ops=Counter();symbols=Counter();repeated=Counter();b=c=None;terminal=None
    stall_monitor=None
    report=dict(schema='direct_moe_real_match_v1',started=time.time(),pid=os.getpid(),checkpoint=best,
        source_pins=pins,phase='starting',learned_policy=True,independent_query_model=False,
        direct_legal_player_input=True,scripted_tactics=False,execution_scripts_enabled=True,basic_attack_own_target_mask=True,
        construction_script_scope='model chooses actor/building/time/direction; script places and reserves builder',
        barracks_once_per_match=True,optimizer_steps=0,data_deleted=False,
        natural_game_requested=options.natural,wall_budget_seconds=None,
        monitor_after_wall_seconds=options.seconds,hard_time_limit_removed=True,
        requested_native_speed=options.speed,candidate_architecture_game=options.candidate,
        final_ten_game_acceptance_eligible=not options.candidate,
        model_quality_gate='none; actual game is the performance evaluation',
        inference_temperature=options.temperature,actor_temperature=options.actor_temperature,seed=options.seed)
    def record(kind,**value):append_original(output/'MODEL_ACTIONS.jsonl',dict(kind=kind,at=time.time(),**value))
    def progress():write_json(output/'PROGRESS.json',dict(report,counts=dict(counts),opcodes=dict(ops),arguments=dict(symbols),updated=time.time(),stall_monitor=stall_monitor.status() if stall_monitor else None))
    args=SimpleNamespace(speed=options.speed,lane=options.lane,output=output,
        native_ready=W/'fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json',diagnostic=True,
        release_receipt=None,commander_mode='ordinary_available',collection_only=False,takeover_candidate=False,takeover_dev=False,
        collector='fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector')
    native_output=native_output_for(output);args.output=native_output
    report['native_runtime_root']=str(native_output)
    progress()
    try:
        with open_match(args) as b:
            token=b['attachment']['channel'].expected_session_token
            initial=fresh_observer(b['adapter'],b['session'],expected_token=token);roles=verify_roles(initial.players)
            own=next(p for p in initial.players if p['player_id']==roles['model_player_id'])
            assert own['human'] is True and own['ai_is_ai_player'] is False and own['ai_enabled'] is False and roles==b['roles']
            report.update(roles=roles,actual_registered_players=initial.players,native_pid=b['session'].pid)
            stop=threading.Event();sampler=b['attachment']['sampler']
            def poll(timeout):
                result=b['adapter'].poll(b['session'],b['request'],1,float(timeout),stop)
                return finish_or_validate_poll(result,adapter=b['adapter'],session=b['session'],request=b['request'],stop_event=stop,
                    sampler=sampler,token=token,roles=roles,initial=initial,record=record)
            bound=dict(b,output=output,episode_token=token,process_create_time=psutil.Process(b['session'].pid).create_time(),
                sampler=sampler,channel=b['attachment']['channel'],poll=poll)
            stall_monitor=Monitor(owner=roles['model_player_id'],token=token,controller='model',
                started_at=time.time(),policy=Policy(monitor_after_wall_seconds=options.seconds))
            c=DirectCapture(bound,timeline=timeline,public_catalogue=contract.catalogue,stall_monitor=stall_monitor)
            bind_native_tail(c,native_output)
            started=time.monotonic();input_number=0
            try:
                c.bind_owner(initial.players,pins);report['phase']='model_control'
                while True:
                    if (output/'STOP').exists() or (output.parent/'STOP').exists():report['explicit_stop']=True;break
                    c.sample('model_control_tick');counts['control_callbacks']+=1
                    c.inspect_one()  # Normal input selection only; never a tactical action label.
                    if stall_monitor.confirmation(time.time()) is not None:
                        # A fresh poll may deliver the natural terminal; that takes priority.
                        c.sample('no_kill_stall_confirmation_readback')
                        proof=stall_monitor.confirmation(time.time())
                        if proof is not None:
                            proof.update(native_pid=b['session'].pid,process_create_time=bound['process_create_time'],
                                termination='owned_backend_trace_close_and_shutdown')
                            write_json(output/'EXCLUDED_NO_KILL_STALL.json',proof)
                            report.update(excluded_from_statistics=True,excluded_from_training=True,
                                reason='verified_no_kill_stall',stall_evidence=str(output/'EXCLUDED_NO_KILL_STALL.json'),
                                final_ten_game_acceptance_eligible=False)
                            break
                    value=c.input()
                    if value is None:counts['missing_minimal_input']+=1;progress();continue
                    frame,terrain,source=value;counts['input_observations']+=1
                    for item in tasks.observe(source.observer_row):record('execution_task_state',**item)
                    x=enrich(contract,contract.encode(frame,terrain,'cpu'),frame)
                    x['_reserved_builders']=set(tasks.jobs);x['_script_forbidden_construct_symbols']=tasks.forbidden_construct_symbols
                    counts['complete_inputs' if frame['input_complete'] else 'explicit_partial_inputs']+=1
                    raw=encode(frame);path=output/'inputs'/f'{input_number:06d}.json.gz';identity=input_number;input_number+=1
                    with path.open('xb') as f:f.write(gzip.compress(raw,compresslevel=1,mtime=0))
                    timeline.facts(frame);begin=time.time()
                    decision,heads=predict(model,x,public,owner=roles['model_player_id'],temperature=options.temperature,
                                           actor_temperature=options.actor_temperature,generator=generator)
                    heads['expert_routes']=[layer.moe.last_selected.detach().cpu().tolist() for layer in model.context.layers]
                    event=dict(decision_id=identity,input_file=str(path),input_sha256=hashlib.sha256(raw).hexdigest(),
                        completed_tick=frame['completed_tick'],input_completed_at=source.after['after'],prediction_started=begin,
                        prediction_finished=time.time(),prediction=decision,head_trace=heads,input_complete=frame['input_complete'])
                    assert source.after['after']<=begin;counts['predictions']+=1
                    def disposition(status,**details):
                        record(status,**event,**details)
                        timeline.decision(identity,decision,source.observer_row,status=status,details=dict(event,**details))
                    if decision is None:disposition('no_legal_action');progress();continue
                    gaps=relevant_input_gaps(frame,None)
                    if gaps:counts['input_rejected']+=1;disposition('input_rejected',gaps=gaps);progress();continue
                    try:
                        execution,script=tasks.prepare(decision,source.observer_row,roles,b['attachment']['channel'])
                        event.update(executed_decision=execution,execution_script=script)
                        action,context,transport=bind(execution,source.observer_row,roles,contract.catalogue.symbols)
                    except (ValueError,KeyError,TypeError) as error:
                        counts['binding_rejected']+=1;disposition('binding_rejected',reason=str(error));progress();continue
                    emit_state,emit_tick=sampler.completion_probe()
                    if emit_state!=0 or type(emit_tick) is not int or not 0<emit_tick-frame['completed_tick']<=128:
                        counts['stale_input_rejected']+=1;disposition('stale_input_rejected',emit_state=emit_state,emit_tick=emit_tick);progress();continue
                    counts['attempted']+=1;ops[str(decision['opcode'])]+=1;symbols[str(decision.get('argument_symbol'))]+=1
                    repeated[digest(asdict(action))]+=1;event.update(action=asdict(action),transport=transport,emit_before_tick=emit_tick)
                    try:ack=submit(b['attachment']['channel'],action,context)
                    except Exception as error:
                        counts['submission_unknown']+=1;disposition('submission_unknown',reason=str(error))
                        item=tasks.unconfirmed(execution,source.observer_row,script,error)
                        if item:record('execution_task_state',**item)
                        progress();continue
                    counts['acknowledged']+=1;disposition('acknowledged',ack=ack,exclusive_effect_proved=False)
                    item=tasks.acknowledged(execution,source.observer_row,script)
                    if item:record('execution_task_state',**item)
                    progress()
                report.update(censored=True,outcome=None,reason=report.get('reason','explicit_stop'),not_a_defeat=True)
            except NaturalTerminal:
                obs=bound['terminal_observation'];terminal=natural_result(obs,roles,model_acknowledgements=counts['acknowledged'],
                    sampled_frames=timeline.counts['callbacks'],roles_unchanged=True,native_poll_terminal=True)
                report.update(terminal=terminal,natural_terminal_observation=asdict(obs));record('natural_terminal',**terminal)
        assert all(b['cleanup'].values()) and b['native_trace_integrity']['verified']
        assert all(sha(p)==h for p,h in pins.items()) and sha(best['path'])==best['sha256']
        report.update(phase='completed',completed=True,repeated_action_excess=sum(v-1 for v in repeated.values()),
                      source_count=c.source_count,source_seconds=c.source_seconds)
    except BaseException as error:
        report.update(phase='failed',completed=False,failure=repr(error),traceback=traceback.format_exc(),not_a_defeat=True)
        raise
    finally:
        if b is not None:report.update(cleanup=b.get('cleanup'),native_trace_integrity=b.get('native_trace_integrity'),native_speed=b.get('speed_observation'))
        report.update(finished=time.time(),counts=dict(counts),opcodes=dict(ops),arguments=dict(symbols),
                      execution_task_history=tasks.history,barracks_match_limit=tasks.barracks_limit)
        timeline.finish(terminal);write_json(output/'RESULT.json',report)
        from .review_rts_match_v1 import review
        review(output)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training',required=True);p.add_argument('--output',required=True)
    p.add_argument('--candidate',action='store_true');p.add_argument('--natural',action='store_true')
    p.add_argument('--lane',type=int,default=0);p.add_argument('--seconds',type=int,default=1800,help='start inactivity monitoring after this many wall seconds; never a match time limit');p.add_argument('--speed',type=int,default=8)
    p.add_argument('--temperature',type=float,default=.6);p.add_argument('--actor-temperature',type=float,default=.8)
    p.add_argument('--seed',type=int,default=20261026);run(p.parse_args())
