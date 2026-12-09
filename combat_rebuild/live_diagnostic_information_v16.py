"""Bounded real model control, full actions, easy opponent and no fallback.

Short checks are explicitly censored diagnostics, not wins or losses. Natural
games use the same policy and owner/easy-AI proof. All training data is retained.
"""
import argparse,gzip,hashlib,json,os,threading,time,traceback
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
from collections import Counter
from .compact import W,O,canonical,encode,sha,write_json
from .runtime_execution_gate_v2 import validate as validate_sampling_audit
import torch,psutil
from .policy_information_v5 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA,encode_inputs,verify_parameter_separation
from .information_selector_v7 import InformationSelector
from .learning_execution_v2 import predict
from .construction_tasks_v2 import ConstructionTasks
from .actions_public_capture_v2 import bind
from .alignment import relevant_input_gaps
from .query_online_v6 import QueryCapture
from .backend_construction_v3 import open_match
from model_capture_v109 import NaturalTerminal
from model_terminal_v117 import finish_or_validate_poll
from ai_live_ui_replayer_v102 import append_original,digest
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import submit,verify_roles
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer,natural_result,observed_effect


def load_checkpoint(training):
    training=Path(training);result=json.loads((training/'RESULT.json').read_bytes())
    assert result['completed'] and result['from_scratch_initialization_in_lineage'] and not result['old_prereset_weights_loaded']
    assert result['independent_models']
    sampling_evidence=validate_sampling_audit(training)
    best=result['checkpoint'];path=Path(best['path']);assert sha(path)==best['sha256'] and best['reloaded_exact']
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['schema']==SCHEMA and state['manifest_sha256']==sha(training/'MANIFEST.json')
    assert state['catalogue_sha256']==sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json'))
    manifest=json.loads((training/'MANIFEST.json').read_bytes())
    for source,expected in manifest['source_pins'].items():assert sha(source)==expected
    contract=EncoderContract();contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories'])
    assert contract.symbols==state['symbols']
    selector=InformationSelector(state['symbols'],state['blueprints'],width=state['selector_width'],content_width=state['width'])
    model=CombatPolicy(contract,state['width']);selector.load_state_dict(state['information'],strict=True);model.load_state_dict(state['combat'],strict=True)
    selector.configure_sampling(temperature=1.,seed=20261020)
    verify_parameter_separation(selector,model)
    assert all(torch.isfinite(p).all() for m in (selector,model) for p in m.parameters())
    device='cpu' # Same tested inference path; keep the GPU available for the game.
    return model.to(device).eval(),selector.to(device).eval(),contract,None,device,best


def run(options):
    assert 0<options.seconds<=120 and not options.natural, 'bounded diagnostic only; no long game or qualification override'
    sampling_evidence=validate_sampling_audit(options.training,temperature=options.temperature,actor_temperature=options.actor_temperature,seed=options.seed,query_temperature=options.query_temperature,query_seed=options.query_seed)
    output=Path(options.output);output.mkdir(parents=True,exist_ok=False);(output/'inputs').mkdir()
    torch.set_num_threads(2)
    model,selector,contract,public,device,best=load_checkpoint(options.training)
    tasks=ConstructionTasks(contract.catalogue.symbols)
    pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}
    torch.manual_seed(options.seed)
    generator=torch.Generator(device=device).manual_seed(options.seed)
    counts=Counter();ops=Counter();args_count=Counter();repeated=Counter();pending=[];b=c=None;terminal=None
    report=dict(bounded_failure_analysis=True,not_eight_game_acceptance=True,training_qualification=json.loads((Path(options.training)/'RESULT.json').read_bytes())['short_test_eligible'],schema='model_with_optional_base_construction_execution_v16',execution_scripts_enabled=True,barracks_once_per_match=True,placement_and_builder_reservation_are_script_assisted=True,sampling_audit=sampling_evidence,started=time.time(),pid=os.getpid(),checkpoint=best,
        source_pins=pins,learned_policy=True,independent_information_model=True,scripted_tactics=False,optimizer_steps=0,delete_data=False,
        budget_seconds=options.seconds,natural_game_requested=options.natural,requested_native_speed=options.speed,
        inference_temperature=options.temperature,actor_temperature=options.actor_temperature,sampling_seed=options.seed,
        query_temperature=options.query_temperature,query_sampling_seed=options.query_seed,inference_actor_selected_by_model=True,demonstrated_actor_override=False,
        global_complete_claimed=False,phase='starting')
    def record(kind,**value):append_original(output/'MODEL_ACTIONS.jsonl',dict(kind=kind,at=time.time(),**value))
    def progress():write_json(output/'PROGRESS.json',dict(report,counts=dict(counts),opcodes=dict(ops),arguments=dict(args_count),updated=time.time()))
    args=SimpleNamespace(speed=options.speed,lane=options.lane,output=output,
        native_ready=W/'fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json',diagnostic=True,
        release_receipt=None,commander_mode='ordinary_available',collection_only=False,takeover_candidate=False,takeover_dev=False,
        collector='fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector')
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
            c=QueryCapture(bound);started=time.monotonic();last_sequence=-1;input_number=0
            try:
                c.bind_owner(initial.players,pins);report['phase']='model_control'
                while time.monotonic()-started<options.seconds:
                    if (output/'STOP').exists() or (output.parent/'STOP').exists():
                        report['explicit_stop']=True;break
                    sample=c.sample('model_control_tick');counts['callbacks']+=1;row=sample['row']
                    for task_event in tasks.observe(row):record('execution_task_state',**task_event)
                    for action,prior,ack in pending[:]:
                        effect=observed_effect(prior,row,action)
                        if effect['native_change_observed']:
                            counts['observed_nonexclusive_changes']+=1
                            record('observed_change',action=asdict(action),ack=ack,callback_sequence=row['seq'],effect=effect)
                            pending.remove((action,prior,ack))
                        elif row['own_auxiliary']['game_time']-prior['own_auxiliary']['game_time']>=120:pending.remove((action,prior,ack))
                    value=c.observe_basic();source=c.latest;counts['input_observations']+=1
                    if value is None:counts['missing_required_input']+=1;progress();continue
                    frame,terrain,source=value
                    c.queries.begin_decision()
                    for query_step in range(c.queries.max_queries):
                        frame=c.queries.observation()
                        request,query_trace=selector.choose(frame)
                        qraw=encode(frame);qpath=output/'inputs'/f'{input_number:06d}.json.gz';input_number+=1
                        qpath.write_bytes(gzip.compress(qraw,compresslevel=1,mtime=0))
                        record('model_query_choice',input_file=str(qpath),input_sha256=hashlib.sha256(qraw).hexdigest(),
                               request=None if request is None else request.__dict__,query_trace=query_trace)
                        if request is None:break
                        frame,response=c.request_information(request);counts['information_queries']+=1
                        record('information_query_result',response=response)
                    frame=c.queries.observation();source=c.latest
                    x,public=encode_inputs(contract,selector,frame,terrain,device)
                    for task_event in tasks.observe(source.observer_row):record('execution_task_state',**task_event)
                    x['_reserved_builders']=set(tasks.jobs)
                    x['_script_forbidden_construct_symbols']=tasks.forbidden_construct_symbols
                    counts['complete_inputs' if frame['input_complete'] else 'explicit_partial_inputs']+=1
                    raw=encode(frame);path=output/'inputs'/f'{input_number:06d}.json.gz';input_number+=1
                    with path.open('xb') as stream:stream.write(gzip.compress(raw,compresslevel=1,mtime=0))
                    begin=time.time();decision,head_trace=predict(model,x,public,owner=roles['model_player_id'],temperature=options.temperature,generator=generator,actor_temperature=options.actor_temperature)
                    event=dict(input_file=str(path),input_sha256=hashlib.sha256(raw).hexdigest(),completed_tick=frame['completed_tick'],
                        native_sequence=None if source.frame is None else source.frame['sequence'],input_source_kind='authenticated_callback' if source.frame is None else 'authenticated_callback_and_ui',input_completed_at=source.after['after'],prediction_started=begin,
                        prediction_finished=time.time(),prediction=decision,head_trace=head_trace,input_complete=frame['input_complete'])
                    assert source.after['after']<=begin;counts['predictions']+=1
                    if decision is None:record('no_legal_binding',**event);progress();continue
                    actor=next((a for a in frame['bindings']['candidates'] if a['runtime_id']==decision['actor_id'] and a['known_relation']=='own'),None)
                    # Query mode allows acting without opening unit details.
                    # Owner/FOW/current pointer and native legality remain strict.
                    gaps=relevant_input_gaps(frame,None)
                    if gaps:counts['actor_input_rejected']+=1;record('actor_input_rejected',gaps=gaps,**event);progress();continue
                    try:
                        execution_decision,script_proof=tasks.prepare(decision,source.observer_row,roles,b['attachment']['channel'])
                        event.update(executed_decision=execution_decision,execution_script=script_proof)
                        action,context,transport=bind(execution_decision,source.observer_row,roles,contract.catalogue.symbols)
                    except (ValueError,KeyError,TypeError) as error:
                        counts['binding_rejected']+=1;record('binding_rejected',reason=str(error),**event);progress();continue
                    emit_state,emit_tick=sampler.completion_probe()
                    if emit_state!=0 or type(emit_tick) is not int or not 0<emit_tick-frame['completed_tick']<=128:
                        counts['stale_input_rejected']+=1;record('stale_input_rejected',emit_state=emit_state,emit_tick=emit_tick,**event);progress();continue
                    counts['attempted']+=1;ops[str(decision['opcode'])]+=1;args_count[str(decision.get('argument_symbol'))]+=1
                    repeated[digest(asdict(action))]+=1
                    event.update(action=asdict(action),transport=transport,emit_before_tick=emit_tick)
                    try:ack=submit(b['attachment']['channel'],action,context)
                    except Exception as error:
                        counts['native_unconfirmed']+=1;record('native_unconfirmed',reason=str(error),**event)
                        task_event=tasks.unconfirmed(execution_decision,source.observer_row,script_proof,error)
                        if task_event:record('execution_task_state',**task_event)
                        progress();continue
                    counts['acknowledged']+=1;record('model_command_ack',ack=ack,exclusive_effect_proved=False,**event)
                    task_event=tasks.acknowledged(execution_decision,source.observer_row,script_proof)
                    if task_event:record('execution_task_state',**task_event)
                    pending.append((action,source.observer_row,ack));progress()
                if terminal is None:report.update(censored=True,outcome=None,reason='explicit_stop_or_bounded_diagnostic_budget',not_a_defeat=True)
            except NaturalTerminal:
                obs=bound['terminal_observation'];terminal=natural_result(obs,roles,model_acknowledgements=counts['acknowledged'],
                    sampled_frames=counts['callbacks'],roles_unchanged=True,native_poll_terminal=True)
                report.update(terminal=terminal,natural_terminal_observation=asdict(obs));record('natural_terminal',**terminal)
        assert all(b['cleanup'].values()) and b['native_trace_integrity']['verified']
        assert all(sha(p)==h for p,h in pins.items()) and sha(best['path'])==best['sha256']
        report.update(phase='completed',completed=True,source_count=c.source_count,source_seconds=c.source_seconds,
            repeated_action_excess=sum(v-1 for v in repeated.values()),ack_is_not_combat_acceptance=True)
    except BaseException as error:
        report.update(phase='failed',completed=False,failure=type(error).__name__+': '+str(error),traceback=traceback.format_exc(),not_a_defeat=True)
        raise
    finally:
        if b is not None:report.update(cleanup=b.get('cleanup'),native_trace_integrity=b.get('native_trace_integrity'),native_speed=b.get('speed_observation'))
        report.update(finished=time.time(),counts=dict(counts),opcodes=dict(ops),arguments=dict(args_count),execution_tasks_remaining=tasks.jobs,execution_task_history=tasks.history,barracks_match_limit=tasks.barracks_limit)
        write_json(output/'RESULT.json',report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training',required=True);p.add_argument('--output',required=True)
    p.add_argument('--lane',type=int,default=0);p.add_argument('--seconds',type=int,default=120);p.add_argument('--speed',type=int,default=1);p.add_argument('--natural',action='store_true')
    p.add_argument('--temperature',type=float,default=.6);p.add_argument('--actor-temperature',type=float,default=.8);p.add_argument('--seed',type=int,default=20261020)
    p.add_argument('--query-temperature',type=float,default=1.);p.add_argument('--query-seed',type=int,default=20261020)
    run(p.parse_args())
