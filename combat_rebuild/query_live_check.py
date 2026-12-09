"""Bounded, explicitly scripted live information-interface verification.

No tactical commands, model performance or expert-query labels are produced.
"""
import argparse,json,os,threading,time,traceback
from pathlib import Path
from types import SimpleNamespace
import psutil
from .compact import W,sha,write_json
from .backend import open_match
from .query_online import QueryCapture
from .query_input import Request
from model_terminal_v117 import finish_or_validate_poll
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import verify_roles
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer


def run(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);b=None
    report=dict(started=time.time(),pid=os.getpid(),scripted_interface_check=True,model_combat_test=False,
                tactical_commands=0,training_sample=False,queries=[])
    args=SimpleNamespace(speed=1,lane=0,output=output,native_ready=W/'fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json',
        diagnostic=True,release_receipt=None,commander_mode='ordinary_available',collection_only=False,takeover_candidate=False,takeover_dev=False,
        collector='fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector')
    pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}
    try:
        with open_match(args) as b:
            token=b['attachment']['channel'].expected_session_token
            initial=fresh_observer(b['adapter'],b['session'],expected_token=token);roles=verify_roles(initial.players)
            report['actual_players']=initial.players
            own=next(p for p in initial.players if p['player_id']==roles['model_player_id'])
            assert own['human'] and own['ai_is_ai_player'] is False and own['ai_enabled'] is False
            sampler=b['attachment']['sampler'];stop=threading.Event()
            def record(kind,**value):
                with (output/'EVENTS.jsonl').open('a',encoding='utf8') as s:s.write(json.dumps(dict(kind=kind,**value))+'\n')
            def poll(timeout):
                result=b['adapter'].poll(b['session'],b['request'],1,float(timeout),stop)
                return finish_or_validate_poll(result,adapter=b['adapter'],session=b['session'],request=b['request'],stop_event=stop,
                    sampler=sampler,token=token,roles=roles,initial=initial,record=record)
            bound=dict(b,output=output,episode_token=token,process_create_time=psutil.Process(b['session'].pid).create_time(),
                       sampler=sampler,channel=b['attachment']['channel'],poll=poll)
            c=QueryCapture(bound);c.bind_owner(initial.players,pins)
            value=c.observe_basic();assert value is not None
            basic,terrain,source=value
            assert not any(f['domain'] in ('unit_health','unit_members','abilities_upgrades','technology_commander') for f in basic['facts'])
            write_json(output/'BASIC_INPUT.json',basic)
            own_units=[x for x in basic['bindings']['candidates'] if x['known_relation']=='own']
            squad=next(x for x in own_units if x['kind']=='squad')
            hq=next(x for x in own_units if x['kind']=='entity' and 'hq' in x.get('blueprint',''))
            requests=[Request('unit_details',squad['subject']),Request('technology',squad['subject']),
                      Request('production',hq['subject']),Request('skills',squad['subject']),
                      Request('commander','own_commander'),Request('catalogue','abilities:294')]
            for request in requests:
                c.queries.begin_decision();obs,response=c.request_information(request)
                report['queries'].append(dict(request=request.__dict__,status=response['status'],
                    facts=len(response.get('facts',[])),options=response.get('options',{}),
                    wall_seconds=response.get('wall_seconds'),game_seconds=response.get('game_seconds'),
                    completed_tick=response['completed_tick'],pending=response.get('normal_selection_pending')))
                write_json(output/(request.kind+'_INPUT.json'),obs);write_json(output/'PROGRESS.json',report)
            details=c.queries.memory[('unit_details',squad['subject'])]
            assert any(f['field']=='health_fraction' and f['knowledge']=='current' for f in details['facts'])
            assert c.queries.memory[('production',hq['subject'])]['options'].get('produce')
            assert c.queries.memory[('catalogue','abilities:294')]['public']
            report['basic_withheld_details']=True;report['requested_health_returned']=True
            report['automatic_menu_rotation_disabled']=True;report['completed']=True
        assert all(b['cleanup'].values()) and b['native_trace_integrity']['verified']
        assert all(sha(p)==h for p,h in pins.items())
    except BaseException as error:
        report.update(completed=False,failure=type(error).__name__+': '+str(error),traceback=traceback.format_exc());raise
    finally:
        if b:report.update(cleanup=b.get('cleanup'),native_trace_integrity=b.get('native_trace_integrity'))
        report['finished']=time.time();write_json(output/'RESULT.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args().output)
