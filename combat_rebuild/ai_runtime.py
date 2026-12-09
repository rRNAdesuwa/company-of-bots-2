"""Root-invoked one-lifetime real 2-AI collection. No learner or launch at import."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import re
import sys
import threading
import time

HERE=Path(__file__).resolve().parents[1]/'audit/training_request_20261012'
WORKSPACE=HERE.parents[1]
CODE=WORKSPACE/'fresh_start_20261006_trial'
TOOLCHAIN=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')
DATA=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68')
ROOT=DATA/'diagnostics/combat_rebuild_20261016/standard_collection'
sys.path[:0]=[str(HERE),str(WORKSPACE),str(TOOLCHAIN/'src'),str(TOOLCHAIN/'tools')]


def require(value,message):
    if not value:raise ValueError(message)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


from ai_io_v98 import save


def private_output(value):
    from fresh_start_20261006_trial.learner.human_input_v68.private_files import check_private
    path=check_private(value)
    require(path.parent.parent==ROOT and re.fullmatch(r'lane_0[0-7]',path.parent.name) and re.fullmatch(r'episode_[0-9]{3}',path.name),'exact V94 collection episode namespace required')
    require(not (path/'LIVE_AI_LIFECYCLE_V90.json').exists() and not (path/'physical_instance').exists(),
            'new private AI lifetime required; never reuse')
    return path


def real_roles(players,observer):
    from collect_spectator_loop import roster_proved
    require(roster_proved(players),'real two Standard AI plus sanitized human roster required')
    own=[p for p in players if p['race']=='soviet' and p['ai_is_ai_player'] is True]
    enemy=[p for p in players if p['race']=='german' and p['ai_is_ai_player'] is True]
    require(len(own)==len(enemy)==1 and own[0]['player_id']==observer,'unique actual Soviet AI FOW owner required')
    return dict(observer_player_id=observer,observer_player_index=own[0]['index'],
        model_player_id=observer,model_player_index=own[0]['index'],
        model_team=own[0]['team_zero_based']+1,enemy_player_id=enemy[0]['player_id'],
        enemy_player_index=enemy[0]['index'],enemy_team=enemy[0]['team_zero_based']+1,
        own_role=dict(own[0]),enemy_role=dict(enemy[0]),actual_owner_type='enabled_nonhuman_soviet_ai',
        third_human_HUD_used=False,flags_substituted=False)


def completed_rich_row(sampler,channel,*,terminal,observation,report):
    row=getattr(sampler,'last_completed_state_row',None)
    active_sample=observation.get('in_match') is True and observation.get('last_event')=='state_sample'
    if row is None and not terminal and active_sample:
        from promoter_coh2.scar_channel import parse_payload
        detail=dict(sequence=getattr(sampler,'_sequence',None),
            visibility_query_error=getattr(sampler,'visibility_query_error',None),
            last_game_state=getattr(sampler,'last_game_state',None),
            world_ticks=observation.get('world_ticks'),last_event=observation.get('last_event'))
        ack=getattr(channel,'rich_ack',None)
        if ack is not None:
            detail['ack_sequence']=getattr(ack,'sequence',None)
            fields=parse_payload(ack.message,reject_duplicates=True)
            raw=fields.get('aux_observer_error_hex','')
            if raw and len(raw)<=8192 and len(raw)%2==0 and re.fullmatch('[0-9a-fA-F]+',raw):
                detail['observer_error']=bytes.fromhex(raw).decode('utf8',errors='replace')
        report['missing_rich_callback']=detail
        raise ValueError('active sample missing completed rich callback: '+json.dumps(detail,ensure_ascii=False))
    return row


def require_public_vp(info):
    vp=info['domains'].get('public_vp')
    require(isinstance(vp,dict) and vp.get('getter')=='VPTicker_GetTeamTickers' and
            vp.get('available') is True and vp.get('own_team_available') is True,
            'same-ACK public team victory tickers unavailable')
    teams=vp.get('teams');own=vp.get('own_team_id')
    require(type(own) is int and own>=0 and isinstance(teams,list) and 0<len(teams)<=32,
            'public VP team identities unavailable')
    ids=[]
    for team in teams:
        require(isinstance(team,dict) and type(team.get('team_id')) is int and team['team_id']>=0 and
                team.get('available') is True and type(team.get('tickets')) is int and team['tickets']>=0,
                'public VP team ticker invalid')
        ids.append(team['team_id'])
    require(len(ids)==len(set(ids)) and own in ids,'public VP unique-team/own-team mismatch')


def attach_rich_probe(adapter,session,owner):
    """Preserve original strict v4 parser and sampler; add same-ACK JSON only."""
    from promoter_coh2.scar_channel import CapabilityScarChannel,parse_payload
    state=adapter._state(session);sampler=state.samplers[1]
    require(sampler._sequence==0,'rich attachment must precede all sampling')
    class RichAIChannel(CapabilityScarChannel):
        def checked(self,command,**kwargs):
            require(command in ('GET_VISIBILITY','PING','UI_SELECTION_CAPABILITY_V90','UI_CLEAR_SELECTION_V90','UI_SELECT_ENTITY_V90','UI_SELECT_SQUAD_V90'),'V90 collector allows only reads and ordinary UI selection')
            ack=super().checked(command,**kwargs)
            if command=='GET_VISIBILITY':self.rich_ack=ack
            return ack
        def visibility(self,points,*,observer_player_id,timeout=30.):
            self.rich_ack=None
            flags=super().visibility(points,observer_player_id=observer_player_id,timeout=timeout)
            require(self.last_auxiliary.get('available') is True and self.rich_ack is not None,
                    'original real AI resource/visibility proof failed')
            fields=parse_payload(self.rich_ack.message,reject_duplicates=True)
            raw=fields.get('aux_information_hex','')
            require(0<len(raw)<=2*1048576 and re.fullmatch('[0-9a-f]+',raw) and len(raw)%2==0,
                    'real AI same-ACK rich information missing')
            info=json.loads(bytes.fromhex(raw))
            require(info.get('schema')=='real_ai_player_information_v85' and
                    info.get('observer_player_id')==owner and
                    info.get('game_time')==self.last_auxiliary['game_time'] and
                    isinstance(info.get('domains'),dict),'real AI rich owner/clock/schema differs')
            require_public_vp(info)
            self.last_auxiliary['player_information']=info
            self.last_auxiliary['runtime_application']={k:fields.get(k) for k in
                ('aux_human_sim_multiplier','aux_human_engine_rate','aux_human_rate_applied')}
            return flags
    channel=RichAIChannel(state.executable.parent,session_token=adapter._observer_token(state),
        ack_path=adapter.configuration.user_data_root/'__promoter_capability_ack.txt')
    def ended():
        try:return sampler.completion_probe()[0]!=0
        except (OSError,ValueError):return True
    channel.visibility_cancelled=ended
    def probe(points):
        flags=channel.visibility(points,observer_player_id=owner)
        return flags,dict(channel.last_census),dict(channel.last_auxiliary)
    sampler.visibility_probe=probe
    return sampler,channel


def make_ai_backend(output,candidate,*,lane=0):
    from ai_live_ui_scar_v90 import compose_scar
    from fresh_start_20261006_trial.evaluation.private_stage_player_view_v23 import make_adapter,stage_battle_instance
    from promoter_coh2.battle_runtime import register_battle_build
    from promoter_coh2.native_adapter import PinnedNativeRuntimeAdapter
    from spectator_probe import build_request,_render_hosted_match_lua
    options=SimpleNamespace(lane=lane,batch_root=output,battle_root=output/'physical_instance',
        map='across_the_rhine_2v2',tickets=500,speed=16.,engine_threads=2,full_actions=False,
        human_vs_ai=False,target_observation=True,observer_player_id=None,observer_faction='soviet',
        bootstrap_timeout=75.,episode_timeout=0.,isolate_game_desktop=True,export_replay=False,
        private_passive_bridge_selection=None,private_passive_bridge_retired=True)
    original=make_adapter(options)
    text,receipt=compose_scar();scar=output/'live_ai_combined_v90.scar';scar.write_text(text,encoding='utf8')
    policy=json.loads((TOOLCHAIN/'config/local_authorization.json').read_bytes())
    manifest=stage_battle_instance(Path(policy['game_executable']).parent,options.battle_root,scar,
                                  engine_threads=2,human_vs_ai=False)
    register_battle_build(manifest)
    configuration=replace(original.configuration,session_scar_path=Path(manifest['scar']),
        expected_session_scar_sha256=manifest['scar_sha256'],hook_dll=Path(candidate['hook_dll']),expected_hook_sha256=candidate['hook_sha256'])
    adapter=PinnedNativeRuntimeAdapter(configuration)
    request=build_request(options)
    request=replace(request,runtime=replace(request.runtime,disable_rendering=True,suppress_present=True,capture_frames=False))
    require(request.is_spectator and request.runtime.speed==16,'real spectator 16x collection required')
    active=[s for s in request.lobby.slots if s.controller=='computer']
    require(len(active)==2 and all(s.difficulty=='standard' for s in active), 'demonstrations require standard versus standard')
    require(request.lobby.starting_resources=='standard' and request.lobby.fog_of_war=='standard',
            'demonstrations require standard resources and fog of war')
    receipt['requested_combatants']=[asdict(s) for s in active]
    receipt['starting_resources']=request.lobby.starting_resources
    receipt['fog_of_war']=request.lobby.fog_of_war
    script=output/'promoter_session.lua';script.write_text(_render_hosted_match_lua(request),encoding='utf8')
    receipt.update(bridge=str(configuration.hook_dll),bridge_sha256=digest(configuration.hook_dll),
        expected_bridge_sha256=configuration.expected_hook_sha256,manifest_path=str(options.battle_root/'manifest.json'))
    require(receipt['bridge_sha256']==receipt['expected_bridge_sha256'],'validated loop bridge changed')
    return adapter,request,script,receipt


@contextmanager
def open_ai_match(args):
    """Yield a mapping; poll persists raw state/ACKs and native terminal REC."""
    import psutil
    from fresh_start_20261006_trial.learner.human_input_v68.private_files import copy_profile
    from fresh_start_20261006_trial.learner.human_input_v68.startup_lease import StartupLease
    from fresh_start_20261006_trial.evaluation.frontend_account_gate_v17 import snapshot_log,inspect_log,LIMIT
    from live_speed_receipt_v97 import verify_native_speed
    from collect_spectator_loop import confirm_pending_sampling_boundary
    output=private_output(args.output);output.mkdir(parents=True,exist_ok=True)
    require(args.speed==16 and type(args.lane) is int and args.lane in range(8), 'native16x lane0..7 required')
    require(output.parent.name==f'lane_{args.lane:02d}', 'lane namespace mismatch')
    existing={p.pid:p.create_time() for p in psutil.process_iter() if p.name().lower() in ('coh2battle.exe','reliccoh2.exe')}
    cleanup=dict(private_native_gone=False,ports_released=False,loose_files_restored=False)
    report=dict(schema='real_ai_live_ui_lifecycle_v90',stage='staging',started_at=time.time(),
        output=str(output),requested_native_speed=16,existing_native_lifetimes=existing,
        cleanup=cleanup,model_or_optimizer_loaded=False,raster_input=False,third_human_HUD_used=False)
    report_path=output/'LIVE_AI_LIFECYCLE_V90.json';adapter=session=None;ctime=None;bound=None
    locks=DATA/'locks';locks.mkdir(parents=True,exist_ok=True)
    lease=StartupLease(locks/'frontend_bootstrap_v81.lock',output/'FRONTEND_STARTUP_LEASE_V81.json',
                       lane=args.lane,stop_paths=(output/'STOP',output.parent/'STOP',ROOT/'STOP',DATA/'STOP'),timeout_seconds=900)
    os.environ.update(COH2_NATIVE_CONTROL_RECEIPTS=str(output/'control_receipts.jsonl'),
        PROMOTER_FOW_PROBE='1',PROMOTER_FOW_OBSERVER_PLAYER_ID='auto',PROMOTER_FOW_OBSERVER_FACTION='soviet',
        COH2_TERMINAL_ARCHIVE_DIAGNOSTICS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        adapter,request,script,receipt=make_ai_backend(output,args.candidate,lane=args.lane)
        report['backend']=receipt;report['profile']=copy_profile(adapter.configuration.user_data_root)
        save(report_path,report);lease.acquire();lease.phase('before_native_launch')
        baseline=snapshot_log(adapter.configuration.user_data_root/'warnings.log')
        session=adapter.launch(request,output);native=psutil.Process(session.pid);ctime=native.create_time()
        require(session.pid not in existing,'must own a newly launched private native process')
        report.update(session=asdict(session),create_time=ctime,executable=native.exe(),stage='authorization')
        print(json.dumps(dict(pid=session.pid,output=str(output),stage='authorization',speed=16)),flush=True)
        lease.phase('native_launched',native_pid=session.pid,create_time=ctime);save(report_path,report)
        auth=adapter.authorize(session);report['authorization']=asdict(auth)
        require(auth.native_path_intact,'native authorization failed')
        # The original real-AI collector proceeds from SteamAPI authorization
        # to its actual roster/bootstrap proof. The human loadout ItemPrices
        # gate is not its prerequisite. Retain observed online state honestly.
        account=dict(required_for_real_ai_bootstrap=False,online_completion_claimed=False,
            startup_contract='original_collect_spectator_loop_native_authorization_then_bootstrap')
        try:
            warnings=adapter.configuration.user_data_root/'warnings.log'
            with warnings.open('rb') as stream:raw=stream.read(LIMIT+1)
            require(len(raw)<=LIMIT,'frontend diagnostic exceeds bounded read')
            captured=output/'FRONTEND_ACCOUNT_DIAGNOSTIC.log';captured.write_bytes(raw)
            account.update(observed=inspect_log(raw,baseline,ctime,adapter.configuration.user_data_root),
                log=str(captured),log_sha256=hashlib.sha256(raw).hexdigest(),
                account_events=[line for line in raw.decode('utf8',errors='replace').splitlines()
                                if 'AET_Login' in line or 'AET_Logout' in line or 'AET_PlatformLogout' in line])
        except (OSError,ValueError) as error:account['diagnostic_unavailable']=str(error)
        report['account_sync']=account
        lease.check_cancelled();report['stage']='bootstrap';save(report_path,report)
        bootstrap=adapter.bootstrap(session,request,script,1);report['bootstrap']=asdict(bootstrap)
        require(not bootstrap.failure and bootstrap.script_loaded and bootstrap.start_called,'real AI bootstrap failed: '+str(bootstrap.failure))
        initial=bootstrap.accepted.get('session_observer') or {}
        observer=bootstrap.accepted.get('resolved_observer_player_id')
        roles=real_roles(initial.get('players',[]),observer);report['roles']=roles
        sampler,channel=attach_rich_probe(adapter,session,observer)
        stop_event=threading.Event();first=last=None
        bound=dict(adapter=adapter,session=session,request=request,roles=roles,observer=observer,
            sampler=sampler,channel=channel,episode=1,episode_token=initial['token'],cleanup=cleanup,
            report=report,output=output,source_scope='actual_soviet_AI_FOW_callback',
            initial_observer=initial,requested_native_speed=16)
        def poll(timeout=.5):
            nonlocal first,last
            require(not any(p.exists() for p in (output/'STOP',ROOT/'STOP',DATA/'STOP')),'explicit stop requested')
            result=adapter.poll(session,request,1,float(timeout),stop_event)
            proof=confirm_pending_sampling_boundary(adapter,session,1,result,initial,report['started_at'])
            if proof is not None:
                report['sampling_boundary']=proof
                require(proof.get('verified') is True,'strict terminal boundary rejected')
            require(not result.failure,'native sample failed: '+str(result.failure))
            observation=asdict(result.observation);wall=time.time()
            require(not observation.get('outbound_game_command_attempts') and not observation.get('outbound_game_commands_executed'),
                    'real AI collector attempted a game order')
            row=completed_rich_row(sampler,channel,terminal=result.terminal,observation=observation,report=report)
            if row is not None:
                aux=row.get('own_auxiliary') or {}
                require(aux.get('available') is True and aux.get('player_information',{}).get('observer_player_id')==observer,
                        'completed sample missing same-AI rich callback')
                last=dict(wall=wall,game=aux['game_time'])
                if first is None:first=dict(last);report['start_world_ticks']=row.get('sample_started_world_ticks',row.get('world_ticks'))
                speed=verify_native_speed(output,session.pid,first,last,requested_speed=16)
                require(speed['verified'],'actual collection16x PID/token ACK missing')
                report['native_speed_proof']=speed
                report['end_world_ticks']=row.get('sample_completed_world_ticks',row.get('world_ticks'))
                report['completed_rich_callbacks']=report.get('completed_rich_callbacks',0)+1
            report['final_observation']={k:v for k,v in observation.items() if k!='entities'}
            with (output/'TIMELINE.jsonl').open('a',encoding='utf8') as f:
                f.write(json.dumps(dict(at=wall,observation=report['final_observation']),ensure_ascii=False)+'\n')
            if result.terminal:
                require(observation.get('terminal_reason')=='natural' and observation.get('winner_team') in (1,2),
                        'natural real AI winner not proved')
                replay=observation.get('replay');require(replay and Path(replay).is_file(),'natural terminal raw REC missing')
                report['terminal_replay']=dict(path=replay,sha256=digest(replay),bytes=Path(replay).stat().st_size)
                report.update(stage='natural_terminal',natural_terminal=True)
                adapter.set_speed(session,1.)
            save(report_path,report)
            return result
        bound['poll']=poll
        lease.phase('ordinary_real_ai_roster_bound',observer_player_id=observer)
        report['stage']='collecting';save(report_path,report);lease.release('real_ai_match_ready')
        yield bound
        require(report.get('natural_terminal') is True,'V90 collection returned without authoritative natural terminal')
    except BaseException as error:
        report.update(stage='failed',failure=type(error).__name__+': '+str(error));raise
    finally:
        if session is not None:
            try:
                stopped=adapter.shutdown(session);report['shutdown']=asdict(stopped)
                cleanup.update(private_native_gone=stopped.process_exited,ports_released=stopped.ports_released,
                               loose_files_restored=stopped.loose_files_restored)
                try:gone=psutil.Process(session.pid).create_time()!=ctime
                except psutil.NoSuchProcess:gone=True
                cleanup['private_native_gone']=bool(cleanup['private_native_gone'] and gone)
            except Exception as error:report['cleanup_failure']=str(error)
        lease.release_after_cleanup(cleanup,native_started=session is not None)
        report['finished_at']=time.time();report['existing_native_lifetimes_not_targeted']=True
        save(report_path,report)
        if session is not None:require(all(cleanup.values()),'owned real AI cleanup incomplete')

