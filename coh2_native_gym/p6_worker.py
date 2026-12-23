"""One private desktop and one authenticated, windowed process per match."""
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import _winapi

from p6_roster import ROOT, HOSTS, SOFT, MAPS, CODES, bind, gym, hashed, need, physical, request, validate
from p6_convert import weights
import isolated_stage as iso
import p6_scar
from promoter_coh2.event_sampler import WorldStateReader

BRIDGE = ROOT/'hook/build/p6/bin/Release/coh2_fastsim_bridge.dll'
IMAGE = 'b17936071ba635a290f51ea7b7cb9251dd5aa4528196b6569ff724050f7c5670'
TEMPS=(.65,.50,.60,.35)


def read(path):
    return path.read_text('utf8',errors='replace') if path.is_file() else ''


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')


def verify_world(d,st):
    need(st and st.mode_ready and not st.read_only_observer and st.ticket_target==500
         and st.mode=='victory_point' and tuple(st.initial_tickers[:2])==(500,500)
         and st.starting_positions=='fixed' and st.starting_resources=='standard' and st.fog_of_war=='standard'
         and not st.outbound_game_command_attempts and not st.outbound_game_commands_executed,'match settings')
    return bind(d,st.players)


def effects(log,pid):
    """Corroborate receipts against later owned squads and point events."""
    from collections import defaultdict,deque
    queue=defaultdict(deque)
    commands={}
    produced=captures=0
    for line in log.splitlines():
        prod=re.search(r'PROD_SENT t=([\d.]+) bp=(\w[\w-]*) eid=\d+ call=true spent=([\d.]+)',line)
        squad=re.search(r'UNIT_SEEN t=([\d.]+) sid=\d+ bp=(\w[\w-]*)',line)
        order=re.search(r'P6_SENT frame=(\d+) op=CAP actor=(\d+) target=(\d+)',line)
        point=re.search(r'P6_CAPTURE frame=(\d+) pid=(\d+) sid=(\d+) eid=(\d+)',line)
        if prod and float(prod[3])>0:
            queue[prod[2]].append(float(prod[1]))
        if squad:
            times=queue[squad[2]]
            if times and times[0]<float(squad[1]):
                times.popleft()
                produced+=1
        if order:
            commands[order[2],order[3]]=int(order[1])
        if point:
            need(int(point[2])==pid and commands.get((point[3],point[4]),10**9)<int(point[1]),
                 'unattributed capture')
            captures+=1
    return dict(production_matches=produced,capture_events=captures)


def proof(d,r,log,policy):
    need('offline boundary sockets=1 http=1 extracted_entry=1' in log,'offline isolation')
    need('FATAL_' not in log and ' ERR:' not in log and 'fallback fresh' not in log,'SCAR or model error')
    gen=r['gen']
    need(log.count(f'hot-loaded model={policy} fac={HOSTS.index(d["host"])} gen={gen}')==1
         and log.count('hot-loaded model=')==1 and log.count(f'GYM_TRAJ_COMMIT ep=1 gen={gen}')==1
         and log.count(f'GYM_POLICY explore={int(r["explore"])} ')==1,'policy or V6 proof')
    pid=r['binding']['own'][0]
    races=validate(d)
    mask=f'{(1<<len(races))-2:x}'
    need(f'P6 restore=1 chosen={mask} accepted={mask} sites=3' in log and
         f'P6_BOUND own={pid} digest={d["digest"]}' in log and
         f'roster={"".join(map(CODES.get,races))} digest={d["digest"]}' in log,'bootstrap')
    for i,name in enumerate(races[1:],1):
        need(log.count(f'P6 native slot={i} candidate={name} found=1 accepted=1')==1,'native rejection')
        need(log.count(f'P6_SET slot={i} race={name} requested={d["levels"][i]}')==1,'slot setup')
    need(log.count('P6_PLAYER slot=')==len(races),'incomplete SCAR audit')
    for ident,(slot,team,race,h,level) in r['binding']['identities'].items():
        tag=f'P6_PLAYER slot={slot} pid={ident} team={team} race={race} human='
        tag+='true ai=false enabled=false' if h else 'false ai=true enabled=true'
        tag+=f' requested={level} actualDiff={level}'
        need(log.count(tag)==1,tag)
    for key in ('P6_WIRE','P6_END'):
        lines=re.findall(key+r' (.+)',log)
        need(len(lines)==1,key)
        r[key]={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',lines[0])}
    a,b=r['P6_WIRE'],r['P6_END']
    need(a['frames']==b['frames'] and not a['failed'] and not b['ally_cmd_blocked'],'wire/ownership')
    r['prod_requests']=log.count(' op=PROD actor=')
    r['cap_requests']=log.count(' op=CAP actor=')
    r['units_seen']=log.count('UNIT_SEEN t=')
    r.update(effects(log,pid))
    need(r['P6_END']['captures']==r['capture_events'],'capture accounting')


def play(task,out,job,r):
    d=task['roster']
    races=validate(d)
    host=d['host']
    soft=task.get('soft') or SOFT[len(races)//2]
    hard=task.get('hard') or soft*2
    need(0<soft<hard,'timeout limits')
    req=request(d,hard)
    bridge=BRIDGE
    expected=task['dll']
    need(hashed(bridge.read_bytes())==expected and hashed((iso._seed(True)/'engine/Coh2Battle.exe').read_bytes())==IMAGE,
         'unrecognized executable')
    policy=job/'model.bin'
    shutil.copyfile(task['model'],policy)
    r.update(gen=weights(policy,host,d['active_per_team'],task['sha']),model_sha=task['sha'],bridge=expected,explore=task['explore'],
             roster=d,soft=soft,hard=hard,extended=False,auth=0,observations=0)
    traj=job/'traj'
    traj.mkdir()
    script=job/'promoter_session.lua'
    script.write_text(gym._render_hosted_match_lua(req),encoding='utf8',newline='\n')
    for k in list(os.environ):
        if k.startswith(('COH2_','COH2AILAB_','PROMOTER_')):
            del os.environ[k]
    os.environ.update(COH2_LOOP_LOCAL_PARTY='1',COH2_LOOP_LOCAL_ONLY='1',COH2_LOOP_OFFLINE='1',
        COH2_FASTSIM_BURST='8',COH2_FASTSIM_NOSLEEP='1',COH2_FASTSIM_LOG=str(job/'perf.log'),
        COH2_GYM_MODEL_PATH=str(policy),COH2_GYM_TRAJ_DIR=str(traj),COH2_GYM_FACTION=host,
        COH2_GYM_DIFF='3',COH2_GYM_MAP_IDX=str(MAPS.index(d['map_id'])),COH2_GYM_WORKER_ID='0',
        COH2_GYM_EXPLORE=str(int(task['explore'])),COH2_GYM_SEED=str(d['policy_seed']),
        PROMOTER_FOW_PROBE='0',COH2_GYM_ARCHIVES=str(job/'Archives'),TMP=str(job),TEMP=str(job),
        COH2AILAB_LOG_DIR=str(job))
    for name,val in zip(('MAC','MIC','PT','GATE'),TEMPS):
        os.environ['COH2_GYM_TEMP_'+name]=str(val)
    os.environ.update(COH2_P6_SCHEMA=d['schema'],COH2_P6_SCENARIO=d['scenario'],COH2_P6_DIGEST=d['digest'],
                      COH2_P6_SLOTS=''.join(map(CODES.get,races)),COH2_P6_DIFFS=d['levels'])
    tempfile.tempdir=str(job)
    scar=job/'seat.scar'
    p6_scar.build(scar,d)
    r['catalog']=hashed(p6_scar.CATALOG.read_bytes())
    _winapi.CreateJunction(str(iso.ARCHIVES),str(job/'Archives'))
    root=job/f'stage_{os.getpid()}'
    user=root/'user'
    block=user/'playback/temp.rec/no_recording'
    sess=None
    raw=job/'bridge.log'
    try:
        info=iso.stage_private(root,scar,True)
        iso.select_duel_faction(root,host)
        gym.register_battle_build(info)
        need(info['battle_sha256']==IMAGE and re.search(r'setting\s*=\s*"window",\s*value\s*=\s*1,',
             read(user/'configuration_system.lua')),'private build/window')
        block.parent.mkdir(parents=True)
        block.touch()
        cfg=gym.NativeAdapterConfiguration(policy_path=Path(info['authorization']),
            arguments=('-multiple_instances','-userdir',str(user),'-window','-nomovies','-refresh','60')+gym.PRUNE_FLAGS,
            required_steam_launch_options=('-window','-nomovies'),launch_via_steam=False,hook_dll=bridge,
            expected_hook_sha256=expected,control_pipe_prefix='COH2AILAB_LOOP_CTL_',bootstrap_marker_name=gym.CAPABILITY_MARKER_NAME,
            session_scar_path=Path(info['scar']),expected_session_scar_sha256=info['scar_sha256'],
            capability_session_observer=True,session_loop=True,hide_game_window=False,isolate_game_desktop=True,
            visibility_probe_enabled=False,bootstrap_timeout=90.,observer_ready_timeout=15.,bridge_time_scale=1.,
            user_data_root=user,replay_root=user/'playback',game_module_name='Coh2Battle.exe')
        need(cfg.isolate_game_desktop and {'-window','-norender','-nosound','-nospeech','-nospeechcache'}<=set(cfg.arguments),
             'window/audio guard')
        adapter=gym.PinnedNativeRuntimeAdapter(cfg)
        sess=adapter.launch(req,job)
        raw=job/f'coh2_frame_bridge_{sess.pid}.log'
        state=adapter._state(sess)
        r.update(pid=sess.pid,desktop=state.desktop_lease.name,image=IMAGE,scar=info['scar_sha256'])
        need(r['desktop'].startswith('PromoterCoh2_'),'private desktop')
        print(d['episode_id'],sess.pid,r['desktop'],flush=True)
        def authorize():
            need(adapter.authorize(sess).native_path_intact,'native authorization')
            r['auth']+=1
            return time.monotonic()
        authorize()
        boot=adapter.bootstrap(sess,req,script,1)
        need(not boot.failure and boot.start_called, f'bootstrap {boot.failure}')
        last_auth=authorize()
        init=state.observer_initial[1]
        r.update(binding=verify_world(d,init),players=init.players,initial=init.initial_tickers[:2])
        # Some builds flush warnings.log only on exit. Verify as soon as
        # complete rows are available and always require them at commit.
        boot_log=read(user/'warnings.log')
        if boot_log.count('GAME -- AI Player:')>=len(races)-1:
            physical(d,boot_log)
        reader=WorldStateReader(sess.pid,'Coh2Battle.exe')
        start=last_progress=time.monotonic()
        prev=seen=offset=-1
        while True:
            now=time.monotonic()
            need(now-start<hard and block.is_file(),'hard timeout or replay guard')
            if now-start>soft:
                r['extended']=True
            if now-last_auth>=5:
                last_auth=authorize()
            world,tick=reader.stamp()
            if tick>prev:
                prev,last_progress=tick,now
            need(now-last_progress<30,'no tick for 30s')
            if raw.exists():
                with raw.open('rb') as f:
                    f.seek(max(0,offset-32))
                    data=f.read()
                    offset=f.tell()
                need(b'FATAL_' not in data and b' ERR:' not in data and b'GYM_TRAJ_ERROR' not in data,'runtime fault '+str([x[-220:] for x in data.splitlines() if b'FATAL_' in x or b' ERR:' in x][:2]))
            st=adapter.observer_status(sess)
            if st and st.sequence!=seen:
                seen=st.sequence
                need(verify_world(d,st)==r['binding'],'player reassignment')
                r['observations']+=1
                win,reason=st.winner()
                if win is not None:
                    need(win in (1,2) and tuple(st.tickers[:2])!=(0,0),'ambiguous result')
                    r.update(winner=win-1,reason=reason,vp=st.tickers[:2],tick=tick)
                    break
            time.sleep(.12)
        authorize()
        for _ in range(100):
            if 'GYM_TRAJ_COMMIT' in read(raw):
                break
            time.sleep(.05)
    finally:
        try:
            if sess:
                stop=adapter.shutdown(sess)
                r.update(exited=stop.process_exited,isolated=stop.details['game_desktop_isolated'])
                need(r['exited'] and r['isolated'],'shutdown')
        finally:
            log=read(raw) or '\n'.join(read(f) for f in (job/'native_logs').glob('*.log'))
            warnings=read(user/'warnings.log')
            (out/'native.log').write_text('\n'.join(x for x in log.splitlines() if 'token=' not in x and re.search(
                r'P6|GYM_|gym_engine|offline boundary|bootstrap |Game_StartSkirmish|FATAL',x)),encoding='utf8')
            (out/'warnings.txt').write_text('\n'.join(x for x in warnings.splitlines() if re.search(
                r'GAME -- (AI Player|Scenario|Starting mission):|SCAR ERROR|temp\.rec|FATAL',x,re.I)),encoding='utf8')
            r.update(blocker=block.is_file(),rec=sum(x.is_file() for x in job.rglob('*.rec')))
            if root.exists() and (not sess or r.get('exited')):
                iso.clean_private(root)
    need(r['blocker'] and not r['rec'] and re.search(r'GAME -- Scenario: .*\\'+re.escape(d['scenario'])+r'\s*$',warnings,re.M) and 'SCAR ERROR' not in warnings,'scenario / replay')
    r['physical_slots']=physical(d,warnings)
    proof(d,r,log,policy)
    weights(policy,host,d['active_per_team'],task['sha'])
    paths=list(traj.glob('*.traj'))
    need(len(paths)==1 and f'_p{sess.pid}_e0001_' in paths[0].name,'trajectory PID')
    r['traj_sha']=hashed(paths[0].read_bytes())
    paths[0].rename(out/'game.traj')


def main(out):
    out=out.resolve()
    need(out!=ROOT and out.is_relative_to(ROOT) and out.relative_to(ROOT).parts[0].startswith('.gym_pool_p6_'),'job root')
    task=json.loads((out/'task.json').read_text('utf8'))
    job=Path(tempfile.mkdtemp(prefix='.gym_pool_p6_',dir=ROOT)).resolve()
    r={}
    start=time.monotonic()
    try:
        play(task,out,job,r)
        r['passed']=True
    except BaseException as e:
        r.update(error=str(e),passed=False)
        raise
    finally:
        r['seconds']=round(time.monotonic()-start,3)
        if (job/'Archives').is_junction():
            (job/'Archives').rmdir()
        if job.parent==ROOT and job.name.startswith('.gym_pool_p6_') and ('pid' not in r or r.get('exited')):
            shutil.rmtree(job)
        r['clean']=not job.exists()
        save(out/'result.json',r)
        need(r['clean'],'private stage cleanup')


if __name__=='__main__':
    main(Path(sys.argv[1]))

