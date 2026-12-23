"""Serial isolated, no-recording integration tests. No visible launch path."""
import sys,os,re,time,json,shutil,tempfile,struct,argparse
sys.dont_write_bytecode=True
from datetime import datetime
from pathlib import Path
from policy import ROOT,BUILD,DLL,sha,weights,require
import safety
from safety import guard,personal,no_games,SEED
from sga import ARCH
import scar
HERE=Path(__file__).resolve().parent
RESULTS=HERE/'evidence'
BRIDGE=DLL.with_suffix('.sha256').read_text().strip()
IMAGE='b17936071ba635a290f51ea7b7cb9251dd5aa4528196b6569ff724050f7c5670'

def compose(file,d,limit,mode,dual,plan):
    import u_scar
    from lupa.lua51 import LuaRuntime
    scar.TRIAL=(plan,limit,d['host'])
    u_scar.build(file,d)
    src=file.read_text('utf8')
    LuaRuntime().compile(src)
    require(src.count('AI_Enable(')==src.count('AI_Enable(CMcpu,false)')<=1 and
            'Gym_Step' in src and 'V2FixtureDecision' in src,'trial isolation')

def save(file,doc):
    file.write_text(json.dumps(doc,indent=2,ensure_ascii=False),'utf8')

def textfile(f):
    return f.read_text('utf8',errors='replace') if f.is_file() else ''


def collect(result,job,user,raw):
    native = textfile(raw) or '\n'.join(textfile(f) for f in (job/'native_logs').glob('*.log'))
    warn = textfile(user/'warnings.log')
    result['boundary'] = 'offline boundary sockets=1 http=1 extracted_entry=1' in native
    result['invocation'] = 'Game_StartSkirmish invoked' in native
    result['events'] = [l.split('CM ',1)[1] for l in native.splitlines() if re.search(r'CM \d+\.',l)]
    if result['plan']=='combat':
        result['fight']=[l.split('GYM_LUA: ',1)[-1] for l in native.splitlines() if 'V2_' in l or 'TTC2_' in l]
    result['faults'] = [l[-290:] for l in native.splitlines() if 'token=' not in l and
                            re.search(r'FATAL_| ERR:|CM \S+ FAULT',l)][:8]
    result['warnings'] = [l[:450] for l in warn.splitlines() if re.search(
        r'cmrules|arc -- coh2\\archives\\data\.sga|cm_(fair|pair|rule)|win.?condition|victorypointplus|GAME -- (AI Player|Scenario:)|SCAR (ERROR|Fatal)|Lua Error|fatal error|\.win\b|mod packs|script error',l,re.I)
        and 'token=' not in l and 'steamid' not in l.lower()][:75]
    result['qualified']=re.findall(r'Win Condition Qualified Name:\s*(\S+)',warn,re.I)
    result['scanned']=bool(re.search(r'ARC -- .*cm_(fair|pair)_vp\.sga',warn,re.I))
    result['joint']=[x[x.find(k):] for x in native.splitlines() for k in ('V2_','TTC2_','GYM_STEP #','hot-loaded model=') if k in x and 'token=' not in x]
    result['rec']=sum(f.is_file() for f in user.rglob('*.rec'))
    require((user/'playback/temp.rec/no_recording').is_file() and result['rec']==0,'recording guard')
    require(any('hot-loaded model=' in l for l in result['joint']) and any('GYM_STEP #' in l for l in result['joint']),'missing U1V2 step')
    print(result['events'][-4:],result['faults'],flush=True)

def run(mode,host,limit,result):
    import _winapi, isolated_stage as iso, u_roster as roster
    from u_worker import verify_world
    gym = roster.gym
    require(sha(DLL)==BRIDGE and sha(SEED/'engine/Coh2Battle.exe')==IMAGE, 'pinned versions')
    result.update(personal())
    d = roster.make('cm', (host,'soviet' if host=='german' else 'german'),result['map'],55756117)
    req = roster.request(d, 280)
    tags = ('COH2_','COH2AILAB_','PROMOTER_')
    for k in list(os.environ):
        if k.startswith(tags):
            del os.environ[k]
    old_temp = tempfile.tempdir
    old_paths = {k:os.environ.get(k) for k in ('TEMP','TMP')}
    job = Path(tempfile.mkdtemp(prefix='.gym_pool_p5_u1_',dir=HERE)).resolve()
    require(job.parent == HERE and job.name.startswith('.gym_pool_p5_u1_'), 'workspace')
    stage = job/f'stage_{os.getpid()}'
    user = stage/'user'
    raw = job/'probe.log'
    script = job/'promoter_session.lua'
    link = job/'Archives'
    session = None
    try:
        os.environ.update(COH2_LOOP_LOCAL_PARTY='1',COH2_LOOP_LOCAL_ONLY='1',COH2_LOOP_OFFLINE='1',
            COH2_FASTSIM_BURST='8',COH2_FASTSIM_NOSLEEP='1',COH2_FASTSIM_LOG=str(job/'perf.log'),
            COH2_GYM_FACTION=host, COH2_GYM_DIFF='3', COH2_GYM_EXPLORE='0',
            COH2_GYM_MAP_IDX=str(roster.MAPS.index(d['map_id'])),COH2_GYM_WORKER_ID='0',
            PROMOTER_FOW_PROBE='0',COH2_GYM_ARCHIVES=str(link),TMP=str(job),TEMP=str(job),
            COH2AILAB_LOG_DIR=str(job),COH2_P5_SCHEMA=d['schema'],COH2_P5_SCENARIO=d['scenario'],
            COH2_P5_DIGEST=d['digest'],COH2_P5_SLOTS=''.join(map(roster.CODES.get,roster.validate(d))))
        tempfile.tempdir=str(job)
        script.write_text(gym._render_hosted_match_lua(req),encoding='utf8',newline='\n')
        observer=job/'cm.scar'
        compose(observer,d,limit,mode,result['dual'],result['plan'])
        result['observer_sha']=sha(observer)
        # A synthetic bias sweep in a private throwaway copy selects a legal
        # branch. The trunk, forward, mask, engine and charge checks are real.
        model=job/'fixture.bin'
        source=BUILD/(host+'.bin')
        weights(source,host,sha(source))
        data=bytearray(source.read_bytes())
        for k in ([1,23,24] if result['plan']=='combat' else range(8,25)):
            if k==1: struct.pack_into('<184f',data,16+4*97961,*([0.]*184))
            struct.pack_into('<f',data,16+4*(97961+184*(k-1)+159),2.)
        model.write_bytes(data)
        result.update(model=sha(model),parent=sha(source),forced=True)
        traj=job/'traj'
        traj.mkdir()
        os.environ.update(COH2_GYM_MODEL_PATH=str(model),COH2_GYM_TRAJ_DIR=str(traj),
                          COH2_GYM_SEED=str(d['policy_seed']))
        _winapi.CreateJunction(str(ARCH),str(link))
        info=iso.stage_private(stage,observer,True)
        iso.select_duel_faction(stage,host)
        gym.register_battle_build(info)
        require(info['battle_sha256']==IMAGE and re.search(r'setting\s*=\s*"window",\s*value\s*=\s*1,',
                textfile(user/'configuration_system.lua')),'staging')
        safety.clear_loose(stage)
        block=user/'playback/temp.rec/no_recording'
        block.parent.mkdir(parents=True)
        block.touch()
        extra=()
        cfg=gym.NativeAdapterConfiguration(policy_path=Path(info['authorization']),
            arguments=('-multiple_instances','-userdir',str(user),'-window','-nomovies','-refresh','60')+gym.PRUNE_FLAGS+extra,
            required_steam_launch_options=('-window','-nomovies'),launch_via_steam=False,hook_dll=DLL,
            expected_hook_sha256=BRIDGE,control_pipe_prefix='COH2AILAB_LOOP_CTL_',bootstrap_marker_name=gym.CAPABILITY_MARKER_NAME,
            session_scar_path=Path(info['scar']),expected_session_scar_sha256=info['scar_sha256'],
            capability_session_observer=True,session_loop=True,hide_game_window=False,isolate_game_desktop=True,
            visibility_probe_enabled=False,bootstrap_timeout=72.,observer_ready_timeout=15.,bridge_time_scale=1.,
            user_data_root=user,replay_root=user/'playback',game_module_name='Coh2Battle.exe')
        require(cfg.isolate_game_desktop and not cfg.launch_via_steam and
                {'-window','-norender','-nosound','-nospeech','-nospeechcache'}<=set(cfg.arguments),'desktop')
        adapter=gym.PinnedNativeRuntimeAdapter(cfg)
        result['prelaunch']=no_games()
        session=adapter.launch(req,job)
        raw=job/f'coh2_frame_bridge_{session.pid}.log'
        state=adapter._state(session)
        result.update(pid=session.pid,desktop=state.desktop_lease.name,bridge=sha(DLL),image=IMAGE)
        require(result['desktop'].startswith('PromoterCoh2_') and state.executable.resolve()==stage/'engine/Coh2Battle.exe','ownership')
        print('private',session.pid,result['desktop'],flush=True)
        def check():
            require(adapter.authorize(session).native_path_intact,'authorization')
            return time.monotonic()
        check()
        boot=adapter.bootstrap(session,req,script,1)
        require(not boot.failure and boot.start_called,'bootstrap '+str(boot.failure))
        last=start=check()
        st=state.observer_initial[1]
        result.update(binding=verify_world(d,st),initial=list(st.initial_tickers[:2]))
        while True:
            now=time.monotonic()
            require(now-start<330 and block.is_file(), 'wall timeout or recording guard')
            if now-last>5:
                last=check()
            log=textfile(raw)
            if re.search(r'CM \S+ (STOP|FAULT)| ERR:|FATAL_',log):
                break
            if now-start>12 and not re.search(r'CM \S+ START',log):
                raise RuntimeError('missing probe marker')
            st=adapter.observer_status(session)
            if st and st.winner()[0] is not None:
                result['end']=list(st.winner())
                break
            time.sleep(.18)
        check()
    finally:
        try:
            if session:
                status=adapter.shutdown(session)
                result.update(exited=status.process_exited,isolated=status.details['game_desktop_isolated'])
                require(result['exited'] and result['isolated'],'shutdown')
            collect(result,job,user,raw)
        finally:
            tempfile.tempdir = old_temp
            for key, prior in old_paths.items():
                if prior is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prior
            if not session or result.get('exited'):
                if stage.exists():
                    iso.clean_private(stage)
                if link.is_junction():
                    link.rmdir()
                require(job.resolve().parent==HERE and job.name.startswith('.gym_pool_p5_u1_'), 'cleanup')
                shutil.rmtree(job)



def check(r):
    from closure import atomic_check
    require(r["rec"]==0 and r["boundary"] and r["invocation"] and r["exited"] and r["isolated"]
            and not r["faults"] and r["after"]==r["before"] and r["finish"]==r["prelaunch"]==r["start"]
            and r["bridge"]==BRIDGE and r["initial"]==[500,500] and not r.get("failure"),'incomplete host')
    if r["plan"]=='armor':
        import acceptance
        from catalog import verify
        trees=verify()['trees']
        keys=['S1','S2','S4'] if r['host']=='soviet' else ['G1','G3','G4']
        effects={key:acceptance.positive(r,key,trees[key]) for key in keys}
    elif r["plan"]=='combat':
        from combat_check import check_combat
        return check_combat(r)
    else:
        effects=atomic_check(r)
    expect={'mines':({18,19} if r['host']=='soviet' else {20,21}),'cycle':{10,12},'focus':{10},
            'armor':({8,9,11} if r['host']=='soviet' else {13,15,16}),'battery':{14,22}}
    picks={int(m[1]) for line in r['joint'] if (m:=re.search(r'V2_FIXTURE .*act=(\d+)',line))}
    require(expect[r['plan']]<=picks,'missing integrated picks '+str(picks))
    if r['plan'] in ('armor','battery'):
        paid={int(m[1]) for line in r['joint'] if (m:=re.search(r'V2_LAUNCH act=(\d+) sid=\d+ source=commerce',line))}
        require(expect[r['plan']]<=paid,'missing production dispatch '+str(paid))
    return effects

def one(plan,host,limit):
    RESULTS.mkdir(exist_ok=True)
    tag=datetime.now().strftime('%m%d_%H%M%S_%f')+'_'+plan+'_'+host
    print(tag,flush=True)
    mode='bridgeA' if plan=='mines' else 'bridgeB'
    r=dict(plan=plan,host=host,limit=limit,map='across_the_rhine_2v2',dual=True,mode=mode,
           before=guard.verify()[0],start=no_games())
    file=RESULTS/(tag+'.json')
    try:
        run(mode,host,limit,r)
    except BaseException as e:
        r['failure']=str(e)[:500]
        raise
    finally:
        r.update(finish=no_games(),after=guard.verify()[0])
        save(file,r)
    d=json.loads(file.read_text('utf8'))
    d.update(source=file.name,digest=sha(file))
    evidence=check(d)
    save(RESULTS/(tag+'.checked.json'),evidence)
    print('Verified',list(evidence),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true',required=True)
    ap.add_argument('--plan',required=True,choices=['mines','battery','cycle','focus','armor','combat'])
    ap.add_argument('--host',choices=['german','soviet'],required=True)
    a=ap.parse_args()
    from run import exclusive
    from episodes import confine
    confine()
    with exclusive():
        one(a.plan,a.host,{'mines':1750,'battery':2100,'cycle':2350,'focus':2350,'armor':(809 if a.host=='soviet' else 1300),'combat':2350}[a.plan])
