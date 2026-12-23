"""Single private-desktop, paid-action CoH2 experiment. No live launch without --live."""
import sys
sys.dont_write_bytecode = True
import argparse, os, re, json, time, tempfile, shutil
from pathlib import Path
from datetime import datetime
from sga import HERE, GYM, SEED, RULES, ARCH, EVIDENCE, require, sha, save, Sga
import build

U = GYM/'hook/unified_1v1'
BUILD = GYM/'hook/build/unified_1v1'
DLL = BUILD/'bin/Release/coh2_fastsim_bridge.dll'
BRIDGE = '835d0c1eca243a664675ecb084188d471c38d479d351d9e01ba9ef88495543de'
IMAGE = 'b17936071ba635a290f51ea7b7cb9251dd5aa4528196b6569ff724050f7c5670'
sys.path[:0] = list(map(str,[U, BUILD/'python', GYM]))
import guard


def protected():
    result, _ = guard.verify(json.loads((BUILD/'guard_before.json').read_text('utf8')))
    require((result['historical_count'],result['extended_count'])==(337,405),'manifest size')
    return result


def no_games():
    import subprocess
    command = ("$ErrorActionPreference='Stop'; "
               "@(Get-Process | Where-Object { $_.ProcessName -in 'Coh2Battle','RelicCoH2' }).Count")
    r = subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'),
                        '-NoProfile','-NonInteractive','-Command',command],
                       capture_output=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    require(r.returncode==0 and r.stdout.strip()==b'0','game running or process check failed')
    return {'Coh2Battle.exe':0,'RelicCoH2.exe':0}


def personal():
    from commander_audit import preflight
    account, _ = preflight.active_account()
    filename = account+'item-coh2-coh2.dat'
    data, _ = preflight.snapshot(SEED/'user'/filename)
    require(data == preflight.snapshot(preflight.documents()/filename)[0], 'private seed is stale')
    rows, _ = preflight.inventory(data, account)
    require({5575,6117} <= {x['itemDefinition.id'] for x in rows}, 'pair missing from local records')
    return {'personal_local_match':[5575,6117], 'server_entitlement_checked':False}


def watch():
    # Observe only. A CPU can choose other doctrines in the baseline.
    rows = {}
    with RULES.open('rb') as stream:
        for i,line in enumerate(stream,1):
            if i in (2377,2383,2385,2401,2405,2410,2414) or line.startswith(b'{"blueprint":"commander_ability/'):
                t = json.loads(line)
                key = t['blueprint']
                rows[(key.split('/')[0],key.split('/')[1],Path(key).stem)] = t['rules']
    result = {}
    for (kind,race,_),obj in rows.items():
        if kind == 'commander':
            for name in obj['commander_bag']['commander_abilities'].values():
                tech = rows['commander_ability',race,name]['commander_ability_bag']['upgrade']
                require(re.fullmatch(r'[a-z0-9_-]+', tech), 'watch list')
                result.setdefault(race,set()).add(tech)
    return '{'+','.join(k+'={'+','.join(map(json.dumps,sorted(v)))+'}' for k,v in result.items())+'}'


def verified_archive(phase):
    spec = json.loads((EVIDENCE/f'build_{phase}.json').read_text('utf8'))
    package = HERE/(build.NAME[phase]+'.sga')
    require(sha(package)==spec['pack_sha256'] and spec['guid']==build.GUID[phase], 'archive SHA')
    arc=Sga(package)
    files=build.sources(phase)
    require(len(arc.index)==len(files) and arc.drives==['data','info'], 'unexpected table')
    for key,value in files.items():
        require(arc.read(key.split('/',1)[1])==value.encode('utf8'), 'stale package')
    return arc


def compose(file,d,limit,mode,dual,plan):
    import u_scar
    u_scar.build(file,d)
    # Only the U1 session observer is retained. Drop the policy, all worker commands,
    # any ticket correction and unused high-resource / spectator branches.
    src = file.read_text('utf8')
    end = 'Scar_AddInit(PromoterCapability_CommandBridge_Init)'
    src = src[src.index('PROMOTER_CAPABILITY_COMMAND_PATH ='):src.index(end)+len(end)]
    def replace_between(first,last,sub):
        nonlocal src
        a=src.index(first)
        src=src[:a]+sub+'\n'+src[src.index(last,a+len(first)):]
    replace_between('function PromoterCapability_NeutralizeEmbeddedObserver(', 'function PromoterCapability_RefreshSessionEvidence()', 
                    'function PromoterCapability_NeutralizeEmbeddedObserver() error("unexpected observer") end')
    replace_between('        if tostring(config.starting_resources) == "high"', '    PromoterCapability_RefreshSessionEvidence()', '    end')
    replace_between('        -- Some retail win-condition', '        PROMOTER_CAPABILITY_SESSION_MODE_READY = true', '')
    replace_between('function PromoterCapability_StrategicConstructionCost(', 'function PromoterCapability_ReadCommand()', '')
    src += f'\nCM_WATCH={watch()}\nCM_LIMIT={limit}\nCM_HOST="{d["host"]}"\n'
    src += (HERE/'observe.scar').read_text('utf8')
    src += '\nCM_RESTRICT='+('true' if mode.startswith('bridge') or plan=='inspect' else 'false')+'\n'
    src += (HERE/'symmetric.scar').read_text('utf8')
    src=src.replace('    PROMOTER_CAPABILITY_INITIALIZED = true','    CMstart()\n    PROMOTER_CAPABILITY_INITIALIZED = true')
    if mode.startswith('bridge') or mode.endswith('B') or plan=='inspect':
        from catalog import verify
        verify()
    if mode.endswith('B') or (mode=='bridgeA' and plan=='field'):
        src += '\nCM_LOCAL_PAIR='+('true' if mode=='bridgeB' else 'false')+'\n'
        if mode=='bridgeB':
            body = verified_archive('B').read('scar/winconditions/cm_pair_vp.scar').decode('utf8')
            track = (HERE/'pair.scar').read_text('utf8')
            require(body.endswith(track), 'pair track')
            src += body[-len(track):]
        elif mode.endswith('B'):
            src += '\nCM_EXPECT="'+build.GUID['B']+'_'+build.VERSION+'"\n'
        elif mode=='bridgeA':
            src += 'function CMpair(now) end\nfunction CMgate(p,key) return false end\n'
        src += '\nCM_DUAL='+('true' if dual else 'false')+'\n'+(HERE/'vehicles.scar').read_text('utf8')
        src += '\nCM_PLAN='+json.dumps(plan)+'\n'+(HERE/'production.scar').read_text('utf8')
        src += '\n'+(HERE/'actions.scar').read_text('utf8')
    if mode=='bridgeB':
        src+='\n'+(HERE/'mark.scar').read_text('utf8')
    if plan=='inspect':
        src+='\n'+(HERE/'inspect_api.scar').read_text('utf8')
    if plan in ('battery','cycle','focus','mines'):
        require(dual and mode==('bridgeA' if plan=='mines' else 'bridgeB'), 'explicit scripted pair')
        src+='\n'+(HERE/'laboratory.scar').read_text('utf8')
        if plan in ('mines','cycle','focus'):
            from mines import verify as verify_mines
            verify_mines()
        if plan in ('cycle','focus'):
            src+='\n'+(HERE/'mines.scar').read_text('utf8')
        if plan=='mines':
            src+='\nCM_PLAN="mines"\n'+(HERE/'mines.scar').read_text('utf8')+'\n'+(HERE/'mine_cases.scar').read_text('utf8')
        else:
            src+='\n'+(HERE/('cycle.scar' if plan in ('cycle','focus') else 'battery.scar')).read_text('utf8')
    for forbidden in ('Gym_Step(', 'Gym_End(', 'Player_SetResource',
                      'SetAllTeamTickers', 'Squad_CompleteUpgrade', 'Entity_CompleteUpgrade', 'CreateAndSpawn','Squad_SetPosition','Entity_SetPosition','SetHealth','DamageSquad'):
        require(forbidden not in src, forbidden)
    require(src.count('AI_Enable(')==src.count('AI_Enable(CMcpu,false)')<=1,'no AI takeover')
    payments = re.findall(r'Player_AddResource\((.*?)\)',src)
    whitelist={'p,RT_Manpower,-v[1]', 'p,RT_Fuel,-v[2]',
               'p,RT_Munition,-a.cost', 'p,RT_Munition,-80'}
    require(set(payments)<=whitelist and len(payments)==len(set(payments)), 'unexpected resource mutation')
    file.write_text(src,encoding='utf8',newline='\n')


def configure(stage,mode,result):
    user = stage/'user'
    base = stage/'engine/CoH2/Data'
    require(base.resolve()==base and base.is_relative_to(HERE), 'private data')
    # Seed loose files are not a reference input. Exclude all, including old developer overrides.
    for f in list(base.rglob('*')):
        require(f.resolve()==f and not f.is_junction(), 'loose link')
        if f.is_file():
            require(f.stat().st_nlink==1 and f.suffix.lower() in ('.rgd','.lua','.scar'), 'unexpected loose file')
            f.unlink()
    if mode == 'stock' or mode.startswith('bridge'):
        return ()
    phase = mode[-1]
    package = verified_archive(phase).path
    result['requested'] = build.GUID[phase]
    if mode.startswith('pack'):
        folder = user/'mods/gamemode'
        folder.mkdir(parents=True)
        result['archive'] = sha(Path(shutil.copyfile(package, folder/package.name)))
        return ()
    # Local data overlay, NOT selection of the archive. No retail/module/DLL write.
    result['loose']={}
    for path,body in build.sources(phase,overlay=True).items():
        if path.startswith('data/'):
            target = base/path[5:]
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:
                f.write(body.encode('utf8'))
            result['loose'][path]=sha(target)
    return ('-dev',)


def textfile(f):
    return f.read_text('utf8',errors='replace') if f.is_file() else ''


def collect(result,job,user,raw):
    native = textfile(raw) or '\n'.join(textfile(f) for f in (job/'native_logs').glob('*.log'))
    warn = textfile(user/'warnings.log')
    result['boundary'] = 'offline boundary sockets=1 http=1 extracted_entry=1' in native
    result['invocation'] = 'Game_StartSkirmish invoked' in native
    result['events'] = [l.split('CM ',1)[1] for l in native.splitlines() if re.search(r'CM \d+\.',l)]
    result['faults'] = [l[-290:] for l in native.splitlines() if 'token=' not in l and
                            re.search(r'FATAL_| ERR:|CM \S+ FAULT',l)][:8]
    result['warnings'] = [l[:450] for l in warn.splitlines() if re.search(
        r'cmrules|arc -- coh2\\archives\\data\.sga|cm_(fair|pair|rule)|win.?condition|victorypointplus|GAME -- (AI Player|Scenario:)|SCAR (ERROR|Fatal)|Lua Error|fatal error|\.win\b|mod packs|script error',l,re.I)
        and 'token=' not in l and 'steamid' not in l.lower()][:75]
    result['qualified']=re.findall(r'Win Condition Qualified Name:\s*(\S+)',warn,re.I)
    result['scanned']=bool(re.search(r'ARC -- .*cm_(fair|pair)_vp\.sga',warn,re.I))
    rec=user/'playback/temp.rec'
    if rec.is_file():
        result['replay_bytes']=rec.stat().st_size
        result['replay_sha256']=sha(rec)
        if (HERE/'replay.py').is_file():
            from replay import audit
            result['replay']=audit(rec)
    print('game',result['qualified'],'scan',result['scanned'],'offline',result['boundary'],
          'events',len(result['events']),result['events'][:4],result['events'][-1:],result['faults'][:2],flush=True)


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
        if mode=='bridgeB':
            result['local_track_source']=sha(verified_archive('B').path)
        _winapi.CreateJunction(str(ARCH),str(link))
        info=iso.stage_private(stage,observer,True)
        iso.select_duel_faction(stage,host)
        gym.register_battle_build(info)
        require(info['battle_sha256']==IMAGE and re.search(r'setting\s*=\s*"window",\s*value\s*=\s*1,',
                textfile(user/'configuration_system.lua')),'staging')
        extra=configure(stage,mode,result)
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
            require(now-start<265, 'wall timeout')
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
                # Allow the engine to close its private recording. Never export to playback.
                for _ in range(15):
                    rec=user/'playback/temp.rec'
                    if rec.is_file() and rec.stat().st_size>0:
                        break
                    time.sleep(.1)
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live',action='store_true')
    p.add_argument('--host',choices=['soviet','german'],default='soviet')
    p.add_argument('--mode',choices=['stock','packA','looseA','packB','looseB','bridgeA','bridgeB'],default='stock')
    p.add_argument('--dual',action='store_true',help='mirrored action tests, not autonomous AI')
    p.add_argument('--map',choices=['crossroads','across_the_rhine_2v2','angoville','crossing_in_the_woods','caen','arnhem_checkpoint'],default='crossroads')
    p.add_argument('--plan',choices=['field','tech','cap','observe','armor','gun','repair','inspect','battery','cycle','focus','mines'],default='field')
    p.add_argument('--seconds',type=int,default=18)
    a=p.parse_args()
    require(6<=a.seconds<=2400,'simulation time')
    if a.live and a.plan in ('focus','battery','cycle','mines'):
        require(a.map=='across_the_rhine_2v2' and a.dual,'atomic probes require the explicit Rhine two-seat fixture')
        if a.plan!='mines':
            require(a.host==('german' if a.plan=='battery' else 'soviet'), 'wrong atomic host')
    before=protected()
    if not a.live:
        save('guard_final.json',before)
        print(before)
        return
    result=dict(mode=a.mode,host=a.host,limit=a.seconds,before=before,dual=a.dual,plan=a.plan,map=a.map)
    tag=datetime.now().strftime('%m%d_%H%M%S_%f')+'_'+a.mode+'_'+a.host+'.json'
    print(tag,flush=True)
    try:
        result['start']=no_games()
        run(a.mode,a.host,a.seconds,result)
        require(result['boundary'] and result['invocation'] and result['events'] and not result['faults'],
                'probe incomplete')
    except BaseException as e:
        result['failure']=type(e).__name__+': '+str(e)[:240]
        raise
    finally:
        result['finish']=no_games()
        result['after']=protected()
        save(tag,result)
    if a.plan in ('focus','battery','cycle','mines'):
        from closure import atomic_check, read_file
        try:
            checked = atomic_check(read_file(EVIDENCE/tag))
        except Exception as exc:
            result['failure']='effect verification: '+type(exc).__name__+': '+str(exc)[:240]
            save(tag,result)
            raise
        print('Verified this session', json.dumps(checked,ensure_ascii=False))


if __name__=='__main__':
    main()
