"""Read back the explicitly selected, immutable test evidence. Never launch a match."""
import sys
sys.dont_write_bytecode=True
import json, re, math, tempfile, hashlib, struct
from pathlib import Path
import safety,guard,probe,scar,u_roster
from policy import ROOT,BUILD,RUNS,HOSTS,DLL,PPO,SOURCES,PARENTS,N,sha,weights,require
from episodes import save,log_counts
from reporting import collect
from schedule import train_plan,smoke_plan,paired_plan

HERE=Path(__file__).resolve().parent
RT=BUILD.parent/'realtime_unified_1v1_v2'
E=HERE/'evidence'

def read(f): return f.read_text('utf-8-sig')
def load(f): return json.loads(read(f))

def protection():
    state=guard.verify()[0]
    for count,manifest in ((337,guard.BASE),(405,BUILD.parent/'unified_1v1/guard_before.json')):
        saved=load(manifest)
        require(len(saved)==count and all(guard.stat(Path(f))==expected for f,expected in saved.items()),
                'independent manifest check '+str(count))
    prior={}
    for name,expected in (
            ('unified_1v1','835d0c1eca243a664675ecb084188d471c38d479d351d9e01ba9ef88495543de'),
            ('realtime_unified_1v1','21d8277bf9554670f1c04b169ae7289708a3e8de2cb716987b1172c74ac9c236')):
        prior[name]=sha(BUILD.parent/name/'bin/Release/coh2_fastsim_bridge.dll')
        require(prior[name]==expected,'historical DLL')
    for h,(round_id,gen,digest) in zip(HOSTS,SOURCES):
        require(sha(PARENTS/round_id/(h+'.bin'))==digest,'old policy')
    return dict(**state,u1=prior,original_manifest_direct_read=True)

def cleanup():
    bad=[]
    for folder in (HERE,BUILD,RT):
        for p in folder.rglob('*'):
            if p.suffix.lower() in ('.rec','.traj','.partial','.tmp','.next','.pyc') or p.name.startswith(
                    ('.gym_pool','stage_','__pycache__')) or p.is_junction():
                bad.append(str(p))
    require(not bad,'residuals '+str(bad))
    return dict(rec=0,traj=0,residuals=bad,processes=safety.no_games())

def offline():
    out={}
    for folder in (BUILD,RT):
        lib=folder/'bin/Release/coh2_fastsim_bridge.dll'
        require(sha(lib)==read(lib.with_suffix('.sha256')).strip(),'bad build fingerprint')
        log=read(E/('ctest_'+folder.name+'.log'))
        require('100% tests passed out of 3' in log and
            all(side+' max_error=0 ' in log and 'gradient_'+side in log for side in HOSTS),'native tests')
        out[folder.name]=dict(dll=sha(lib),ctest=3,max_error=0.0)
    text=read(E/'unit.log')
    require(text.strip().endswith('OK') and 'Ran 14 tests' in text,'unit tests')
    import u_scar
    for h in HOSTS:
        r=load(E/('dry_'+h+'.json'))
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            script=Path(tmp)/'dry.scar'
            u_scar.build(script,r['roster'])
            require(sha(script)==r['source_scar_sha256']==r['scar_sha256'],'demo SCAR')
        d=r['display']
        require(r['dry_run'] and r['model']['magic']=='U1V2' and r['model']['parameters']==N and
              sha(BUILD/(h+'.bin'))==sha(RT/(h+'.bin'))==r['model']['sha256'] and r['faction']==h and
              (d['width'],d['height'],d['windowed'])==(2560,1440,False) and r['save_replay'] and
              r['with_sound'] and r['duplex']['load_verified'] and r['duplex']['path'].endswith('duplex_live.jsonl')
              and r['bridge']['sha256']==out[RT.name]['dll'] and len(r['action_labels'])==24,'demo '+h)
    plan=load(E/'plan.json')
    require(plan['train']==train_plan(42,1) and plan['smoke']==smoke_plan(42) and
            plan['evaluation']==[list(x) for x in paired_plan(42)] and plan['seconds']==36000,'schedule')
    return dict(builds=out,unit_tests=14,dry_runs=list(HOSTS),ppo=sha(PPO))

def probes(names):
    passed={}
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        for name in names:
            require(re.fullmatch(r'\d{4}_\d{6}_\d{6}_[a-z]+_[a-z]+\.json',name),'probe filename')
            f=E/name
            d=load(f)
            d.update(source=name,digest=sha(f))
            side=d['host']
            key=d['plan']+'_'+side
            require(key not in passed and name.endswith(key+'.json') and d['image']==probe.IMAGE and
                 d['start']=={'Coh2Battle.exe':0,'RelicCoH2.exe':0} and d['forced'] and
                 d['personal_local_match']==[5575,6117] and d['desktop'].startswith('PromoterCoh2_'),'probe identity')
            frozen=BUILD/(side+'.bin')
            require(sha(frozen)==d['parent'],'probe parent')
            raw=bytearray(frozen.read_bytes())
            for k in ([1,23,24] if d['plan']=='combat' else range(8,25)):
                if k==1: struct.pack_into('<184f',raw,16+4*97961,*([0.]*184))
                struct.pack_into('<f',raw,16+4*(97961+184*(k-1)+159),2.)
            require(hashlib.sha256(raw).hexdigest()==d['model'],'unexpected probe weights')
            roster=u_roster.make('cm',(side,HOSTS[1-HOSTS.index(side)]),d['map'],55756117)
            script=Path(tmp)/'test.scar'
            try:
                probe.compose(script,roster,d['limit'],d['mode'],d['dual'],d['plan'])
                require(sha(script)==d['observer_sha'],'stale fixture '+key)
            finally:
                scar.TRIAL=None
            details=probe.check(d)
            require(load(f.with_suffix('.checked.json'))==json.loads(json.dumps(details)),'changed evidence '+key)
            passed[key]=dict(file=name,sha256=d['digest'],source_script=d['observer_sha'],pid=d['pid'],
                             rec=d['rec'],effects=details)
    require(all(v['effects'] for v in passed.values()),'empty probe')
    require(set(passed)=={'combat_soviet','cycle_soviet','mines_soviet','mines_german',
                          'armor_soviet','armor_german','battery_german'},'probe coverage')
    return passed


def smoke(runid):
    import u_scar
    require(re.fullmatch(r'\d{8}_\d{6}_\d+',runid),'run ID')
    base=RUNS/runid
    start=load(base/'start.json')
    summary=load(base/'summary.json')
    idle={'Coh2Battle.exe':0,'RelicCoH2.exe':0}
    require(start['workers']==1 and start['dll']==sha(DLL) and start['ppo']==sha(PPO)
            and start['processes']==summary['processes']==idle and summary['healthy']
            and start['guard']==summary['protected']==guard.verify()[0],'smoke status')
    games=summary['games']
    require(len(games)==5,'five complete matches')
    rows=[]
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        for planned,r in zip(smoke_plan(start['seed']),games):
            dest=base/(planned['episode_id']+'_train')
            folder=dest/'0'
            raw=load(folder/'result.json')
            text=read(folder/'native.log')
            audit=load(folder/'isolation.json')
            host=planned['host']
            script=Path(tmp)/'session.scar'
            u_scar.build(script,planned)
            require(r==load(dest/'verified.json') and not r['prefix'] and not r['attempts'] and not r.get('error')
                and raw['roster']==planned and raw['auth']>=3 and raw['observations']>0
                and raw['desktop'].startswith('PromoterCoh2_') and raw['image']==probe.IMAGE
                and audit['prelaunch']==audit['finish']==idle and audit['source_scar']==sha(script)
                and r['isolation']==audit and r['pid']==raw['pid']
                and r['sha']==raw['model_sha']==sha(BUILD/(host+'.bin'))==sha(base/'initial'/(host+'.bin'))
                and r['bridge']==audit['bridge']==raw['bridge']==sha(DLL)
                and all(raw[x] for x in ('passed','explore','clean','isolated','exited','blocker'))
                and r['rec']==raw['rec']==r['cmd_fail']==0 and r['cmd_ok']==raw['P5_END']['checked']>0
                and r['traj_sha']==raw['traj_sha'] and raw['initial']==[500,500]
                and r['vp']==raw['vp'] and r['reason']==raw['reason'] and r['win']==(raw['winner']==0)
                and not (dest/'1').exists() and 'FATAL_' not in text,'provenance '+r['key'])
            u_roster.bind(planned,raw['players'])
            require(any(p['race']==r['opponent'] and p['ai_enabled'] and p['ai_difficulty']==3 for p in raw['players']),
                    'expert AI')
            require(r['delta']==r['vp'][0]-r['vp'][1] and
                    abs(r['reward']-(2.5*(1 if r['win'] else -1)+1.4*r['delta']/500))<1.e-5,'terminal reward')
            counts=log_counts(text)
            require(counts==r['actions'] and all(r[k]==v for k,v in collect(text).items()),'session metrics')
            c,a=r['combat'],r['fairness']
            require(c['early_release']==0 and c['peak_hq_reservations']<=1 and a['markers_cleared']
                and not (a['casts_allowed'] or a['executions_3472'] or a['controller_errors'] or a['global_equivalence']),
                'combat/fairness guard')
            rows.append(dict(key=r['key'],pid=r['pid'],vp=r['vp'],cmd_ok=r['cmd_ok'],cmd_fail=r['cmd_fail'],
                       source_scar=audit['source_scar'],native=sha(folder/'native.log'),result=sha(folder/'result.json')))
    updates={}
    for h,(_,gen,_) in zip(HOSTS,SOURCES):
        rep=summary['updates'][h]
        model=base/'ppo_check'/(h+'.bin')
        before=base/'initial'/(h+'.bin')
        kl,anchor=sum(rep['kl']),sum(rep['anchor'])
        require(rep['epochs']==1 and len(rep['kl'])==len(rep['anchor'])==5 and rep['counts'][-1]>0
                and all(math.isfinite(v) and v>=0 for v in rep['kl']+rep['anchor']) and 0<kl<=.01 and 0<anchor<=.01
                and weights(model,h,rep['sha'])==gen+1 and rep['parent']==sha(before)
                and sha(model.with_suffix('.opt'))==rep['opt'],'update/KL')
        x,y=before.read_bytes()[16:],model.read_bytes()[16:]
        changed=[k+1 for k in range(24) if
               x[4*(97961+184*k):4*(97961+184*(k+1))]!=y[4*(97961+184*k):4*(97961+184*(k+1))]]
        require(x[:4*97961]!=y[:4*97961] and 23 in changed and any(8<=k<=21 for k in changed),'joint update')
        updates[h]=dict(step=kl,anchor=anchor,gen=gen+1,changed_rows=changed)
    return dict(id=runid,summary=sha(base/'summary.json'),healthy=True,games=rows,updates=updates)

def main():
    safety.no_games()
    ids=load(E/'acceptance_inputs.json')
    report=dict(protection=protection(),offline=offline(),probes=probes(ids['probes']),smoke=smoke(ids['run']))
    report.update(cleanup=cleanup(),sources={f.name:sha(f) for f in sorted(HERE.iterdir())
              if f.is_file() and f.suffix in ('.py','.scar','.cpp','.inc','.h','.ps1','.txt')})
    save(E/'acceptance.json',report)
    print('Verified',report['smoke']['id'],list(report['probes']),report['smoke']['updates'],report['cleanup'])

if __name__=='__main__': main()
