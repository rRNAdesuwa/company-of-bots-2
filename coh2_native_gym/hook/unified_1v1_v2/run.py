"""Unified 1v1. No dispatch without an explicit --live. Run --plan offline."""
import argparse
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import json
import math
import msvcrt
import os
import subprocess
import sys
import time
import psutil
from policy import ROOT, BUILD, DLL, PPO, HOSTS, ACTIONS, N, RUNS, require, sha, weights, warm

sys.path[:0]=[str(BUILD/'python'),str(ROOT)]
from episodes import FAIRNESS, Pool, free_space, load, run_worker, save
from schedule import train_plan, smoke_plan, health_plan, paired_plan, select, admissible, summary, paired_report
from guard import verify
from promoter_coh2.settings import TRAINING
KL = TRAINING["backbone_anchor_kl"]
DUAL = TRAINING["dual_primary"]
import continuation
from pool_storage import scratch, recover_stale

HERE=Path(__file__).resolve().parent


def initialize(folder,hosts=HOSTS):
    folder.mkdir()
    for host in hosts:
        path=folder/(host+'.bin')
        warm(host,path)
        save(folder/(host+'.json'),dict(sha=sha(path),opt=None,gen=weights(path,host,sha(path))))


def policy(run,version,host):
    path=run/version/(host+'.bin')
    meta=load(path.with_suffix('.json'))
    require(weights(path,host,meta['sha'])==meta['gen'],'policy mismatch')
    opt=path.with_suffix('.opt')
    require((meta['opt'] is None and not opt.exists()) or (opt.exists() and sha(opt)==meta['opt']),
            'optimizer mismatch')
    return path


def optimize(parent,anchor,dest,rows,work,quick=False,backbone_anchor_kl=KL,reference=None):
    host=parent.stem
    files=[work/(r['key']+'.traj') for r in rows]
    try:
        meta=load(parent.with_suffix('.json'))
        require(len(files)>=(2 if quick else 9) and len({r['digest'] for r in rows})==len(rows) and
                all(r['sha']==meta['sha'] and r['host']==host and r['role']=='train' and r['explore']
                and sha(f)==r['traj_sha'] for f,r in zip(files,rows)),'training provenance')
        before=parent.with_suffix('.opt')
        child=dest/(host+'.bin')
        after=child.with_suffix('.opt')
        cmd=[PPO,anchor,parent,before if before.exists() else '-',child,after,*files]
        if reference is not None:
            cmd[1:1]=['--greedy-reference',reference]
        if backbone_anchor_kl!=.01:
            cmd[1:1]=['--backbone-anchor-kl',str(backbone_anchor_kl)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=240,creationflags=subprocess.CREATE_NO_WINDOW)
        require(p.returncode==0,'native PPO: '+p.stderr[-500:])
        report=json.loads(p.stdout)
        require(report.get('backbone_anchor_kl',.01)==backbone_anchor_kl and
                all(math.isfinite(x) and x>=0 for x in report['kl']+report['anchor']) and
                sum(report['kl'])<=.01,'invalid KL')
        require(report['greedy_reference']==(reference is not None),'missing greedy reference')
        moves=report['tactics']
        require(len(moves)==len(ACTIONS) and report['anchor'][4]==report['kl'][4]==0 and
                all(0<=m['step']<=.025 and all(0<=m[key]<=1 for key in ('before','after','mean_abs'))
                    for m in moves),'invalid conditional step')
        report['tactics']=dict(zip(ACTIONS,moves))
        if report['epochs']:
            require(sum(report['anchor'])<=backbone_anchor_kl and sha(child)!=meta['sha'] and
                    weights(child,host,sha(child))==meta['gen']+1 and
                    after.stat().st_size==16+8*N,'bad joint update')
            status=dict(gen=meta['gen']+1,sha=sha(child),opt=sha(after),parent=meta['sha'])
            save(child.with_suffix('.json'),status)
            report.update(status)
        else:
            require(not child.exists() and not after.exists(),'incorrect rollback')
        return report
    finally:
        for f in files:
            f.unlink(missing_ok=True)


def batch(run,number,versions,pool,seed,deadline,health=False,german_soviet_games=None,backbone_anchor_kl=KL,
          references=None):
    name=f'round_{number:04d}'
    folder=run/name
    folder.mkdir()
    jobs=[]
    hosts=tuple(versions)
    only=hosts[0] if len(hosts)==1 else None
    parents={h:policy(run,versions[h],h) for h in hosts}
    for d in (health_plan(seed,number) if health else train_plan(seed,number,german_soviet_games,only)):
        host=d['host']
        jobs.append((d,'train',versions[host],parents[host]))
    start=time.monotonic()
    updated=versions.copy()
    info=dict(round=number,parents=versions,updates={},commander=FAIRNESS)
    with scratch() as tmp:
        work=Path(tmp)
        games=pool.series(folder,work,jobs,'train',deadline)
        info.update(games=games,accepted=admissible(games),rollout_seconds=time.monotonic()-start)
        if only:
            require(all(g['host']==only for g in games),'unexpected focus participant')
        if health:
            info.update(health_check=True,accepted=all(
                len([g for g in games if g['host']==host])==4 for host in HOSTS) and
                all(not (g.get('error') or g['prefix'] or g['attempts'] or g['cmd_fail'] or g['rec'])
                    and g['explore'] for g in games))
        if info['accepted']:
            for host in hosts:
                rows=[r for r in games if r['host']==host and not r.get('error')]
                reference=None
                if references and host in references:
                    reference=policy(run,'resume',host)
                    require(sha(reference)==references[host]['sha'],'changed greedy reference')
                rep=optimize(parents[host],policy(run,'initial',host),folder,rows,work,quick=health,
                             backbone_anchor_kl=backbone_anchor_kl,reference=reference)
                if rep['epochs']:
                    updated[host]=name
                info['updates'][host]=rep
        # scratch() also reclaims rejected batches and abandoned worker stages.
    info.update(seconds=time.monotonic()-start,versions=updated,
                results={h:summary([r for r in games if not r.get('error') and r['host']==h]) for h in hosts})
    save(folder/'complete.json',info)
    save(run/'latest.json',dict(round=number,versions=updated))
    print(name,'accepted',info['accepted'],[(h,s['wins'],s['n'],s['mean_dvp']) for h,s in info['results'].items()],
          'seconds',round(info['seconds']),flush=True)
    return info


def short_validation(run,pool,seed,deadline):
    from safety import no_games
    versions=dict.fromkeys(HOSTS,'initial')
    def deterministic(role):
        jobs=[(d,role,versions[d['host']],policy(run,versions[d['host']],d['host']))
              for d,tag in paired_plan(seed) if tag==role][:8]
        folder=run/role
        folder.mkdir()
        with scratch() as tmp:
            rows=pool.series(folder,Path(tmp),jobs,'eval',deadline)
        save(folder/'report.json',rows)
        require(len(rows)==8 and all(not (r.get('error') or r['prefix'] or r['explore'] or
                r['rec'] or r['cmd_fail'] or r['attempts']) for r in rows),'deterministic verification')
        print(role,[(r['key'],r['delta']) for r in rows],flush=True)
        return rows
    base=deterministic('base')
    for i in range(1,4):
        info=batch(run,i,versions,pool,seed,deadline,health=True)
        require(info['accepted'] and all(info['updates'][h]['epochs']==1 for h in HOSTS),'short training')
        versions=info['versions']
    after=deterministic('candidate')
    combined=paired_report(base+after)
    require(all(len(combined[h]['pairs'])==4 for h in HOSTS),'unpaired validation')
    for h in HOSTS:
        combined[h]['complete']=True
    save(run/'summary.json',dict(versions=versions,evaluation=combined,processes=no_games(),
         protected=verify()[0],world_seed_verified=False,rounds=3))
    return 0


def health_round(run,pool,seed,deadline):
    from safety import no_games
    info=batch(run,1,dict.fromkeys(HOSTS,'initial'),pool,seed,deadline,health=True)
    checks=dict(processes=no_games(),protected=verify()[0],
                artifacts=[str(f) for f in BUILD.rglob('*') if f.is_file() and
                           f.suffix.lower() in ('.rec','.traj','.partial')],
                scratch=[f.name for f in BUILD.glob('.gym_pool_p5_u1_*')])
    checks['updates_ok']=info['accepted'] and all(
        r['epochs']==1 and sum(r['kl'])<.01 and sum(r['anchor'])<.01
        for r in info['updates'].values())
    save(run/'cleanup.json',checks)
    return 0 if checks['updates_ok'] and not checks['artifacts'] and not checks['scratch'] else 2


def smoke(run,pool,seed,deadline):
    jobs=[(d,'train','initial',policy(run,'initial',d['host'])) for d in smoke_plan(seed)]
    result=dict(healthy=False,updates={},commander=FAIRNESS)
    with scratch() as tmp:
        rows=pool.series(run,Path(tmp),jobs,'smoke',deadline)
        result.update(games=rows)
        save(run/'summary.json',result)
        if len(rows)==5 and not any(r.get('error') or r.get('prefix') for r in rows):
            dest=run/'ppo_check'
            dest.mkdir()
            for h in HOSTS:
                file=policy(run,'initial',h)
                result['updates'][h]=optimize(file,file,dest,[r for r in rows if r['host']==h],Path(tmp),True)
            result['healthy']=all(r['cmd_fail']==0 and r.get('rec')==0 and not r['attempts']
                and r['isolation']==load(run/r['key']/'0/isolation.json') for r in rows) and all(
                info['epochs']==1 for info in result['updates'].values())
    from safety import no_games
    result.update(processes=no_games(),protected=verify()[0])
    save(run/'summary.json',result)
    print('healthy',result['healthy'],'evidence',run/'summary.json')
    return 0 if result['healthy'] else 2


def evaluate(run,history,pool,seed,deadline,baseline=None,latest=False,eval_west=False,primary_weight=TRAINING["primary_weight"]):
    baseline=baseline or dict.fromkeys(HOSTS,'initial')
    hosts=tuple(baseline)
    best=(history[-1]['versions'].copy() if latest and history else
          {h:select(history,h,primary_weight) for h in hosts})
    if not all(best[h] and best[h]!=baseline[h] for h in hosts):
        return dict(complete=False,reason='no scored trained checkpoint',selected=best)
    jobs=[]
    for d,role in paired_plan(seed,hosts,eval_west):
        host=d['host']
        version=baseline[host] if role=='base' else best[host]
        jobs.append((d,role,version,policy(run,version,host)))
    folder=run/'evaluation'
    folder.mkdir()
    save(folder/'selection.json',best)
    with scratch() as tmp:
        games=pool.series(folder,Path(tmp),jobs,'eval',deadline)
    core=[g for g in games if not g['key'].startswith('wg')]
    report=paired_report(core,hosts)
    if eval_west:
        report['west']={}
        for o in ('aef','british'):
            check=paired_report([g for g in games if g['opponent']==o],hosts)['german']
            check['complete']=len(check['pairs'])==1
            report['west'][o]=check
    report.update(complete=all(report[h]['complete'] for h in hosts) and
                  all(r['complete'] for r in report.get('west',{}).values()),
                  games=games,selected=best,baseline=baseline,selection='latest' if latest else 'scored',
                  deterministic_policy=True,world_seed_verified=False,commander=FAIRNESS)
    save(folder/'report.json',report)
    return report


def reserve(history,focus=False):
    # Latest pooled wall time already includes startup and the straggler.
    # 16 (or 20) focused evaluations still need two synchronized waves.
    valid=[s for s in history if s['accepted']][-4:]
    if not valid:
        return (2600 if focus else 4400),2400
    seconds=sum(r['rollout_seconds'] for r in valid)/len(valid)
    return max(180,seconds*(1.25 if focus else 1.8)+60),sum(r['seconds'] for r in valid)/len(valid)


def overnight(run,pool,seed,deadline,spec=None):
    from safety import no_games
    spec=spec or dict(versions=dict.fromkeys(HOSTS,'initial'),first_round=1,german_soviet_games=DUAL)
    versions=spec['versions'].copy()
    hosts=tuple(versions)
    options=dict(german_soviet_games=spec['german_soviet_games'])
    if spec.get('parents'):
        options['references']=spec['parents']
    if spec.get('backbone_anchor_kl',KL)!=.01:
        options['backbone_anchor_kl']=spec['backbone_anchor_kl']
    history=[]
    failed=0
    while not spec.get('max_rounds') or len(history)<spec['max_rounds']:
        budget,cost=reserve(history,len(hosts)==1)
        if deadline-time.time()<budget+cost:
            break
        number=len(history)+spec['first_round']
        free_space()
        info=batch(run,number,versions,pool,seed,deadline-budget*.85,**options)
        history.append(info)
        versions=info['versions']
        failed=0 if info['accepted'] else failed+1
        if failed>=3:
            # Repeated bad rosters or auth failures should not consume 10h.
            break
        if failed:
            time.sleep(10*failed)
    weight=spec['german_soviet_games']/TRAINING['games_per_round'] if hosts==('german',) else TRAINING["primary_weight"]
    report=evaluate(run,history,pool,seed,deadline,spec['versions'],spec.get('eval_latest',False),
                    spec.get('eval_west',False),weight)
    scores={h:summary([r for b in history for r in b['games'] if r['host']==h and not r.get('error')])
            for h in hosts}
    save(run/'summary.json',dict(rounds=len(history),training=scores,invalid_batches=sum(not b['accepted'] for b in history),
         skipped=sum(bool(r.get('error')) for b in history for r in b['games']),versions=versions,
         fairness=[dict(game=r['key'],**r['fairness']) for b in history for r in b['games'] if not r.get('error')],
         evaluation=report,remaining_seconds=deadline-time.time(),commander=FAIRNESS,
         protected=verify()[0],processes=no_games()))
    print('evaluation',report['selected'],'complete',report['complete'],'evidence',run/'summary.json',flush=True)
    return 0 if report['complete'] and failed<3 else 2


@contextmanager
def exclusive():
    require(RUNS.resolve()==RUNS and BUILD.resolve()==BUILD,'unsafe output root')
    RUNS.mkdir(exist_ok=True)
    with (RUNS/'pool.lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:
            require(not any((p.info['name'] or '').lower() in ('coh2battle.exe','reliccoh2.exe')
                            for p in psutil.process_iter(['name'])),'game already running')
            recover_stale()
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def main(argv=None):
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--live',action='store_true')
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--plan',action='store_true')
    group.add_argument('--smoke',action='store_true')
    group.add_argument('--health',action='store_true',help='one full 4+4 expert training round with PPO')
    group.add_argument('--short',action='store_true',help='paired 4+4 baseline, 3 training batches and 4+4 evaluation')
    group.add_argument('--overnight',action='store_true')
    group.add_argument('--dispatch',type=Path,help=argparse.SUPPRESS)
    ap.add_argument('--seed',type=int,default=TRAINING["seed"])
    for host in HOSTS:
        ap.add_argument('--resume-'+host,type=Path,metavar='BIN',
                        help='resume this side from a trained U1V2 .bin with adjacent .opt and .json')
    ap.add_argument('--reset-optimizer',action='store_true',help='start resumed policies with zero Adam moments')
    ap.add_argument('--only-faction',choices=HOSTS,help='train one side for all 20 games and evaluate only it')
    ap.add_argument('--german-soviet-games',type=int,
                    help='Soviet Expert games, 7 or 8 of 10 (default 7), German focus 8..18 of 20 (default 16)')
    ap.add_argument('--backbone-anchor-kl',type=float,default=KL,
                    help='joint backbone KL to frozen U1V1, step cap stays 0.01')
    ap.add_argument('--max-rounds',type=int,help='stop after this many batches within the overnight budget')
    ap.add_argument('--eval-latest',action='store_true',help='test the final update instead of ranking rollout parents')
    ap.add_argument('--eval-west',action='store_true',help='also check one German pair each vs AEF and British')
    args=ap.parse_args(argv)
    resume=bool(args.resume_soviet or args.resume_german)
    if args.only_faction and any(getattr(args,'resume_'+h) for h in HOSTS if h!=args.only_faction):
        ap.error('resume must match --only-faction')
    if args.only_faction=='soviet' and args.german_soviet_games is not None:
        ap.error('--german-soviet-games needs German games')
    focus=args.only_faction=='german'
    if args.eval_west and not focus:
        ap.error('--eval-west requires --only-faction german')
    if args.german_soviet_games is None:
        args.german_soviet_games=TRAINING["focus_primary"]["german"] if focus else DUAL
    if args.german_soviet_games not in (range(8,19) if focus else (7,8)):
        ap.error('use 8..18 in German focus or 7..8 in dual mode')
    if not (math.isfinite(args.backbone_anchor_kl) and args.backbone_anchor_kl>0):
        ap.error('--backbone-anchor-kl must be finite and positive')
    if args.max_rounds is not None and (args.max_rounds<1 or args.max_rounds==1 and not args.eval_latest):
        ap.error('use at least two rounds for scored selection or --max-rounds 1 --eval-latest')
    configured=bool(resume or args.only_faction or args.german_soviet_games!=DUAL or
                    args.backbone_anchor_kl!=KL or args.max_rounds or args.eval_latest or args.eval_west)
    if args.reset_optimizer and not resume:
        ap.error('--reset-optimizer requires a resume path')
    if configured and not (args.overnight or args.plan):
        ap.error('use resume and schedule options with --overnight or --plan')
    spec=continuation.plan(args)
    hosts=tuple(spec['versions'])
    if args.plan:
        data=dict(train=train_plan(args.seed,spec['first_round'],spec['german_soviet_games'],args.only_faction),
                  smoke=[] if args.only_faction else smoke_plan(args.seed),
                  evaluation=paired_plan(args.seed,hosts,args.eval_west),seconds=TRAINING["budget_seconds"],commander=FAIRNESS)
        if configured:
            data['continuation']=spec
        print(json.dumps(data,indent=2))
        return 0
    if not args.live:
        ap.error('live game dispatch requires --live')
    if args.dispatch:
        run_worker(args.dispatch)
        return 0
    with exclusive():
        start=time.time()
        budget=TRAINING["short_seconds"] if args.smoke or args.health else TRAINING["budget_seconds"]
        free_space()
        from safety import no_games,authorized
        idle=no_games()
        ownership=authorized()
        digest=DLL.with_suffix('.sha256').read_text('ascii').strip()
        require(sha(DLL)==digest,'unrecognized DLL')
        verified,_=verify()
        run=RUNS/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
        run.mkdir()
        initialize(run/'initial',hosts)
        continuation.stage(run,spec)
        if resume:
            for h,version in spec['versions'].items():
                policy(run,version,h)
        if configured:
            spec['anchors']={h:load(run/'initial'/(h+'.json')) for h in hosts}
        pool=Pool(1 if args.smoke else min(TRAINING["max_workers"],max(1,(os.cpu_count() or 2)//2)),digest)
        save(run/'start.json',dict(seed=args.seed,start=start,budget=budget,workers=pool.workers,dll=pool.bridge,ppo=sha(PPO),
                                   **({'continuation':spec} if configured else {}),
                                   guard=verified,commander=FAIRNESS,processes=idle,account_check=ownership))
        print('Unified 1v1',run,'seconds',budget,'commander',FAIRNESS,flush=True)
        try:
            if args.overnight:
                return overnight(run,pool,args.seed,start+budget,spec)
            fn=short_validation if args.short else health_round if args.health else smoke
            return fn(run,pool,args.seed,start+budget)
        except Exception as exc:
            save(run/'failure.json',dict(error=repr(exc),time=time.time()))
            raise


if __name__=='__main__':
    sys.exit(main())
