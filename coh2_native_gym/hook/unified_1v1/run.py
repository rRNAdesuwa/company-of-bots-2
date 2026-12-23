"""Unified 1v1. No dispatch without an explicit --live. Run --plan offline."""
import argparse
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import json
import math
import msvcrt
import os
import shutil
import subprocess
import sys
import tempfile
import time
import psutil
from policy import ROOT, BUILD, DLL, PPO, HOSTS, ACTIONS, RUNS, require, sha, weights, warm

sys.path[:0]=[str(BUILD/'python'),str(ROOT)]
from episodes import FAIRNESS, Pool, free_space, load, run_worker, save
from schedule import train_plan, smoke_plan, paired_plan, select, admissible, summary, paired_report
from guard import verify

HERE=Path(__file__).resolve().parent


def initialize(folder):
    folder.mkdir()
    for host in HOSTS:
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


def optimize(parent,anchor,dest,rows,work):
    host=parent.stem
    files=[work/(r['key']+'.traj') for r in rows]
    try:
        meta=load(parent.with_suffix('.json'))
        require(len(files)>=9 and len({r['digest'] for r in rows})==len(rows) and
                all(r['sha']==meta['sha'] and r['host']==host and r['role']=='train' and r['explore']
                and sha(f)==r['traj_sha'] for f,r in zip(files,rows)),'training provenance')
        before=parent.with_suffix('.opt')
        child=dest/(host+'.bin')
        after=child.with_suffix('.opt')
        cmd=[PPO,anchor,parent,before if before.exists() else '-',child,after,*files]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=240,creationflags=subprocess.CREATE_NO_WINDOW)
        require(p.returncode==0,'native PPO: '+p.stderr[-500:])
        report=json.loads(p.stdout)
        require(all(math.isfinite(x) and x>=0 for x in report['kl']+report['anchor']) and
                sum(report['kl'])<=.01,'invalid KL')
        if report['epochs']:
            require(sum(report['anchor'])<=.01 and sha(child)!=meta['sha'] and
                    weights(child,host,sha(child))==meta['gen']+1 and
                    after.stat().st_size==16+8*99081,'bad joint update')
            status=dict(gen=meta['gen']+1,sha=sha(child),opt=sha(after),parent=meta['sha'])
            save(child.with_suffix('.json'),status)
            report.update(status)
        else:
            require(not child.exists() and not after.exists(),'incorrect rollback')
        return report
    finally:
        for f in files:
            f.unlink(missing_ok=True)


def scratch():
    return tempfile.TemporaryDirectory(prefix='.gym_pool_p5_u1_',dir=ROOT)


def batch(run,number,versions,pool,seed,deadline):
    name=f'round_{number:04d}'
    folder=run/name
    folder.mkdir()
    jobs=[]
    parents={h:policy(run,versions[h],h) for h in HOSTS}
    for d in train_plan(seed,number):
        host=d['host']
        jobs.append((d,'train',versions[host],parents[host]))
    start=time.monotonic()
    updated=versions.copy()
    info=dict(round=number,parents=versions,updates={},commander=FAIRNESS)
    with scratch() as tmp:
        work=Path(tmp)
        games=pool.series(folder,work,jobs,'train',deadline)
        info.update(games=games,accepted=admissible(games),rollout_seconds=time.monotonic()-start)
        if info['accepted']:
            for host in HOSTS:
                rows=[r for r in games if r['host']==host and not r.get('error')]
                rep=optimize(parents[host],policy(run,'initial',host),folder,rows,work)
                if rep['epochs']:
                    updated[host]=name
                info['updates'][host]=rep
        # TemporaryDirectory removes any rejected batch without promoting it.
    info.update(seconds=time.monotonic()-start,versions=updated,
                results={h:summary([r for r in games if not r.get('error') and r['host']==h]) for h in HOSTS})
    save(folder/'complete.json',info)
    save(run/'latest.json',dict(round=number,versions=updated))
    print(name,'accepted',info['accepted'],[(h,s['wins'],s['n'],s['mean_dvp']) for h,s in info['results'].items()],
          'seconds',round(info['seconds']),flush=True)
    return info


def smoke(run,pool,seed,deadline):
    jobs=[(d,'smoke','initial',policy(run,'initial',d['host'])) for d in smoke_plan(seed)]
    with scratch() as tmp:
        rows=pool.series(run,Path(tmp),jobs,'smoke',deadline)
    covered={a:sum(r['actions'][a]['effective'] for r in rows if not r.get('error')) for a in ACTIONS}
    healthy=len(rows)==5 and not any(r.get('error') for r in rows)
    ok=healthy and all(covered.values())
    result=dict(healthy=healthy,all_seven_confirmed=ok,effective=covered,games=rows,commander=FAIRNESS)
    save(run/'smoke.json',result)
    print('health',healthy,'status=2',covered,'evidence',run/'smoke.json')
    return 0 if ok else 3 if healthy else 2


def evaluate(run,history,pool,seed,deadline):
    best={h:select(history,h) for h in HOSTS}
    if not all(best.values()):
        return dict(complete=False,reason='no scored trained checkpoint',selected=best)
    jobs=[]
    for d,role in paired_plan(seed):
        host=d['host']
        version='initial' if role=='base' else best[host]
        jobs.append((d,role,version,policy(run,version,host)))
    folder=run/'evaluation'
    folder.mkdir()
    save(folder/'selection.json',best)
    with scratch() as tmp:
        games=pool.series(folder,Path(tmp),jobs,'eval',deadline)
    report=paired_report(games)
    report.update(complete=all(report[h]['complete'] for h in HOSTS),games=games,selected=best,
                  deterministic_policy=True,world_seed_verified=False,commander=FAIRNESS)
    save(folder/'report.json',report)
    return report


def reserve(history):
    # Latest pooled wall time already includes startup and the straggler.
    # Schedule the next 20 only if ~32 deterministic games can still fit.
    valid=[s for s in history if s['accepted']][-4:]
    if not valid:
        return 2400,1200
    seconds=sum(r['rollout_seconds'] for r in valid)/len(valid)
    return max(180,seconds*1.8+60),sum(r['seconds'] for r in valid)/len(valid)


def overnight(run,pool,seed,deadline):
    versions=dict.fromkeys(HOSTS,'initial')
    history=[]
    failed=0
    while True:
        budget,cost=reserve(history)
        if deadline-time.time()<budget+cost:
            break
        number=len(history)+1
        free_space()
        info=batch(run,number,versions,pool,seed,deadline-budget*.85)
        history.append(info)
        versions=info['versions']
        failed=0 if info['accepted'] else failed+1
        if failed>=3:
            # Repeated bad rosters or auth failures should not consume 10h.
            break
        if failed:
            time.sleep(10*failed)
    report=evaluate(run,history,pool,seed,deadline)
    scores={h:summary([r for b in history for r in b['games'] if r['host']==h and not r.get('error')])
            for h in HOSTS}
    save(run/'summary.json',dict(rounds=len(history),training=scores,invalid_batches=sum(not b['accepted'] for b in history),
         skipped=sum(bool(r.get('error')) for b in history for r in b['games']),versions=versions,
         evaluation=report,remaining_seconds=deadline-time.time(),commander=FAIRNESS))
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
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true')
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--plan',action='store_true')
    group.add_argument('--smoke',action='store_true')
    group.add_argument('--overnight',action='store_true')
    group.add_argument('--dispatch',type=Path,help=argparse.SUPPRESS)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if args.plan:
        print(json.dumps(dict(train=train_plan(args.seed,1),smoke=smoke_plan(args.seed),
                              evaluation=paired_plan(args.seed),seconds=36000,commander=FAIRNESS),indent=2))
        return 0
    if not args.live:
        ap.error('live game dispatch requires --live')
    if args.dispatch:
        run_worker(args.dispatch)
        return 0
    with exclusive():
        start=time.time()
        budget=120 if args.smoke else 36000
        free_space()
        verified,_=verify()
        run=RUNS/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
        run.mkdir()
        initialize(run/'initial')
        pool=Pool(4,sha(DLL))
        save(run/'start.json',dict(seed=args.seed,start=start,budget=budget,workers=4,dll=pool.bridge,ppo=sha(PPO),
                                   guard=verified,commander=FAIRNESS))
        print('Unified 1v1',run,'seconds',budget,'commander',FAIRNESS,flush=True)
        try:
            return (smoke if args.smoke else overnight)(run,pool,args.seed,start+budget)
        except Exception as exc:
            save(run/'failure.json',dict(error=repr(exc),time=time.time()))
            raise


if __name__=='__main__':
    sys.exit(main())
