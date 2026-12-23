"""Full Hotfix 3 regression. No world launch without --live."""
import argparse
from datetime import datetime
import os,time
from pathlib import Path
import run,safety
from policy import RUNS,BUILD,DLL,PPO,HOSTS,require,sha
from episodes import Pool,save,load,free_space,FAIRNESS
from schedule import paired_plan,paired_report,summary

def snapshot():
    here=Path(__file__).resolve().parent
    return {f.name:sha(f) for f in here.iterdir() if f.suffix in ('.cpp','.inc','.scar','.h') or
            f.name in ('policy.py','scar.py','episodes.py','bridge.py','runtime_overlay.py','overlay.py',
                       'safety.py','schedule.py','weapons.py','run.py','validate3.py',
                       'continuation.py','pool_storage.py')}

def live(args):
    with run.exclusive():
        idle=safety.no_games()
        verified=run.verify()[0]
        account=safety.authorized()
        digest=sha(DLL)
        require(DLL.with_suffix('.sha256').read_text().strip()==digest,'unrecognized DLL')
        start=time.time()
        free_space()
        root=RUNS/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
        root.mkdir()
        run.initialize(root/'initial')
        pool=Pool(args.workers,digest)
        src=snapshot()
        deadline=start+14400
        save(root/'start.json',dict(seed=42,start=start,workers=pool.workers,dll=digest,ppo=sha(PPO),
             guard=verified,commander=FAIRNESS,processes=idle,account_check=account,source=src,rounds=args.rounds))
        print(root,flush=True)
        versions=dict.fromkeys(HOSTS,'initial')
        def deterministic(role):
            require(snapshot()==src,'source changed')
            path=root/role
            path.mkdir()
            jobs=[(d,role,versions[d['host']],run.policy(root,versions[d['host']],d['host']))
                for d,tag in paired_plan(42) if tag==role]
            with run.scratch() as tmp:
                rows=pool.series(path,Path(tmp),jobs,'eval',deadline)
            save(path/'report.json',rows)
            require(len(rows)==16 and all(not (g.get('error') or g['prefix'] or g['explore'] or g['rec'])
                     for g in rows),'eval ingestion')
            for h in HOSTS:
                v=summary([g for g in rows if g['host']==h])
                print(role,h,v['wins'],v['mean_dvp'],v['t4'],v['medium'],v['capture'],flush=True)
            return rows
        try:
            base=deterministic('base')
            for number in range(1,args.rounds+1):
                require(snapshot()==src,'source changed')
                info=run.batch(root,number,versions,pool,42,deadline)
                require(info['accepted'] and all(info['updates'][h]['epochs'] for h in HOSTS),'training failure')
                versions=info['versions']
            candidate=deterministic('candidate') if args.rounds else []
            evaluation=paired_report(base+candidate) if args.rounds else {}
            require(not args.rounds or all(evaluation[h]['complete'] for h in HOSTS),'incomplete')
            save(root/'summary.json',dict(versions=versions,evaluation=evaluation,world_seed_verified=False,
                 protected=run.verify()[0],processes=safety.no_games(),rounds=args.rounds,seconds=time.time()-start))
        except Exception as e:
            save(root/'failure.json',dict(error=repr(e),time=time.time()))
            raise
        print('verified',root,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true',required=True)
    ap.add_argument('--workers',type=int,default=10,choices=range(1,11))
    ap.add_argument('--rounds',type=int,default=2,choices=(0,2,3))
    live(ap.parse_args())
