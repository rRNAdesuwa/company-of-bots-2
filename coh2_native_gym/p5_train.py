"""P5 research only. No live dispatch or mutation of production weights."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import json
import msvcrt
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import numpy as np
import psutil

import p5_ppo as ppo
from p5_roster import (ROOT, HOSTS, OLD, TRAIN, HOLD, OPPONENTS, CAP, SOFT, hashed, need, sample,
                       seed_for, validate)
from p5_worker import BRIDGE, CHAMP, LEGACY_SHA, gym, save, weights, bind
from p5_scar import CATALOG

MIX = {'5B':(12,8,0,0,0), '5C2':(10,6,4,0,0), '5C3':(8,4,4,4,0),
       '5C4':(8,4,4,2,2), '5C':(6,4,4,3,3)}
BASE = ROOT/'checkpoints_p5'
MODES = ('old','cross','2v2','3v3','4v4')


def mix_for(phase,override=None):
    mix=tuple(map(int,override.split(','))) if override else MIX[phase]
    need(len(mix)==5 and 2<=sum(mix)<=64 and mix[0]>=.30*sum(mix) and
         all((x>0 if y else x==0) for x,y in zip(mix,MIX[phase])),
         'mix must include all unlocked modes, at least 30% old and at most 64 games')
    return mix


def plan(host,counts,seed,purpose,*,holdout=False):
    games=[]
    for mode,count in zip(MODES,counts):
        n=int(mode[0]) if mode[0].isdigit() else 1
        pool=list(OLD if mode=='old' else (HOLD if holdout else TRAIN)[n])
        rng=random.Random(seed_for(seed,host,purpose,mode))
        new=OPPONENTS[host][1:]
        if mode=='cross' and count%len(new):
            start=seed_for(seed,host,'odd-cross')%len(new)
            new=new[start:]+new[:start]
        for i in range(count):
            if i%len(pool)==0:
                rng.shuffle(pool)
            opponent=OPPONENTS[host][0] if mode=='old' else new[i%len(new)] if n==1 else None
            key=f'{purpose}-{host}-{mode}-{i}'
            games.append(sample(key,host,n,seed_for(seed,key),opponent=opponent,
                                map_id=pool[i%len(pool)],holdout=holdout and mode!='old'))
    return sorted(games,key=lambda d:-d['active_per_team'])


def cell(d):
    return ('old' if d['legacy'] else d['slots'][1]['race'] if d['active_per_team']==1
            else '{0}v{0}'.format(d['active_per_team']))


def evaluation(host,mode,n,seed,purpose,holdout):
    # Each cross opponent has its own balanced map rotation and its own gate.
    if mode=='cross':
        groups=OPPONENTS[host][1:]
        out=[]
        for opp in groups:
            pool=list(HOLD[1] if holdout else TRAIN[1])
            rng=random.Random(seed_for(seed,host,purpose,opp))
            for i in range(n):
                if not i%len(pool):
                    rng.shuffle(pool)
                key=f'{purpose}-{host}-{opp}-{i}'
                out.append(sample(key,host,1,seed_for(seed,key),opponent=opp,
                                  map_id=pool[i%len(pool)],holdout=holdout))
        return out
    return plan(host,[n if m==mode else 0 for m in MODES],seed,purpose,holdout=holdout)


def read(path):
    return json.loads(path.read_text('utf8'))


def atomic(path,data):
    tmp=path.with_name(uuid.uuid4().hex+'.tmp')
    with tmp.open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    need(read(tmp)==data,'manifest readback')
    os.replace(tmp,path)


@contextmanager
def exclusive():
    BASE.mkdir(exist_ok=True)
    with (BASE/'pool.lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def engine():
    src=[BRIDGE,gym.BRIDGE_DLL,ROOT/'rl_gym_ext.scar',gym.BASE_SCAR,CATALOG,ROOT/'hook/p5/seat.scar',
         ROOT/'p5_scar.py',ROOT/'p5_worker.py',ROOT/'p5_roster.py',ROOT/'p5_ppo.py',ROOT/'p5_train.py',
         ppo.UPDATE,ppo.PROBE]
    versions={p.name if p!=BRIDGE else 'p5.dll':hashed(p.read_bytes()) for p in src}
    need(versions[gym.BRIDGE_DLL.name]==LEGACY_SHA,'legacy DLL drift')
    return versions


@dataclass(frozen=True)
class Policy:
    model:Path
    sha:str
    opt:Path|None=None


def champion(host):
    a=Policy(*CHAMP[host])
    weights(a.model,host,a.sha)
    return a


def current(side):
    path=side/'accepted.json'
    return load_snapshot(side,read(path)) if path.exists() else champion(side.name)


def load_snapshot(side,info):
    if info=={'origin':side.name}:
        return champion(side.name)
    need(re.fullmatch(r'[a-f0-9]{32}',info['id']),'invalid pointer')
    folder=side/'versions'/info['id']
    need(hashed((folder/'manifest.json').read_bytes())==info['manifest'],'snapshot hash')
    record=read(folder/'manifest.json')
    previous,now=record['engine'],engine()
    # Pin both full engine fingerprints outside this self-hashed file. The
    # reviewed 5B migration changes only logging, diagnostics and L1 options.
    compatible=(previous==now or (record.get('phase')=='5B' and
                read(ROOT/'p5_engine_compat.json')==dict(source=hashed(previous),target=hashed(now))))
    need(compatible and record['gate']['passed'] and record['host']==side.name,
         'incompatible version or incomplete gate')
    a=Policy(folder/'model.bin',record['update']['sha'],folder/'state.opt')
    need(weights(a.model,side.name,a.sha)==record['update']['gen'] and
         hashed(a.opt.read_bytes())==record['update']['opt'],'weight/optimizer mismatch')
    ppo.opt_state(a.opt)
    return a


def independent_anchor(side,policy,gate):
    """L2 failure also restores the last independently checked training head."""
    head=side/'accepted.json'
    good=side/'last_old_check.json'
    need(policy==current(side) and head.exists() and 'old' in gate['groups'],'stale L2')
    if gate['passed']:
        atomic(good,read(head))
        return
    fallback=read(good) if good.exists() else {'origin':side.name}
    if fallback==read(head):
        fallback={'origin':side.name}
        atomic(good,fallback)
    load_snapshot(side,fallback)
    atomic(head,fallback)


def score(rows):
    return dict(n=len(rows),wins=sum(x['v4']['win'] for x in rows),
                delta=sum(x['v4']['delta'] for x in rows)/len(rows))


def l1_options(args):
    return dict(l1_old_floor=args.l1_old_floor,l1_delta_slack=args.l1_delta_slack,
                l1_new_win_slack=args.l1_new_win_slack,l1_new_delta_slack=args.l1_new_delta_slack)


def l1_limits(old,control,*,l1_old_floor=9,l1_delta_slack=0.,l1_new_win_slack=0,l1_new_delta_slack=0.):
    wins=control['wins']
    if old:
        # Either meet the configured floor or win at least seven with a two-win lead.
        floor=max(wins,min(l1_old_floor,max(7,wins+2)))
        return floor,control['delta']-l1_delta_slack
    return max(0,wins-l1_new_win_slack),control['delta']-l1_new_delta_slack


def paired_gate(rows,expected,*,independent=False,comparisons=11,seed=1,diagnostic_pairs=None,
                l1_old_floor=9,l1_delta_slack=0.,l1_new_win_slack=0,l1_new_delta_slack=0.):
    """Require complete interleaved comparisons. No dropping failed or tied maps."""
    need(diagnostic_pairs is None or (not independent and diagnostic_pairs>0),'invalid diagnostic')
    evaluate=independent or diagnostic_pairs is not None
    need(rows and len(rows)==2*len(expected),'missing pairs')
    pairs={}
    for r in rows:
        d=r['roster']
        key=d['episode_id']
        need(key in expected and d==expected[key] and r['passed'] and r['clean'] and
             not r['explore'] and r['v4']['cmd_fail']==0 and r['v4']['cmd_ok']>0 and
             r['role'] in ('control','trial'),'pair provenance')
        pair=pairs.setdefault(key,{})
        need(r['role'] not in pair,'duplicate pair')
        pair[r['role']]=r
    need(pairs.keys()==expected.keys(),'missing games')
    results={}
    for group in sorted(set(map(cell,expected.values()))):
        subset=[pairs[k] for k,d in expected.items() if cell(d)==group]
        trial=[p['trial'] for p in subset]
        control=[p['control'] for p in subset]
        a,b=score(trial),score(control)
        old=group=='old'
        maps=Counter(r['roster']['map_id'] for r in trial)
        if old:
            need(diagnostic_pairs is None,'no short old anchor')
            need(maps==Counter({k:32 if independent else 2 for k in OLD}),'missing legacy anchor map')
        elif diagnostic_pairs is not None:
            need(len(subset)==diagnostic_pairs,'missing diagnostic comparisons')
        else:
            need(len(subset)>=(64 if independent else 8),'missing new-mode comparisons')
        if evaluate:
            floor=max(b['wins'],144 if old else (len(subset)+1)//2)
            delta_floor=b['delta']
        else:
            floor,delta_floor=l1_limits(old,b,l1_old_floor=l1_old_floor,l1_delta_slack=l1_delta_slack,
                                        l1_new_win_slack=l1_new_win_slack,l1_new_delta_slack=l1_new_delta_slack)
        passed=a['wins']>=floor and a['delta']>=delta_floor
        row=dict(trial=a,control=b,floor=floor,delta_floor=delta_floor,maps=dict(maps))
        if evaluate:
            diffs={k:[] for k in maps}
            for t,c in zip(trial,control):
                diffs[t['roster']['map_id']].append(int(t['v4']['win'])-int(c['v4']['win']))
            lower=lower_bound(diffs,comparisons,seed)
            row.update(lower=lower,by_map={k:sum(v) for k,v in diffs.items()})
            passed=passed and lower is not None and ((lower>=0 and min(row['by_map'].values())>=0)
                                                    if old else lower>0)
        row['passed']=bool(passed)
        results[group]=row
    result=dict(passed=all(x['passed'] for x in results.values()),groups=results)
    if diagnostic_pairs is not None:
        result.update(diagnostic=True,pairs_per_group=diagnostic_pairs)
    return result


def lower_bound(diffs,comparisons,seed):
    if sum(np.count_nonzero(v) for v in diffs.values())<8:
        return None
    rng=np.random.default_rng(seed)
    draw=np.zeros(50000)
    for vals in diffs.values():
        draw+=rng.choice(vals,(len(draw),len(vals))).mean(axis=1)/len(diffs)
    return None if draw.std()<1e-10 else float(np.quantile(draw,.05/comparisons))


def publish(side,candidate,record,parent):
    # The parent remains live throughout the trial. Refusal is a no-op on the
    # pointer, covering the actor, value network, both moments and all clocks.
    updates=[*record.get('prior_updates',[]),record['update']]
    need(current(side)==parent and updates[0]['parent']==parent.sha,'stale parent')
    gate=record['gate']
    anchor=gate['groups']['old']
    if not gate['passed']:
        return False
    floor,delta_floor=l1_limits(True,anchor['control'],**record.get('l1',{}))
    need(anchor['passed'] and anchor['floor']==floor and anchor['trial']['n']==anchor['control']['n']==16
         and anchor['trial']['wins']>=floor and anchor['trial']['delta']>=delta_floor
         and all(group['passed'] for group in gate['groups'].values()) and record['engine']==engine(),
         'invalid anchor')
    sha,gen=parent.sha,weights(parent.model,side.name,parent.sha)
    for update in updates:
        need(update['parent']==sha and update['gen']==gen+1,'broken update chain')
        sha,gen=update['sha'],update['gen']
    key=uuid.uuid4().hex
    folder=side/'versions'/key
    folder.parent.mkdir(parents=True,exist_ok=True)
    # An incomplete write must not be mistaken for a durable version.
    with tempfile.TemporaryDirectory(dir=candidate) as stage:
        draft=Path(stage)/key
        draft.mkdir()
        for name,digest in [('model.bin',sha),('state.opt',record['update']['opt'])]:
            with (draft/name).open('xb') as out:
                out.write((candidate/name).read_bytes())
                out.flush()
                os.fsync(out.fileno())
            need(hashed((draft/name).read_bytes())==digest,'checkpoint readback')
        need(weights(draft/'model.bin',side.name,sha)==gen,'checkpoint generation')
        ppo.opt_state(draft/'state.opt')
        atomic(draft/'manifest.json',record)
        pointer=dict(id=key,manifest=hashed((draft/'manifest.json').read_bytes()))
        need(current(side)==parent,'changed parent')
        draft.rename(folder)
    atomic(side/'accepted.json',pointer)
    return True



class Pool:
    """Fresh subprocess per game. Slowest requested mode determines the pool cap."""
    def __init__(self,args,work,log):
        self.args,self.work,self.log=args,work,log
        self.versions=engine()
        self.lock=threading.Lock()
        self.ready=0.
        self.failed=threading.Event()

    def one(self,entry):
        d,policy,role=entry
        with self.lock:
            need(not self.failed.is_set(),'pool cancelled')
            time.sleep(max(0,self.ready-time.monotonic()))
            need(psutil.virtual_memory().available>8*2**30,'insufficient memory')
            self.ready=time.monotonic()+3.
        name=f'{d["episode_id"]}-{role}'
        out=self.work/name
        out.mkdir()
        dest=self.log/name
        dest.mkdir()
        need(len(str(out))<200,'path too long')
        task=dict(model=str(policy.model),sha=policy.sha,explore=role=='train',dll=self.versions['p5.dll'],
                  roster=d,soft=self.args.soft_timeout,hard=self.args.hard_timeout)
        save(out/'task.json',task)
        save(dest/'task.json',task)
        try:
            res=subprocess.run([sys.executable,'-B',ROOT/'p5_worker.py',out],cwd=ROOT,
                               creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True,text=True)
            (dest/'worker.log').write_text(res.stdout+res.stderr,'utf8')
            for file in ('native.log','warnings.txt','result.json'):
                if (out/file).is_file():
                    shutil.copyfile(out/file,dest/file)
            need(not res.returncode,f'{name} failed, see {dest}')
            r=read(out/'result.json')
            need(r['roster']==d and r['explore']==task['explore'] and r['model_sha']==policy.sha and
                 r['gen']==weights(policy.model,d['host'],policy.sha) and
                 r['bridge']==(LEGACY_SHA if d['legacy'] else task['dll']),'worker provenance')
            bind(d,r['players'])
            file=out/'game.traj'
            data=file.read_bytes()
            r.update(role=role,v4=ppo.v4(data,r))
            r['stats']=ppo.rollout_stats(data,policy.opt if role=='train' else None)
            if role!='train':
                file.unlink()
            save(dest/'result.json',r)
            print(name,r['vp'],'commands',r['v4']['cmd_ok'],flush=True)
            return r,file
        except BaseException:
            self.failed.set()
            raise

    def run(self,entries):
        need(entries and self.versions==engine(),'batch engine drift')
        cap=min(self.args.workers,*(CAP[d['active_per_team']] for d,_,_ in entries))
        cap=min(cap,max(1,int((psutil.virtual_memory().available/2**30-12)/4.2)))
        with ThreadPoolExecutor(cap) as executor:
            items=list(executor.map(self.one,entries))
        need(self.versions==engine(),'batch engine changed')
        return items

    def evaluate(self,games,trial,control,seed,independent=False):
        entries=[]
        rng=random.Random(seed)
        expected={d['episode_id']:d for d in games}
        need(len(expected)==len(games),'duplicate cases')
        for d in games:
            pair=[(d,control,'control'),(d,trial,'trial')]
            rng.shuffle(pair)
            entries.extend(pair)
        rows=[r for r,_ in self.run(entries)]
        options={}
        if not independent:
            options=(l1_options(self.args) if self.args.action=='train'
                     else dict(diagnostic_pairs=self.args.eval_pairs))
        return paired_gate(rows,expected,independent=independent,seed=seed,**options)


def train_one(pool,side,source,seed,attempt,*,batches=1):
    """One atomic segment. Only the last candidate can become a training head."""
    args=pool.args
    mix=mix_for(args.phase,args.mix)
    # A later run cannot silently stop checking a previously trained team size.
    if source.opt is not None:
        prior=read(source.model.parent/'manifest.json')['mix']
        need(all(new or not old for new,old in zip(mix,prior)),'cannot drop an unlocked mode')
    anchor=evaluation(side.name,'old',16,seed,'anchor',False)
    regressions=[d for mode,n in zip(MODES[1:],mix[1:]) if n
                 for d in evaluation(side.name,mode,8,seed,'guard-'+mode,False)]
    mults=[getattr(args,'lr_'+k+'_mult') for k in ppo.GROUPS[:4]]
    trial=source
    updates=[]
    for i in range(batches):
        batch_seed=seed if i==0 else seed_for(seed,'batch',i+1)
        suffix='' if i==0 else f'-{i+1}'
        games=plan(side.name,mix,batch_seed,'rollout'+suffix)
        schedule=dict(train=games,seed=batch_seed,source=trial.sha)
        log_suffix=f'-{i+1}' if i+1<batches else ''
        if i+1==batches:
            schedule.update(anchor=anchor,regression=regressions)
        save(pool.log/f'schedule{log_suffix}.json',schedule)
        records=pool.run([(d,trial,'train') for d in games])
        candidate=pool.work/('candidate'+suffix)
        if updates:
            need(hashed(trial.opt.read_bytes())==updates[-1]['opt'],'intermediate optimizer drift')
        update=ppo.update(candidate,side.name,trial.model,trial.sha,trial.opt,records,mults,args.lr,args.epochs,source)
        save(pool.log/f'update{log_suffix}.json',update)
        need(update['parent']==trial.sha,'wrong update parent')
        updates.append(update)
        trial=Policy(candidate/'model.bin',update['sha'],candidate/'state.opt')
    gate=pool.evaluate(anchor,trial,champion(side.name),seed)
    if gate['passed']:
        new=pool.evaluate(regressions,trial,source,seed_for(seed,'guard'))
        need(set(new['groups'])==set(map(cell,regressions)),'missing regression group')
        gate['groups'].update(new['groups'])
        gate['passed']=new['passed']
    save(pool.log/'gate.json',gate)
    record=dict(update=update,prior_updates=updates[:-1],l1=l1_options(args),
                gate=gate,engine=pool.versions,host=side.name,attempt=attempt,
                seed=seed,phase=args.phase,mix=list(mix),kind='training_snapshot')
    return publish(side,candidate,record,source)


def baseline(args,side,policy):
    """Unpaired, non-exploring measurement. Never touch attempt counters or holdouts."""
    need(policy.opt is not None,'baseline requires an accepted P5 snapshot')
    seed=seed_for(args.seed,side.name,'baseline',args.mode)
    games=evaluation(side.name,args.mode,args.baseline_games,seed,'baseline',False)
    log=side/'baselines'/uuid.uuid4().hex
    log.mkdir(parents=True)
    print('BASELINE',log,policy.sha,flush=True)
    with tempfile.TemporaryDirectory(prefix='.gym_pool_p5_',dir=ROOT) as temp:
        pool=Pool(args,Path(temp),log)
        save(log/'start.json',dict(args=vars(args),seed=seed,source=policy.sha,engine=pool.versions))
        save(log/'schedule.json',games)
        rows=[r for r,_ in pool.run([(d,policy,'baseline') for d in games])]
    need(len(rows)==len(games) and all(
        r['roster']==d and not d['holdout'] and not r['explore'] and r['role']=='baseline'
        and r['passed'] and r['clean'] and r['model_sha']==policy.sha
        and r['v4']['cmd_ok']>0 and not r['v4']['cmd_fail'] for r,d in zip(rows,games)),
        'incomplete baseline or wrong policy')
    groups={}
    for key in sorted(set(map(cell,games))):
        subset=[r for r in rows if cell(r['roster'])==key]
        maps=sorted({r['roster']['map_id'] for r in subset})
        groups[key]=dict(**score(subset),by_map={
            m:score([r for r in subset if r['roster']['map_id']==m]) for m in maps})
    need(current(side)==policy,'baseline head changed')
    atomic(log/'summary.json',dict(diagnostic=True,source=policy.sha,groups=groups))
    print(side.name,groups,flush=True)
    return True


def run_side(args,side):
    side.mkdir(parents=True,exist_ok=True)
    champ=champion(side.name)
    accepted=current(side)
    if args.action=='baseline':
        return baseline(args,side,accepted)
    if args.action=='eval' and accepted.sha==champ.sha:
        print('REFUSED',side.name,'no accepted P5 candidate on this side',flush=True)
        return False
    result=True
    old=args.action=='eval' and args.mode=='old'
    diagnostic=args.action=='eval' and args.eval_pairs is not None and args.eval_pairs<64
    for index in range(0,args.batches if args.action=='train' else 1,args.gate_every):
        attempt=uuid.uuid4().hex
        log=side/'attempts'/attempt
        log.mkdir(parents=True)
        # A monotonically allocated attempt index survives failed work and restarts.
        count=sum(1 for _ in (side/'attempts').iterdir())
        seed=seed_for(args.seed,side.name,args.action,count)
        save(log/'start.json',dict(args=vars(args),seed=seed,attempt=count,source=accepted.sha,champion=champ.sha))
        print(side.name,attempt,'seed',seed,flush=True)
        with tempfile.TemporaryDirectory(prefix='.gym_pool_p5_',dir=ROOT) as temp:
            pool=Pool(args,Path(temp),log)
            try:
                if args.action=='train':
                    result=train_one(pool,side,accepted,seed,attempt,
                                     batches=min(args.gate_every,args.batches-index))
                else:
                    n=256 if old else (args.eval_pairs or 64)
                    # Keep progress checks off the independent holdout maps and out of its reports.
                    purpose='diagnostic' if diagnostic else 'independent'
                    games=evaluation(side.name,args.mode,n,seed,purpose,not old and not diagnostic)
                    save(log/'schedule.json',games)
                    gate=pool.evaluate(games,accepted,champ,seed,not diagnostic)
                    save(log/f'{purpose}.json',gate)
                    result=gate['passed']
                    if old:
                        independent_anchor(side,accepted,gate)
                previous=accepted
                accepted=current(side)
                if args.action=='train' and not result or args.action=='eval' and (result or not old):
                    need(accepted==previous,'unexpected promotion')
                save(log/'outcome.json',dict(passed=result,diagnostic=diagnostic,head=accepted.sha,prior=previous.sha,
                                             promoted=result and accepted!=previous,
                                             rolled_back=not result and (args.action=='train' or accepted!=previous)))
                label='PASS' if result else 'REFUSED'
                if diagnostic:
                    label='DIAGNOSTIC '+label
                print(label,side.name,accepted.sha,flush=True)
                if not result:
                    break
            except Exception as exc:
                need(current(side)==accepted,'unexpected head change')
                save(log/'outcome.json',dict(passed=False,head=accepted.sha,prior=accepted.sha,
                                             error=str(exc),promoted=False,rolled_back=args.action=='train'))
                if args.action=='train' and isinstance(exc,(ValueError,struct.error)) and engine()==pool.versions:
                    print('REFUSED',side.name,accepted.sha,str(exc),flush=True)
                    return False
                raise
            finally:
                need(champion(side.name)==champ,'frozen origin changed')
    return result


def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['train','eval','plan','baseline'])
    ap.add_argument('--run',default='main')
    ap.add_argument('--host',choices=(*HOSTS,'both'),default='both')
    ap.add_argument('--phase',choices=MIX,default='5B')
    ap.add_argument('--mode',choices=MODES,default='old')
    ap.add_argument('--mix',help='old,cross,2v2,3v3,4v4 game counts per host')
    ap.add_argument('--batches',type=int,default=1)
    ap.add_argument('--gate-every',type=int,default=1,
                    help='train batches per L1 gate (also gate a final partial segment)')
    ap.add_argument('--l1-old-floor',type=int,default=9,help='ordinary L1 old wins out of 16')
    ap.add_argument('--l1-delta-slack',type=float,default=0.,help='allowed L1 old mean VP deficit')
    ap.add_argument('--l1-new-win-slack',type=int,default=0,help='allowed L1 win deficit per new group')
    ap.add_argument('--l1-new-delta-slack',type=float,default=0.,help='allowed L1 mean VP deficit per new group')
    ap.add_argument('--baseline-games',type=int,help='accepted snapshot games per group on training maps, no gate')
    ap.add_argument('--eval-pairs',type=int,
                    help='pairs per cross opponent or team size (below 64 is diagnostic only)')
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--soft-timeout',type=int)
    ap.add_argument('--hard-timeout',type=int)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--lr',type=float,default=.0001)
    ap.add_argument('--epochs',type=int,default=1)
    for group in ppo.GROUPS[:4]:
        ap.add_argument('--lr-'+group+'-mult',type=float,default=float(group=='pt'))
    return ap


def main(argv=None):
    args=parser().parse_args(argv)
    need(re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.run) and args.batches>=1 and args.workers>=1
         and args.seed>=0 and 0<args.lr<1 and args.epochs>=1,'arguments')
    need(args.gate_every>=1 and 0<=args.l1_old_floor<=16 and 0<=args.l1_new_win_slack<=8
         and np.isfinite(args.l1_delta_slack) and args.l1_delta_slack>=0
         and np.isfinite(args.l1_new_delta_slack) and args.l1_new_delta_slack>=0,'L1 arguments')
    need((args.baseline_games is None and args.action!='baseline') or
         (args.action=='baseline' and (args.baseline_games or 0)>0),'baseline requires --baseline-games > 0')
    need(args.eval_pairs is None or (args.action=='eval' and args.mode!='old' and args.eval_pairs>0),
         '--eval-pairs requires cross or team eval and a positive count')
    mix=mix_for(args.phase,args.mix)
    mults=[getattr(args,'lr_'+k+'_mult') for k in ppo.GROUPS[:4]]
    need(np.isfinite(mults).all() and min(mults)>=0 and max(mults)>0,'learning groups')
    sizes=([max(1,MODES.index(args.mode))] if args.action in ('eval','baseline')
           else [max(1,j) for j,n in enumerate(mix) if n])
    for n in sizes:
        value=SOFT[n] if args.soft_timeout is None else args.soft_timeout
        need(value>0 and (args.hard_timeout is None or args.hard_timeout>value),'timeout')
    sides=HOSTS if args.host=='both' else (args.host,)
    if args.action=='plan':
        print(json.dumps({s:plan(s,mix,seed_for(args.seed,s,'train',1),'rollout') for s in sides},indent=2))
        return 0
    status=0
    with exclusive():
        for host in sides:
            need(not any((p.info['name'] or '').lower() in ('coh2battle.exe','reliccoh2.exe')
                         for p in psutil.process_iter(['name'])),'game already running')
            side=BASE/args.run/host
            need(side.resolve()==side and BASE.resolve()==BASE,'nonlocal job')
            if not run_side(args,side):
                status=2
    return status


if __name__=='__main__':
    sys.exit(main())

