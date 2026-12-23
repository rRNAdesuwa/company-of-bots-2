"""Regression coverage for the closed training loop. No live adapter launches."""
from collections import Counter
from pathlib import Path
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

import episodes
import run
import schedule
import u_roster as ro
import u_reader
from policy import ACTIONS, ROOT, PPO, BUILD, HOSTS, sha, weights, warm
from test_joint import fixture


@pytest.mark.parametrize('seed',[0,42,372])
def test_mixtures(seed):
    counts=Counter()
    for i in range(1,17):
        jobs=schedule.train_plan(seed,i)
        assert jobs==schedule.train_plan(seed,i)
        assert len({d['digest'] for d in jobs})==20
        for d in jobs:
            assert not d['legacy'] and len(ro.validate(d))==2
            assert d['slots'][1]['difficulty']==3 and d['slots'][0]['controller']=='human'
            assert not ro.request(d,600).runtime.save_replays
        for h in HOSTS:
            rows=[r for r in jobs if r['host']==h]
            assert len(rows)==10 and set(r['map_id'] for r in rows)==set(ro.OLD)
            opp=Counter(d['slots'][1]['race'] for d in rows)
            assert set(opp)==set(ro.OPPONENTS[h]) and opp[ro.OPPONENTS[h][0]]==7
            counts.update(opp)
    assert counts==Counter(german=112,soviet=112,west_german=48,aef=24,british=24)
    assert len({ro.validate(d) for d in schedule.smoke_plan(seed)})==5
    plan=schedule.paired_plan(seed)
    assert len(plan)==32
    for a,b in zip(plan[::2],plan[1::2]):
        assert a[0]==b[0] and a[1]!=b[1]


def test_bad_pairings():
    for races in [('soviet','british'),('german','west_german'),('soviet','german','aef','west_german')]:
        with pytest.raises(ValueError):
            ro.make('bad',races,'crossroads',42)


def test_limits():
    assert episodes.limits('train',0)['limit']==300 and episodes.limits('train',1)['limit']==600
    assert schedule.admissible([{}]*19+[dict(error='timeout')])
    assert not schedule.admissible([{}]*18+[dict(error='timeout')]*2)
    assert not schedule.admissible([{}]*19)


def test_job_object():
    # Validate the actual Windows job structure on a throwaway Python process.
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[BUILD/'python',ROOT,Path(__file__).parent])))
    subprocess.run([sys.executable,'-B','-c','from episodes import confine; confine()'],env=env,check=True,timeout=20)


def test_dispatch_guard():
    for flag in ('--smoke','--overnight'):
        result=subprocess.run([sys.executable,'-B',Path(run.__file__),flag],capture_output=True,text=True)
        assert result.returncode==2 and 'requires' in result.stderr


@pytest.mark.parametrize('failure',[OSError(22,'Invalid argument'),subprocess.TimeoutExpired('synthetic',300)])
def test_retry(tmp_path,monkeypatch,failure):
    pool=episodes.Pool(1,'fixture')
    seen=[]
    def attempt(out,dest,task,model):
        seen.append(task)
        (out/'game.traj').write_bytes(b'junk')
        if len(seen)==1:
            raise failure
        (out/'game.traj').write_bytes(b'good')
        return dict(win=True)
    monkeypatch.setattr(episodes,'run_attempt',attempt)
    monkeypatch.setattr(episodes,'free_space',lambda:None)
    monkeypatch.setattr(episodes.time,'sleep',lambda _:None)
    monkeypatch.setattr(episodes.psutil,'virtual_memory',lambda:type('Memory',(),dict(available=20*1024**3)))
    work=tmp_path/'work'
    work.mkdir()
    d=schedule.train_plan(42,1)[0]
    jobs=[(d,'train','initial',BUILD/(d['host']+'.bin'))]
    row,=pool.series(tmp_path,work,jobs,'train',time.time()+900)
    assert row['win'] and len(row['attempts'])==1
    assert [r['limit'] for r in seen]==[300,600] and seen[0]['roster']==seen[1]['roster']
    f,=work.rglob('*.traj')
    assert f.read_bytes()==b'good'


def test_bad_log():
    with pytest.raises(ValueError):
        episodes.log_counts('TTC2_LOCK side=soviet blocked=CAP')
    with pytest.raises(ValueError):
        episodes.log_counts('TTC2_READ side=soviet t=1.000 id=1 sid=3 act=2 status=2 target=3')


def test_corrupt_traj(tmp_path):
    parent=warm('soviet',tmp_path/'s.bin')
    f,*_=fixture('soviet','german',tmp_path/'source',model=parent)
    raw=f.read_bytes()
    h=u_reader.HEADER.unpack_from(raw)
    m,i,p=h[7:10]
    suffix=128+660*m+444*i+1556*p
    for data in (raw[:-1],raw+b'0',raw[:104]+bytes(4)+raw[108:],
                 raw[:suffix+16]+bytes([255]*4)+raw[suffix+20:],
                 raw[:128+164*4]+struct.pack('<f',.1)+raw[128+165*4:],
                 raw[:-4]+bytes(4)):
        f.write_bytes(data)
        probe=subprocess.run([PPO,'--verify',parent,f,'1'],capture_output=True)
        assert probe.returncode!=0


def synthetic_episode(folder,h,o,seed,model,win):
    file,counts,log=fixture(h,o,folder,seed=seed,model=model,win=win)
    data=file.read_bytes()
    hdr=u_reader.HEADER.unpack_from(data)
    m,i,p=hdr[7:10]
    suffix=128+660*m+444*i+1556*p
    _,pid,_,n=episodes.SUFFIX.unpack_from(data,suffix)
    diag={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',re.search('P5_END (.+)',log)[1])}
    d=ro.make('fixture'+str(seed),[h,o],'crossroads',seed)
    r=dict(roster=d,pid=pid,passed=True,clean=True,exited=True,isolated=True,blocker=True,rec=0,
           auth=3,explore=True,traj_sha=sha(file),winner=int(not win),vp=[500*win,500*(not win)],
           gen=hdr[26],P5_WIRE=dict(frames=m,failed=0),P5_END=diag,units_seen=log.count('UNIT_SEEN t='),
           capture_events=diag['captures'])
    actions=episodes.log_counts(log)
    stats=episodes.inspect_episode(file,r,model,actions)
    assert stats['reward']==pytest.approx(3.9 if win else -3.9)
    assert n==counts[-1]>0
    x=np.ndarray((n,160),'<f4',data,suffix+16+4*p+68,strides=(708,4))
    assert np.all((x[:,156:159]>=0)&(x[:,156:159]<=1)) and np.any(x[:,156]>0)
    return file,dict(stats,actions=actions,sha=sha(model),gen=hdr[26],host=h,role='train',map='crossroads',
                     digest=d['digest'],explore=True,opponent=o,key=d['episode_id'],traj_sha=sha(file))


@pytest.mark.parametrize('h',HOSTS)
def test_two_rounds(tmp_path,h):
    run.initialize(tmp_path/'initial')
    source=run.policy(tmp_path,'initial',h)
    parent=source
    for step in (1,2):
        rows=[]
        dest=tmp_path/f'round_{step:04d}'
        dest.mkdir()
        for j in range(10):
            seed=40+10*step+j
            opp=ro.OPPONENTS[h][0 if j<7 else 1+j%(len(ro.OPPONENTS[h])-1)]
            path,r=synthetic_episode(dest/f'fixture{seed}',h,opp,seed,parent,j%2==0)
            path.rename(tmp_path/(r['key']+'.traj'))
            rows.append(r)
        audit=run.optimize(parent,source,dest,rows,tmp_path)
        assert not list(tmp_path.rglob('*.traj'))
        assert audit['epochs'] and sum(audit['kl'])<=.01 and sum(audit['anchor'])<=.01
        child=run.policy(tmp_path,dest.name,h)
        a,b=(np.fromfile(path,'<f4',offset=16) for path in [parent,child])
        starts=(0,64376,96472,97961,99081)
        assert all(np.any(a[i:j]!=b[i:j]) for i,j in zip(starts,starts[1:]))
        print(h,step,audit)
        parent=child


def test_candidate_and_pair_filter():
    history=[]
    for step in range(3):
        rows=[]
        for j,d in enumerate(schedule.train_plan(42,step)):
            rows.append(dict(version='initial' if step==0 else f'round_{step:04d}',
                             host=d['host'],win=step==1,delta=200 if step==2 else -20,
                             opponent=d['slots'][1]['race']))
        history.append(dict(accepted=True,games=rows))
    for h in HOSTS:
        assert schedule.select(history,h)=='round_0001'
    rows=[]
    for d,role in schedule.paired_plan(42):
        rows.append(dict(role=role,host=d['host'],map=d['map_id'],digest=d['digest'],bridge='dll',
                         explore=False,delta=200 if role=='candidate' else -300,win=role=='candidate',
                         t3=0,t4=0,medium=0,capture=0,cmd_fail=0,actions=episodes.empty_actions()))
    report=schedule.paired_report(rows)
    assert report['soviet']['win_delta']==8 and report['german']['mean_dvp_delta']==500
    assert not schedule.paired_report(rows[1:])['soviet']['complete']
    rows[0]['digest']='bad'
    with pytest.raises(ValueError):
        schedule.paired_report(rows)


def test_rejected_batch_never_promoted(tmp_path,monkeypatch):
    run.initialize(tmp_path/'initial')
    versions=dict.fromkeys(HOSTS,'initial')
    class Fake:
        def series(self,folder,work,jobs,purpose,deadline):
            (work/'leftover.traj').write_bytes(b'partial')
            return [dict(error='timeout',host=d['host']) for d,*_ in jobs]
    monkeypatch.setattr(run,'scratch',lambda:tempfile.TemporaryDirectory(dir=tmp_path))
    info=run.batch(tmp_path,1,versions,Fake(),42,time.time()+900)
    assert not info['accepted'] and not info['updates'] and info['versions']==versions
    assert not list(tmp_path.rglob('*.traj'))
    assert not run.evaluate(tmp_path,[info],Fake(),42,time.time()+900)['complete']


@pytest.mark.parametrize('error,full,code',[(False,False,3),(True,True,2),(False,True,0)])
def test_smoke_needs_seven_confirmations(tmp_path,monkeypatch,error,full,code):
    run.initialize(tmp_path/'initial')
    class Fake:
        def series(self,folder,work,jobs,purpose,deadline):
            assert purpose=='smoke' and len(jobs)==5
            counts=episodes.empty_actions()
            for i in range(1,8):
                episodes.record(counts,i,i,2 if full or i<7 else 1)
            return [dict(actions=counts,error='no proof' if error else None) for _ in jobs]
    monkeypatch.setattr(run,'scratch',lambda:tempfile.TemporaryDirectory(dir=tmp_path))
    assert run.smoke(tmp_path,Fake(),42,time.time()+120)==code


def test_40_r1_requests(tmp_path):
    import u_scar
    from lupa.lua51 import LuaRuntime
    for row in schedule.smoke_plan(42):
        for m in ro.OLD:
            d=ro.make('m',ro.validate(row),m,42)
            req=ro.request(d,600)
            hosted=ro.gym._render_hosted_match_lua(req)
            # The stock host declares the map capacity (Rhine is a 4p
            # scenario), while the physical R1 roster must remain 1+1.
            assert d['scenario'] in hosted and f"PROMOTER_CUSTOM_LOBBY_TEAM_SIZE = {d['capacity']//2}" in hosted
            assert [s.controller for s in req.lobby.slots]==['training_agent','computer']+['closed']*6
            path=tmp_path/'match.scar'
            u_scar.build(path,d)
            t=path.read_text('utf8')
            LuaRuntime().execute('assert(loadstring(...))',t)
            assert d['digest'] in t and 'joint.plan' in t and 'joint.execute' in t
            assert 'P5_PLAYER' in t and 'PCMD_SetCommander' not in t and 'AI_Enable(' not in t
            assert not req.runtime.save_replays and not req.runtime.export_replays_to_playback
