"""Strict V4 ingestion, outer policy checks and a fenced native PPO step."""
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

import numpy as np

from p5_roster import HOSTS, MAPS, ROOT, hashed, need, validate
from p5_worker import TEMPS, weights

BUILD=ROOT/'hook/build/p5'
UPDATE=ROOT/'native_ppo_update.exe'
PROBE=BUILD/'p5_kl.exe'
GROUPS=('mac','mic','pt','gate','shared','unused')
HEADER=struct.Struct('<4i3f13i3f4i5f')
N=97961
OPT_SIZE=24+8*N+12*((116+2)*64+1+(92+2)*48+1)+4


def v4(data,r):
    d=r['roster']
    validate(d)
    need(r['passed'] and r['clean'] and r['exited'] and r['isolated'] and r['auth']>=3
         and r['blocker'] and not r['rec'] and hashed(data)==r['traj_sha'],'episode evidence')
    h=HEADER.unpack_from(data)
    need(h[:4]==(0x47594d34, HOSTS.index(d['host']), 3, 1 if r['winner']==0 else -1)
         and h[4:6]==tuple(r['vp']) and all(0<=x<=500 for x in h[4:6])
         and h[6]>0 and h[18]>0 and h[19]==0 and h[23:27]==(MAPS.index(d['map_id']),0,1,r['gen'])
         and np.allclose(h[27:31],TEMPS,atol=1e-6,rtol=0) and np.isfinite(h).all(),'V4 metadata/command')
    m,i,p=h[7:10]
    need(0<m<=20000 and 0<=i<=100000 and 0<=p<=40000 and len(data)==128+660*m+444*i+1556*p,
         'V4 bounds or tail')
    if not d['legacy']:
        need(m==r['P5_WIRE']['frames']==r['P5_END']['frames'] and h[18]==r['P5_END']['checked']
             and not r['P5_WIRE']['failed'] and not r['P5_END']['ally_cmd_blocked']
             and h[14]==r['units_seen'],'wire/receipt disagreement')
    def rows(offset,count,width,timecol):
        floats=np.frombuffer(data,'<f4',count*width,offset).reshape(count,width)
        ints=floats.view('<i4')
        t=floats[:,timecol]
        # Signed -1 index sentinels are NaN bit patterns, so check only actual float fields.
        need(np.isfinite(t).all() and (t>0).all() and (t<=h[6]+.15).all()
             and (np.diff(t)>=(.01 if timecol==117 else 0)).all(),'time order')
        return floats,ints
    a,b=rows(128,m,165,117)
    u,v=rows(128+660*m,i,111,94)
    q,w=rows(128+660*m+444*i,p,389,44)
    need(all(np.isfinite(z).all() for z in (a[:,:118],a[:,139:159],a[:,160],a[:,163:],
         u[:,1:95],u[:,96:108],u[:,109:],q[:,:45],q[:,46:386],q[:,387:])),'nonfinite V4')
    n,choice,mask,taken=b[:,118],b[:,159],b[:,161],b[:,162]
    need(((n>=0)&(n<=20)&(choice<n)&(choice>=np.where(n==0,-1,0))).all()
         and not ((mask&~7)|(taken&~mask)).any() and (a[:,116]>0).all(),'macro mask')
    legal=b[:,119:139][np.arange(20)<n[:,None]]
    need(((legal>=0)&(legal<19)).all(),'macro index')
    order,action=v[:,95],v[:,108]
    need(((v[:,0]>0)&(u[:,93]>0)&(order>0)&(order<4096)&(action>=0)&(action<12)).all()
         and ((order & (1<<action))!=0).all(),'micro mask')
    pn,pc=w[:,45],w[:,386]
    need(((pn>=1)&(pn<=20)&(pc>=0)&(pc<pn)).all(),'point index')
    counts=[int(np.count_nonzero(z)) for z in (n>1,order&(order-1),pn>1,mask)]
    return dict(bytes=len(data),frames=[m,i,p],decisions=counts,cmd_ok=h[18],cmd_fail=h[19],
                units=h[14],seconds=h[6],reward=h[31],delta=h[4]-h[5],win=h[3]==1)


def regions():
    g=np.full(N,4,dtype=np.int8)
    g[64376:96472]=1
    g[96472:]=2
    for base in range(64376-8*6110,64376,6110):
        for row in range(30):
            group=0 if row<19 else 3 if row<22 else 5
            start=base+4160+row*64
            g[start:start+64]=group
            g[base+6080+row]=group
    return g


def opt_state(path):
    if path is None:
        return np.zeros(5,np.int32),np.zeros((2,N),np.uint32)
    data=path.read_bytes()
    need(len(data)==OPT_SIZE and data[:4]==struct.pack('<I',0x4e4f5033)
         and np.isfinite(np.frombuffer(data,'<f4',offset=24)[:-1]).all(),'optimizer layout or nonfinite')
    return np.frombuffer(data,'<i4',5,4),np.frombuffer(data,'<u4',2*N,24).reshape(2,N)


def check_frozen(before,after,opt0,opt1,mults,steps):
    g=regions()
    frozen=(np.array([*mults,min(mults[0],mults[3]),0])==0)
    old=np.frombuffer(before,'<u4',N,48)
    new=np.frombuffer(after,'<u4',N,48)
    changed=np.bincount(g[old!=new],minlength=6)
    need(not changed[frozen].any() and changed.sum()>0,'frozen weight drift or empty update')
    clock,state=opt_state(opt0)
    next_clock,next_state=opt_state(opt1)
    need(np.array_equal(next_clock-clock,steps) and not np.array(steps)[frozen[:5]].any()
         and np.array_equal(state[:,frozen[g]],next_state[:,frozen[g]]),'frozen optimizer drift')
    return dict(changed=dict(zip(GROUPS,changed.tolist())),frozen=int(frozen[g].sum()),
                clocks_before=clock.tolist(),clocks_after=next_clock.tolist(),frozen_delta=0,
                frozen_adam_delta=0)


def run(cmd):
    result=subprocess.run(list(map(str,cmd)),cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW,
                          capture_output=True,text=True,timeout=1800)
    need(result.returncode==0,result.stderr[-1200:]+result.stdout[-1200:])
    return result.stdout


def outer_kl(parent,child,files,expected,limit):
    rows=[line.split() for line in run([PROBE,parent,child,*files]).splitlines()]
    values=[float(row[1]) for row in rows]
    need([int(row[0]) for row in rows]==list(expected) and np.isfinite(values).all()
         and min(values)>=0 and max(values)<=limit,f'outer KL count or drift {values}')
    return dict(zip(GROUPS,values))


def update(folder,host,model,sha,opt,records,mults,lr,epochs,*,smoke=False):
    """Writes only a new candidate. Caller owns the temporary batch directory."""
    folder=folder.resolve()
    need(folder.is_relative_to(ROOT) and folder.relative_to(ROOT).parts[0].startswith('.gym_pool_p5_'),
         'PPO must run in a private job')
    need(len(mults)==4 and min(mults)>=0 and max(mults)>0 and 0<lr<1 and epochs>=1
         and np.isfinite(mults).all(),'learning parameters')
    need(hashed(UPDATE.read_bytes())=='6b5195d327c2279cbeac0dd98efb9dbd219e401548d0730ded73f2ac8cf4435b',
         'unrecognized native updater')
    gen=weights(model,host,sha)
    folder.mkdir()
    child=folder/'model.bin'
    adam=folder/'state.opt'
    shutil.copyfile(model,child)
    opt_state(opt)
    if opt is not None:
        shutil.copyfile(opt,adam)
    paths=[]
    ids=set()
    total=np.zeros(4,dtype=int)
    old=total.copy()
    legacy=[]
    try:
        for k,(r,path) in enumerate(records):
            d=r['roster']
            need(d['host']==host and r['model_sha']==sha and r['gen']==gen and r['explore']
                 and d['episode_id'] not in ids and not d['holdout'],'batch provenance')
            ids.add(d['episode_id'])
            info=v4(path.read_bytes(),r)
            total+=info['decisions']
            dest=folder/f'{k:03d}.traj'
            path.rename(dest)
            paths.append(dest)
            if d['legacy']:
                old+=info['decisions']
                legacy.append(dest)
        active=np.array(mults)>0
        need((total[active]>0).all() and len(paths)>0,'empty learning group')
        if not smoke:
            need(len(legacy)>=.3*len(paths) and (old[active]>=total[active]*len(legacy)/len(paths)/2).all(),
                 'insufficient legacy decision share')
        cmd=[UPDATE,'--model',child,'--opt',adam,'--traj-dir',folder,'--strict-gen',
             '--lr',lr,'--epochs',epochs,'--target-kl','.005']
        for name,mult in zip(GROUPS,mults):
            cmd.extend(['--lr-'+name+'-mult',mult])
        log=run(cmd)
        need(f'eps={len(paths)}]' in log and not re.search(r'\b(nan|inf)\b',log,re.I),'update evidence')
        steps=list(map(int,re.search(r'\[ACTOR\] applied\(m=(\d+),i=(\d+),p=(\d+),g=(\d+)\) shared=(\d+)',log).groups()))
        kl=list(map(float,re.findall(r'\] WR=.* KL\(m=([^,]+),i=([^,]+),p=([^,]+),g=([^)]+)\)',log)[-1]))
        need(np.isfinite(kl).all() and max(kl)<=.01,'sampled KL')
        newsha=hashed(child.read_bytes())
        need(weights(child,host,newsha)==gen+1 and weights(model,host,sha)==gen,'generation')
        audit=check_frozen(model.read_bytes(),child.read_bytes(),opt,adam,mults,steps)
        audit.update(parent=sha,sha=newsha,gen=gen+1,opt=hashed(adam.read_bytes()),samples=total.tolist(),
           legacy_samples=old.tolist(),mults=mults,lr=lr,steps=steps,sampled_kl=kl,
           exact_kl=outer_kl(model,child,paths,total,.01),native_log=log)
        if legacy:
            audit['old_kl']=outer_kl(model,child,legacy,old,.005)
            from p5_worker import CHAMP
            frozen,signature=CHAMP[host]
            weights(frozen,host,signature)
            audit['champion_kl']=outer_kl(frozen,child,legacy,old,.01)
        return audit
    finally:
        for file in paths:
            file.unlink(missing_ok=True)

