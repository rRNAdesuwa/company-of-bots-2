"""Isolated worker lifecycle and strict ingestion. No recording or trajectory retention."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import ctypes
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import psutil
from policy import ACTIONS, ROOT, DLL, PPO, sha, require, weights
import u_roster as ro
import u_reader

FAIRNESS=dict(own_selection='disabled',enemy_loadout='stock_unverified',symmetric=None)
ROW=struct.Struct('<8i169f')
SUFFIX=struct.Struct('<4i')
assert ROW.size==708


def save(path,value):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),'utf8')
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text('utf8'))


def empty_actions():
    return {a:dict(opportunities=0,chosen=0,dispatched=0,effective=0,rejected=0,interrupted=0)
            for a in ACTIONS}


def record(counts,k,act,status):
    require(k in range(1,8) and act in (0,k) and
            (status in range(6) if act else status==0),'action status')
    r=counts[ACTIONS[k-1]]
    r['opportunities']+=1
    r['chosen']+=int(act!=0)
    r['dispatched']+=int(status in (1,2,4,5))
    r['effective']+=int(status==2)
    r['rejected']+=int(status==3)
    r['interrupted']+=int(status==5)


def log_counts(text):
    events={}
    for kind,idx,sid,act,field in re.findall(
            r'TTC2_(PICK|READ) side=\w+ t=[\d.]+ id=(\d+) sid=(\d+) act=(\d+) ([^\r\n]+)',text):
        if kind=='PICK':
            mask=int(re.search(r'\bmask=(\d+)',field)[1])
            require(idx not in events and mask in [1+(1<<k) for k in range(1,8)],'duplicate or illegal pick')
            events[idx]=[sid,mask.bit_length()-1,int(act),0]
        else:
            require(idx in events and events[idx][0]==sid and events[idx][2]==int(act),'orphan feedback')
            events[idx][3]=int(re.search(r'\bstatus=(\d+)',field)[1])
    counts=empty_actions()
    for _,k,a,s in events.values():
        record(counts,k,a,s)
    require(not re.search(r'TTC2_LOCK .*blocked=CAP',text),'blocked CAP')
    return counts


def inspect_episode(file,r,model,counts):
    data=file.read_bytes()
    require(ro.hashed(data)==r['traj_sha'],'trajectory digest')
    h=u_reader.HEADER.unpack_from(data)
    m,i,p=h[7:10]
    end=128+660*m+444*i+1556*p
    require(0<m<=20000 and 0<=i<=100000 and 0<=p<=40000 and end+16<=len(data),'bad length')
    prefix=data[:end]
    info=u_reader.v4(prefix,dict(r,traj_sha=ro.hashed(prefix)))
    magic,pid,exp,n=SUFFIX.unpack_from(data,end)
    start=end+16+4*p
    require((magic,pid,exp)==(0x31544a55,r['pid'],int(r['explore'])) and 0<=n<=100000 and
            start+n*ROW.size==len(data),'joint suffix identity')
    actual=empty_actions()
    for row in ROW.iter_unpack(memoryview(data)[start:]):
        _,_,mask,act,status=row[:5]
        require(mask in [1+(1<<k) for k in range(1,8)] and all(map(math.isfinite,row[8:])),'tactical input')
        record(actual,mask.bit_length()-1,act,status)
    require(counts==actual,'feedback/log disagreement')
    probe=subprocess.run([PPO,'--verify',model,file,str(exp)],capture_output=True,text=True,
                         timeout=90,creationflags=subprocess.CREATE_NO_WINDOW)
    require(not probe.returncode,probe.stderr[-500:])
    require(json.loads(probe.stdout)['counts']==info['decisions']+[n],'native replay counts')
    return dict(info,t3=h[15],t4=h[16],medium=h[17],capture=r['capture_events'])


def confine():
    """A dedicated kill-on-close job for this worker and only its descendants."""
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    handle=ctypes.c_void_p
    api.CreateJobObjectW.restype=handle
    api.SetInformationJobObject.argtypes=[handle,ctypes.c_int,handle,ctypes.c_uint32]
    api.AssignProcessToJobObject.argtypes=[handle,handle]
    # x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION with BasicLimitInformation.LimitFlags.
    job=api.CreateJobObjectW(None,None)
    data=ctypes.create_string_buffer(144)
    struct.pack_into('<I',data,16,0x2000)
    if not job or not api.SetInformationJobObject(job,9,data,144) or not api.AssignProcessToJobObject(job,handle(-1)):
        raise ctypes.WinError(ctypes.get_last_error())
    # OS keeps this non-inheritable handle open until the worker exits.


def run_worker(out):
    import u_worker
    confine()
    u_worker.main(out)


def free_space():
    for root in (ROOT,Path('F:/')):
        require(shutil.disk_usage(root).free>=8*1024**3,f'low free space {root}')


def clean_orphan(out):
    # Only the directory recorded by this invocation can be reclaimed. Never
    # enumerate unrelated workers. A junction to retail archives is detached.
    receipt=out/'scratch.json'
    if not receipt.is_file():
        return
    job=Path(load(receipt)['job'])
    require(job.parent==ROOT and job.resolve()==job and job.name.startswith('.gym_pool_p5_u1_'),
            'unsafe private scratch')
    if job.exists():
        for link in [job/'Archives',*job.glob('stage_*/engine/CoH2/Archives')]:
            if link.is_junction():
                link.rmdir()
        shutil.rmtree(job)


def run_attempt(out,dest,task,model):
    save(out/'task.json',task)
    save(dest/'task.json',task)
    left=task['deadline']-time.time()
    require(left>1,'deadline')
    timeout=min(task['hard']+120,left+12)
    cmd=[sys.executable,'-B',Path(__file__).with_name('run.py'),'--live','--dispatch',out]
    try:
        with (dest/'worker.log').open('wb') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
    finally:
        for name in ('native.log','warnings.txt','result.json'):
            if (out/name).exists():
                shutil.copyfile(out/name,dest/name)
        clean_orphan(out)
    r=load(out/'result.json') if (out/'result.json').exists() else {}
    require(result.returncode==0 and r.get('passed'),r.get('error') or (dest/'worker.log').read_text('utf8',errors='replace')[-500:])
    d=task['roster']
    require(r['roster']==d and r['explore']==task['explore'] and r['model_sha']==task['sha'] and
            r['gen']==weights(model,d['host'],task['sha']) and r['bridge']==task['dll'] and
            r['clean'] and r['isolated'] and r['exited'] and r['auth']>=3 and r['observations']>0 and
            r['blocker'] and not r['rec'],'invalid worker proof')
    ro.bind(d,r['players'])
    counts=log_counts((dest/'native.log').read_text('utf8'))
    info=dict(actions=counts,prefix=r.get('prefix',False),seconds_wall=r['seconds'],
              digest=d['digest'],bridge=r['bridge'],explore=r['explore'],pid=r['pid'],
              commander=FAIRNESS,sha=r['model_sha'],gen=r['gen'])
    if info['prefix']:
        require(task['purpose']=='smoke','partial game')
    else:
        info.update(inspect_episode(out/'game.traj',r,model,counts),traj_sha=r['traj_sha'])
    return info


def limits(purpose,number):
    if purpose=='smoke':
        return dict(soft=30,hard=115,limit=37)
    return dict(soft=300,hard=600,limit=300 if number==0 else 600)


class Pool:
    def __init__(self,workers,bridge_sha):
        self.workers=workers
        self.ready=0
        self.lock=Lock()
        self.bridge=bridge_sha

    def series(self,folder,work,jobs,purpose,deadline):
        def play(job):
            roster,role,version,model=job
            name=roster['episode_id']+'_'+role
            dest=folder/name
            dest.mkdir()
            row=dict(host=roster['host'],opponent=roster['slots'][1]['race'],map=roster['map_id'],
                     role=role,version=version,key=name,attempts=[])
            for number in range(1 if purpose=='smoke' else 3):
                if time.time()+1>=deadline:
                    row['attempts'].append('deadline')
                    break
                trial=dest/str(number)
                trial.mkdir()
                out=work/(name+'_'+str(number))
                out.mkdir()
                file=out/'game.traj'
                try:
                    with self.lock:
                        time.sleep(max(0.,self.ready-time.monotonic()))
                        self.ready=time.monotonic()+(1.5 if purpose=='smoke' else 3.)
                        require(psutil.virtual_memory().available>8*1024**3,'insufficient memory')
                        free_space()
                    task=dict(roster=roster,model=str(model),sha=sha(model),dll=self.bridge,
                              purpose=purpose,live=True,explore=purpose!='eval',deadline=deadline,
                              **limits(purpose,number))
                    result=run_attempt(out,trial,task,model)
                    if purpose=='train':
                        file.rename(work/(name+'.traj'))
                    row.update(result)
                    save(dest/'verified.json',row)
                    return row
                except (OSError,ValueError,KeyError,subprocess.SubprocessError,struct.error) as exc:
                    error=f'{type(exc).__name__}: {exc}'
                    row['attempts'].append(error)
                    save(trial/'error.json',dict(error=error))
                    if any(k in error.lower() for k in ('authorization','replay guard','low free space','unsafe private',
                           'unrecognized executable','unrecognized dll','blocked cap','policy metadata')):
                        raise
                    # Retry timeouts, OS errors (including errno 22) and transient
                    # engine failures. A completed result never gets replayed for score.
                    if number and 'errno 22' not in error.lower():
                        break
                finally:
                    file.unlink(missing_ok=True)
            row['error']=row['attempts'][-1]
            save(dest/'failed.json',row)
            return row

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            return list(executor.map(play,jobs))
