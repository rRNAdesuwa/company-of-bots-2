"""Isolated worker lifecycle and strict ingestion. No recording or trajectory retention."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ctypes
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time

import psutil
from policy import ACTIONS, BUILD, ROOT, DLL, PPO, sha, require, weights
import u_roster as ro
import u_reader

from promoter_coh2.settings import TRAINING
from reporting import FAIRNESS,collect
from pool_storage import clean_orphan
ROW=struct.Struct('<8i193f')
SUFFIX=struct.Struct('<4i')
assert ROW.size==804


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
    require(k in range(1,25) and act in (0,k) and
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
            require(idx not in events and mask in [1+(1<<k) for k in range(1,25)],'duplicate or illegal pick')
            events[idx]=[sid,mask.bit_length()-1,int(act),0]
        else:
            require(idx in events and events[idx][0]==sid and events[idx][2]==int(act),'orphan feedback')
            events[idx][3]=int(re.search(r'\bstatus=(\d+)',field)[1])
    counts=empty_actions()
    for _,k,a,s in events.values():
        record(counts,k,a,s)
    require(' FAULT ' not in text and 'FATAL_' not in text,'session fault')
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
    require((magic,pid,exp)==(0x32544a55,r['pid'],int(r['explore'])) and 0<=n<=100000 and
            start+n*ROW.size==len(data),'joint suffix identity')
    actual=empty_actions()
    for row in ROW.iter_unpack(memoryview(data)[start:]):
        _,_,mask,act,status=row[:5]
        require(mask in [1+(1<<k) for k in range(1,25)] and all(map(math.isfinite,row[8:])),'tactical input')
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
    from safety import no_games,rendezvous
    confine()
    expected=DLL.with_suffix('.sha256').read_text('ascii').strip()
    out=out.resolve(strict=True)
    require(out.is_relative_to(BUILD) and out.relative_to(BUILD).parts[0].startswith('.gym_pool_p5_u1_'),
            'unsafe private dispatch')
    task=load(out/'task.json')
    require(expected==sha(DLL)==task['dll'],'unrecognized DLL')
    import u_scar
    audit=dict(prelaunch=no_games(),bridge=expected)
    render=u_scar.build
    def checked_render(path,roster):
        answer=render(path,roster)
        audit.update(source_scar=sha(path),roster=roster['digest'])
        return answer
    u_scar.build=checked_render
    try:
        u_worker.main(out)
    finally:
        u_scar.build=render
        if task.get('peers'):
            audit['peers']=task['peers']
            rendezvous(out,task,'done')
        audit['finish']=no_games()
        save(out/'isolation.json',audit)


def free_space():
    require(shutil.disk_usage(BUILD).free >= TRAINING["min_free_gib"] * 1024**3,
            f"low free space {BUILD}")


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
        # A worker killed by timeout also releases its own kill-on-close job.
        try:
            if task.get('peers'):
                (out/'done').touch(exist_ok=True)
            for name in ('native.log','warnings.txt','result.json','isolation.json'):
                if (out/name).exists():
                    shutil.copyfile(out/name,dest/name)
        finally:
            clean_orphan(out)
    r=load(out/'result.json') if (out/'result.json').exists() else {}
    require(result.returncode==0 and r.get('passed'),r.get('error') or (dest/'worker.log').read_text('utf8',errors='replace')[-500:])
    d=task['roster']
    require(r['roster']==d and r['explore']==task['explore'] and r['model_sha']==task['sha'] and
            r['gen']==weights(model,d['host'],task['sha']) and r['bridge']==task['dll'] and
            r['clean'] and r['isolated'] and r['exited'] and r['auth']>=3 and r['observations']>0 and
            r['blocker'] and not r['rec'],'invalid worker proof')
    isolation=load(dest/'isolation.json')
    require(isolation.get('peers')==task.get('peers') and
            isolation['roster']==d['digest'] and isolation['bridge']==task['dll'] and
            isolation['finish']==isolation['prelaunch']=={'Coh2Battle.exe':0,'RelicCoH2.exe':0},'isolation check')
    ro.bind(d,r['players'])
    counts=log_counts((dest/'native.log').read_text('utf8'))
    checks=collect((dest/"native.log").read_text("utf8"))
    audit=checks["fairness"]
    require(audit["markers_cleared"] and not (audit["casts_allowed"] or audit["executions_3472"] or audit["controller_errors"]), "loadout evidence")
    info=dict(**checks,isolation=isolation,actions=counts,prefix=r.get('prefix',False),rec=r['rec'],vp=r.get('vp'),reason=r.get('reason'),seconds_wall=r['seconds'],
              digest=d['digest'],bridge=r['bridge'],explore=r['explore'],pid=r['pid'],
              commander=FAIRNESS,sha=r['model_sha'],gen=r['gen'])
    if info['prefix']:
        require(task['purpose']=='smoke','partial game')
    else:
        info.update(inspect_episode(out/'game.traj',r,model,counts),traj_sha=r['traj_sha'])
    return info


def limits(purpose,number):
    if purpose=='smoke':
        return dict(soft=240,hard=600,limit=350 if not number else 590)
    return dict(soft=300,hard=600,limit=480 if number==0 else 600)


class Pool:
    def __init__(self,workers,bridge_sha):
        require(1<=workers<=10,"group size")
        self.workers=workers
        self.bridge=bridge_sha

    def series(self,folder,work,jobs,purpose,deadline):
        from safety import no_games
        def play(job,peers=(),prior=None):
            roster,role,version,model=job
            name=roster['episode_id']+'_'+role
            dest=folder/name
            dest.mkdir(exist_ok=prior is not None)
            row=prior or dict(host=roster['host'],opponent=roster['slots'][1]['race'],map=roster['map_id'],
                     role=role,version=version,key=name,attempts=[])
            for number in range(len(row['attempts']),1 if peers else 3):
                if time.time()+1>=deadline:
                    row['attempts'].append('deadline')
                    break
                trial=dest/str(number)
                trial.mkdir()
                out=work/(name+'_'+str(number))
                out.mkdir()
                file=out/'game.traj'
                try:
                    require(psutil.virtual_memory().available>8*1024**3,'insufficient memory')
                    free_space()
                    task=dict(roster=roster,model=str(model),sha=sha(model),dll=self.bridge,
                              purpose=purpose,live=True,explore=purpose!='eval',deadline=deadline,
                              **limits(purpose,number))
                    if peers:
                        task['peers']=peers
                    result=run_attempt(out,trial,task,model)
                    if purpose in ('train','smoke'):
                        file.rename(work/(name+'.traj'))
                    row.update(result)
                    save(dest/'verified.json',row)
                    return row
                except (OSError,ValueError,KeyError,subprocess.SubprocessError,struct.error) as exc:
                    error=f'{type(exc).__name__}: {exc}'
                    row['attempts'].append(error)
                    save(trial/'error.json',dict(error=error))
                    if ('memoryerror' not in error.lower() and any(k in error.lower() for k in ('authorization','replay guard','low free space','unsafe private',
                           'unrecognized executable','unrecognized dll','game running','blocked cap','policy metadata'))):
                        raise
                    # Retry timeouts, OS errors (including errno 22) and transient
                    # engine failures. A completed result never gets replayed for score.
                    if number and 'errno 22' not in error.lower():
                        break
                finally:
                    file.unlink(missing_ok=True)
            if peers:
                return row
            row['error']=row['attempts'][-1]
            save(dest/'failed.json',row)
            return row

        # No rolling launches while a game is alive. Each group stages in
        # independent worker processes. Only failed slots are retried, solo.
        rows=[]
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            while len(rows)<len(jobs):
                no_games()
                free_gib=psutil.virtual_memory().available//1024**3
                # Private headless workers peak near 1.3 GiB RSS / 1.8 GiB
                # committed on the 1v1 maps. Keep the 8 GiB admission test
                # on each launch, plus two GiB per worker and a reserve.
                cap=int(os.environ.get('COH2_V2_MAX_WORKERS','0') or 0)
                limit=min(self.workers,cap) if cap>0 else self.workers
                ceiling=min(limit,max(1,(free_gib-8)//2))
                # Even groups avoid an expensive single straggler at the end.
                left=len(jobs)-len(rows)
                width=math.ceil(left/math.ceil(left/ceiling))
                group=jobs[len(rows):len(rows)+width]
                peers=[d['episode_id']+'_'+role+'_0' for d,role,_,_ in group] if len(group)>1 else []
                pending=[executor.submit(play,job,peers) for job in group]
                results=[f.result() for f in pending]
                no_games()
                for job,row in zip(group,results):
                    if peers and row['attempts']:
                        row=play(job,prior=row)
                    rows.append(row)
                print('completed',len(rows),'/',len(jobs),'width',len(group),
                      'max seconds',round(max((r.get('seconds_wall',0) for r in results),default=0)),flush=True)
        return rows
