"""Read-only regression checks plus one JSON report in the run. No game launches."""
import argparse,re,tempfile
from collections import Counter
from pathlib import Path
import run,safety
from policy import BUILD,RUNS,HOSTS,ACTIONS,DLL,PPO,DIM,require,sha,warm
from episodes import load,save,log_counts
from schedule import train_plan,paired_plan,paired_report
from validate3 import snapshot
from verify_hotfix2 import inspect_game,check_ordnance
from diagnose3 import describe,analyse,HIST
import u_scar

def verify_game(root,folder,g,tmp):
    require(load(folder/g['key']/'verified.json')==g,'verified row mismatch')
    dest=folder/g['key']/str(len(g['attempts']))
    task=load(dest/'task.json')
    log=(dest/'native.log').read_text('utf8')
    r=load(dest/'result.json')
    iso=load(dest/'isolation.json')
    require(r['passed'] and r['exited'] and r['clean'] and r['isolated'] and r['blocker'] and
            r['auth']>=3 and r['desktop'].startswith('PromoterCoh2_') and
            not (r['rec'] or g['cmd_fail'] or g.get('prefix') or 'CMD_FAIL' in log or
                 'FATAL_' in log or ' ERR:' in log or g['combat']['early_release'])
            and r['shutdown_evidence']==dict(residual=[],restored=True,files=[],failures=[])
            and r['P5_WIRE']['failed']==0 and r['P5_END']['checked']==g['cmd_ok']
            and g['traj_sha']==r['traj_sha'] and iso==g['isolation'],'native/exit checks')
    require(iso['prelaunch']==iso['finish']=={'Coh2Battle.exe':0,'RelicCoH2.exe':0},'group isolation')
    require(g['actions']==log_counts(log) and g['bridge']==r['bridge']==task['dll']==sha(DLL) and
            g['sha']==r['model_sha']==task['sha']==sha(run.policy(root,g['version'],g['host'])) and
            g['digest']==task['roster']['digest']==r['roster']['digest'] and
            g['explore']==r['explore']==task['explore']==(g['role']=='train'),'game provenance')
    require(len(r['players'])==2 and any(x['human'] and not x['ai_enabled'] and x['race']==g['host']
            for x in r['players']) and any(not x['human'] and x['ai_enabled'] and x['ai_is_ai_player']
            and x['ai_difficulty']==3 and x['race']==g['opponent'] for x in r['players']),'slot mismatch')
    require(abs(g['reward']-(2.5*(1 if g['win'] else -1)+1.4*g['delta']/500))<1e-5,'terminal return')
    if not g['attempts']:
        proof=inspect_game(root,folder,g,tmp)
    else:
        for i,error in enumerate(g['attempts']):
            require(error==load(dest.parent/str(i)/'error.json')['error'],'retry audit')
        f=tmp/'proof.scar'
        u_scar.build(f,task['roster'])
        require(sha(f)==iso['source_scar'],'retry script')
        f.unlink()
        bound=re.search(r'P5_BOUND own=(\d+) ',log)[1]
        proof=dict(key=g['key'],log=sha(dest/'native.log'),attempts=g['attempts'],
                   ordnance=check_ordnance(log,bound,g['actions']))
    require(' SAVE k=14 ' not in log,'gun stole budget')
    for t,end in re.findall(r'CM ([\d.]+) BATTERY_OPTION .*?untilTime=([\d.]+)',log):
        require(0<=float(end)-float(t)<=16.001,'late option duration')
    last,by_pair={},{}
    for line in log.splitlines():
        if ' PURCHASE k=14 ' in line:
            fields=dict(re.findall(r'(\w+)=([^ ]+)',line))
            require(float(fields['cp'])>=8 and float(fields['mp'])>=400 and float(fields['fu'])>=110 and
                float(fields['cap'])-float(fields['pop'])>=25 and
                re.search(r'UNIT_SEEN .* bp=panzer_iv_(command_)?squad_mp ',log[:log.index(line)]) and
                re.search('BUILD_DONE .* tier=4 ',log[:log.index(line)]),'gun reserve')
        if 'TTC2_PICK ' in line and ' mask=5 ' in line:
            x=dict(re.findall(r'(\w+)=([^ ]+)',line))
            t=float(x['t'])
            sid=x['sid']
            key=(sid,x['riskId'])
            require(t>=last.get(sid,-100) and t>=by_pair.get(key,-100),'evade debounce')
            last[sid]=t+16
            by_pair[key]=t+(42 if int(x['act']) else 27)
    return proof

def changes(root,b):
    require(b['accepted'] and len(b['games'])==20 and not any(x.get('error') for x in b['games']),'batch')
    require([x['digest'] for x in b['games']]==[x['digest'] for x in train_plan(42,b['round'])],'training roster')
    result=[]
    for h in HOSTS:
        before=run.policy(root,b['parents'][h],h)
        after=run.policy(root,b['versions'][h],h)
        s=b['updates'][h]
        require(s['parent']==sha(before) and s['sha']==sha(after) and s['opt']==sha(after.with_suffix('.opt')),
                'optimizer lineage')
        require(s['epochs'] and sum(s['kl'])<=.01 and sum(s['anchor'])<=.01 and
                s['kl'][4]==s['anchor'][4]==0 and all(m['step']<=.025 for m in s['tactics'].values()),'KL bounds')
        x,y=before.read_bytes(),after.read_bytes()
        rows=[r for r in b['games'] if r['host']==h]
        require(len(rows)==10 and all(r['version']==b['parents'][h] for r in rows),'training group')
        for j,k in enumerate(ACTIONS):
            offset=16+4*(97961+j*DIM)
            n=sum(r['actions'][k]['opportunities'] for r in rows)
            moved=x[offset:offset+4*DIM]!=y[offset:offset+4*DIM]
            require(n==s['tactics'][k]['n'] and moved==bool(n),'row update mismatch '+k)
            result.append(dict(host=h,round=b['round'],action=k,n=n,moved=moved))
    return result

def audit(root):
    start=load(root/'start.json')
    require(start['source']==snapshot() and start['dll']==sha(DLL) and start['ppo']==sha(PPO),'release changed')
    baseline=load(root/'base/report.json')
    hist=load(RUNS/HIST[-1]/'evaluation/report.json')['games']
    require(len(baseline)==16 and [r['digest'] for r in baseline]==
            [d['digest'] for d,tag in paired_plan(42) if tag=='base']==
            [g['digest'] for g in hist if g['role']=='base'],'baseline roster')
    rows={'base':baseline}
    batches=[]
    moves=[]
    if start['rounds']:
        for i in range(1,start['rounds']+1):
            folder='round_%04d'%i
            b=load(root/folder/'complete.json')
            moves.extend(changes(root,b))
            rows[folder]=b['games']
            batches.append(dict(round=i,seconds=b['seconds'],rollout=b['rollout_seconds'],
                updates={h:dict(epochs=v['epochs'],kl=sum(v['kl']),anchor=sum(v['anchor']),
                     peak=max(t['step'] for t in v['tactics'].values())) for h,v in b['updates'].items()}))
        rows['candidate']=load(root/'candidate/report.json')
        require(len(rows['candidate'])==16 and all(g['version']==folder for g in rows['candidate']),'candidate')
        pairs=paired_report(baseline+rows['candidate'])
        require(all(pairs[h]['complete'] for h in HOSTS) and pairs==load(root/'summary.json')['evaluation'],'pairs')
        require(all(a['isolation']['source_scar']==b['isolation']['source_scar'] for a,b in zip(baseline,rows['candidate'])),'script')
    proofs=[]
    scores={}
    details={}
    with tempfile.TemporaryDirectory(dir=BUILD/'hotfix3') as td:
        tmp=Path(td)
        for h in HOSTS:
            require(sha(warm(h,tmp/(h+'.bin')))==sha(run.policy(root,'initial',h)),'warm start')
        for folder,group in rows.items():
            scores[folder]={h:describe([g for g in group if g['host']==h]) for h in HOSTS}
            for g in group:
                proofs.append(verify_game(root,root/folder,g,tmp))
                if not g['explore']:details[g['key']]=analyse(root/folder,g)
    all_games=sum(rows.values(),[])
    require(len(set(g['key'] for g in all_games))==len(all_games),'duplicate')
    require(not list(BUILD.glob('.gym_pool_p5_u1_*')),'scratch')
    require(not any(p.is_file() and p.suffix in ('.traj','.partial','.rec') for p in BUILD.rglob('*')),'artifacts')
    report=dict(scores=scores,games=len(all_games),cmd_ok=sum(g['cmd_ok'] for g in all_games),
           cmd_fail=sum(g['cmd_fail'] for g in all_games),retries=sum(len(g['attempts']) for g in all_games),
           moves=moves,updates=batches,diagnostics=details,proofs=proofs,
           protected=run.verify()[0],processes=safety.no_games())
    save(root/'verified_hotfix3.json',report)
    print({k:v for k,v in report.items() if k not in ('moves','scores','diagnostics','proofs')})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    path=RUNS/ap.parse_args().name
    require(path.resolve()==path and path.parent==RUNS and path.is_dir(),'unsafe path')
    with run.exclusive():
        audit(path)
