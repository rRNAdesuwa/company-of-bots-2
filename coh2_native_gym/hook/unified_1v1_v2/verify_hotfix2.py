"""Verify short-run provenance and optionally run a separate paired control."""
import argparse
from collections import Counter
from pathlib import Path
import re
import time
from run import (load, save, paired_plan, scratch, exclusive, policy, verify,
                 Pool, summary, HOSTS, BUILD, RUNS, DLL, PPO, require, sha, ACTIONS)
from safety import no_games, authorized
from episodes import log_counts
import u_scar


def control(run):
    # Replay the four baseline maps with the pre-fix initial bytes, then
    # complete the other four maps with the new warm start. No updates.
    old=RUNS/'20261218_232853_57752'
    with exclusive():
        start=load(run/'start.json')
        require(start['dll']==sha(DLL)==DLL.with_suffix('.sha256').read_text('ascii').strip(),'DLL changed')
        require(start['ppo']==sha(PPO),'PPO changed')
        rosters=[d for d,tag in paired_plan(start['seed']) if tag=='base']
        before=load(old/'evaluation/report.json')
        require(len(rosters)==16 and all(
            [d['map_id'] for d in rosters if d['host']==h]==[p['map'] for p in before[h]['pairs']]
            for h in HOSTS),'map mismatch')
        for d in rosters:
            hist=load(old/'evaluation'/(d['episode_id']+'_base')/'verified.json')
            require(hist['digest']==d['digest'] and hist['sha']==sha(policy(old,'initial',d['host'])),
                    'old roster or initial mismatch')
        out=run/'control'
        out.mkdir()
        save(out/'before.json',dict(processes=no_games(),ownership=authorized(),protected=verify()[0]))
        pool=Pool(4,start['dll'])
        results={}
        for name,source,part in (('legacy_initial',old,rosters[:8]),('warm_tail',run,rosters[8:])):
            dest=out/name
            dest.mkdir()
            jobs=[(d,'base','initial',policy(source,'initial',d['host'])) for d in part]
            with scratch() as tmp:
                rows=pool.series(dest,Path(tmp),jobs,'eval',time.time()+3600)
                require(len(rows)==8 and all(not r.get('error') for r in rows),'control missing')
                evidence=[inspect_game(source,dest,g,Path(tmp)) for g in rows]
            save(dest/'report.json',dict(games=rows,proofs=evidence))
            results[name]={h:summary([r for r in rows if r['host']==h]) for h in HOSTS}
            print(name,[(r['key'],r['delta'],r['medium']) for r in rows],flush=True)
        save(out/'summary.json',dict(results=results,processes=no_games(),protected=verify()[0]))


def coverage(run):
    # Fixed, separate exploration sample for conditional engineering events.
    # Keep the same 8 maps, opposing expert, and trained checkpoint throughout.
    with exclusive():
        start=load(run/'start.json')
        require(start['dll']==sha(DLL)==DLL.with_suffix('.sha256').read_text('ascii').strip() and
                start['ppo']==sha(PPO),'release changed')
        out=run/'german_coverage'
        out.mkdir()
        save(out/'before.json',dict(processes=no_games(),ownership=authorized(),protected=verify()[0]))
        version=load(run/'summary.json')['versions']['german']
        jobs=[(d,'train',version,policy(run,version,'german')) for d,tag in paired_plan(start['seed'])
              if tag=='base' and d['host']=='german']
        with scratch() as tmp:
            rows=Pool(4,start['dll']).series(out,Path(tmp),jobs,'train',time.time()+3600)
            require(len(rows)==8 and all(not r.get('error') for r in rows),'exploration missing')
            proofs=[inspect_game(run,out,g,Path(tmp)) for g in rows]
        stats=summary(rows)
        save(out/'report.json',dict(games=rows,proofs=proofs,summary=stats,
             processes=no_games(),protected=verify()[0],optimizer_updates=0))
        print({k:stats['actions'][k] for k in ('lefh','barrage')},flush=True)


def check_ordnance(log,bound,actions):
    # Reconcile costs, products and cast events by local player and object.
    # A global EXECUTED from the opponent is never sufficient.
    price={'tm35':30,'demo':65,'teller':50,'field':15}
    paid,products,crew,cannons={},{},{},{}
    shots=Counter()
    sources=Counter()
    receipt=Counter()
    last=None
    interrupted={}
    refunds={}
    for line in log.splitlines():
        cost=re.search(r' MINE_INTERRUPTED kind=(\w+) eid=(\d+) billed=(\S+) net=(\S+)',line)
        if cost:
            kind,eid,billed,net=cost.groups()
            require(eid not in interrupted and eid in paid and paid[eid][0]==kind and
                    float(billed)==price[kind] and 0<float(net)<=price[kind]+.12,'mine interrupted cost')
            interrupted[eid]=float(net)
        credit=re.search(r' GUN_REFUND_CHECK eid=(\d+) returned=([^,]+),(\S+) expense=([^,]+),(\S+) extra=0,0',line)
        if credit:
            eid,*raw=credit.groups()
            mp,fu,m,f=map(float,raw)
            require(eid in cannons and eid not in refunds and 0<=mp<=400.01 and 0<=fu<=50.01
                    and abs(mp-8*fu)<=.05 and abs(m+mp-400)<.01 and abs(f+fu-50)<.01,'gun cancellation')
            refunds[eid]=[mp,fu]
        row=re.search(r' CM [\d.]+ (MINE_COST|BUILT|BATTERY|FOUNDATION|SCAR_GUN_COST|NATIVE_BUILD|EXECUTED) (.+)',line)
        if row:
            op,attrs=row.groups()
            fields=dict(re.findall(r'(\w+)=([^ ]+)',attrs))
            if op=='EXECUTED':
                if fields.get('bp','').startswith('howitzer_105mm_barrage'):
                    shots[fields['caster']]+=1
                continue
            if fields.get('pid')!=bound:continue
            eid=fields.get('eid')
            if op=='MINE_COST':
                require(eid not in paid and int(fields['price'])==price[fields['kind']],'mine billing')
                paid[eid]=(fields['kind'],fields['source'])
            if op=='BUILT':
                kind,source=paid[eid]
                require(kind==fields['kind'] and eid not in products and
                        abs(float(fields['net'])-price[kind])<=.12,'mine product or net price')
                if kind=='field':require(int(fields['children'])>0,'empty field')
                products[eid]='s_mine' if kind=='field' else kind
                sources[kind+'_'+source]+=1
            if op=='BATTERY':
                require(float(fields['cp'])>=8 and fields['crew']=='4','gun unlock / crew')
                crew[fields['sid']]=eid
            if op=='FOUNDATION' and fields['key']=='G2':
                last=eid
                require(last in crew.values() and last not in cannons,'unverified foundation')
            if op in ('SCAR_GUN_COST','NATIVE_BUILD') and fields['key']=='G2':
                require(last and (op=='NATIVE_BUILD' or fields['price']=='400,50'),'gun debit')
                cannons[last]=op
                last=None
            continue
        readback=re.search(r'TTC2_READ .*?sid=(\d+) act=(14|18|19|20|21|22) status=2 (.+)',line)
        if not readback:continue
        sid,idx,detail=readback.groups()
        name=ACTIONS[int(idx)-1]
        if name=='barrage':
            eid=crew[sid]
            caster='e'+eid if shots['e'+eid] else 's'+sid
            require(eid in cannons and shots[caster]>0 and 'barrage_event' in detail,'gun cast')
            shots[caster]-=1
        else:
            eid=re.search(r'built eid=(\d+)',detail)[1]
            if name=='lefh':require(eid in cannons,'gun cost or foundation')
            else:require(products.pop(eid)==name,'unmatched mine')
        receipt[name]+=1
    require(not products and all(receipt[k]==actions[k]['effective'] for k in
            ('lefh','tm35','demo','teller','s_mine','barrage')),'ordnance readback count')
    return dict(built=receipt,mine_costs=sources,gun_debits=cannons,
                interrupted_costs=interrupted,gun_refunds=refunds)


def inspect_game(run,folder,g,temp):
    p=folder/g['key']/'0'
    task=load(p/'task.json')
    r=load(p/'result.json')
    log=(p/'native.log').read_text('utf8')
    require(not g['attempts'] and not g['cmd_fail'] and not g['prefix'] and not r['rec'] and
            r['blocker'] and r['passed'] and r['isolated'] and r['auth']>=3 and r['exited'] and r['clean']
            and r['desktop'].startswith('PromoterCoh2_') and r['P5_WIRE']['failed']==0 and
            r['P5_END']['checked']==g['cmd_ok'] and r['traj_sha']==g['traj_sha'],'bad episode')
    if 'shutdown_evidence' in r:
        require(r['shutdown_evidence']==dict(residual=[],restored=True,files=[],failures=[]),
                'incomplete adapter shutdown')
    require(len(r['players'])==2 and any(x['human'] and not x['ai_enabled'] and x['race']==g['host']
            for x in r['players']) and any(not x['human'] and x['ai_enabled'] and x['ai_is_ai_player']
            and x['ai_difficulty']==3 and x['race']==g['opponent'] for x in r['players']),'seat')
    require('FATAL_' not in log and ' ERR:' not in log and 'CMD_FAIL' not in log and
            log_counts(log)==g['actions'] and g['explore']==r['explore']==(g['role']=='train')
            and g['sha']==r['model_sha']==sha(policy(run,g['version'],g['host'])) and
            r['bridge']==g['bridge']==sha(DLL) and g['digest']==task['roster']['digest'],'provenance')
    iso=load(p/'isolation.json')
    require(iso['prelaunch']==iso['finish']=={'Coh2Battle.exe':0,'RelicCoH2.exe':0},'isolation')
    f=temp/'proof.scar'
    u_scar.build(f,task['roster'])
    require(sha(f)==iso['source_scar'],'rendered script differs: '+str(p))
    f.unlink()
    require(abs(g['reward']-(2.5*(1 if g['win'] else -1)+1.4*g['delta']/500))<1e-5,'terminal reward')
    events=Counter()
    early=Counter()
    picks={}
    examples=[]
    bound=re.search(r'P5_BOUND own=(\d+) ',log)[1]
    gun_researched=bool(re.search(r'RESEARCH pid='+bound+r' .*?key=howitzer_105mm_emplacement',log))
    windup=None
    equipment=None
    longest=0.
    blocked={}
    latest={}
    for line_no,line in enumerate(log.splitlines(),1):
        upgrade=re.search(r'CM ([\d.]+) EQUIP_(WAIT|RELEASE) op=(\w+) actor=(\d+) (.*)',line)
        if upgrade:
            t,event,key,actor,note=upgrade.groups()
            events['upgrade_'+event.lower()]+=1
            if event=='WAIT':
                require(equipment is None,'simultaneous upgrade reservations')
                equipment=(key,actor)
            else:
                require(equipment==(key,actor),'upgrade release')
                equipment=None
                credit=float(re.search(r'delta=(\S+)',note)[1])
                if credit>.12:events['upgrade_credit']+=1
        if equipment:
            require(not re.search(r' PURCHASE k=(10|12|16|17|18|19|20|21) | NATIVE_WAIT ',line),
                    'concurrent ammunition purchase during upgrade')
        bill=re.search(r'CM ([\d.]+) (NATIVE_WAIT|NATIVE_DEBIT|NATIVE_RELEASE) op=(\w+) sid=(\d+)',line)
        if bill:
            t,op,key,actor=bill.groups()
            events[op]+=1
            if op=='NATIVE_WAIT':
                require(windup is None,'overlapping native reservations')
                windup=(key,actor,float(t))
            else:
                require(windup and windup[:2]==(key,actor),'unmatched native bill')
                if op=='NATIVE_RELEASE':
                    longest=max(longest,float(t)-windup[2])
                    windup=None
        if windup:
            require(' PURCHASE k=' not in line,'conditional debit during native reservation')
        if 'V2_AVOID ' in line:
            events['blocked_reason_'+re.search(r'reason=(\w+)',line)[1]]+=1
        if 'V2_VP ' in line and re.search(r'level=[23]\b',line):
            events['vp_high']+=1
        if 'V2_FINISH ' in line and 'op=KEEP' in line:
            events['finish_keep']+=1
        event=re.search(r'TTC2_(PICK|READ) side=\w+ t=([\d.]+) id=(\d+) sid=(\d+) act=(\d+) (.*)',line)
        if event:
            kind,t,i,sid,a,detail=event.groups()
            if kind=='PICK':
                picks[i]=(float(t),line_no,detail)
            elif a!='0':
                action=ACTIONS[int(a)-1]
                start,number,context=picks[i]
                if 'status=4 ' in detail:
                    events['sandbag_product']+=1
                    if float(t)<=300: early['sandbag_product']+=1
                if 'status=2 ' in detail:
                    if float(t)<=300:
                        early[action]+=1
                    if a=='2':
                        reason=re.search('reason=(\\w+)',context)[1]
                        events[reason]+=1
                        if float(t)<=300: early['evade_'+reason]+=1
                    if float(t)<=300 or int(a) in (14,18,19,20,21,22):
                        examples.append(dict(sid=sid,action=action,start=start,end=float(t),
                            lines=[number,line_no],context=context,outcome=detail))
        denied=re.search(r'V2_AVOID t=([0-9.]+) sid=(\d+) helper=0 op=(CAP|AMOVE) reason=\w+ point=(\d+)',line)
        if denied:
            when,actor,cmd,point=denied.groups()
            if int(point)>0:
                blocked[(actor,point)]=float(when)
                latest[actor]=point
        sent=re.search(r'P5_SENT frame=(\d+) op=CAP actor=(\d+) target=(\d+)',line)
        if sent:
            frame,actor,point=sent.groups()
            events['cap_sent']+=1
            if int(frame)*1.5+1.375-blocked.get((actor,point),-1000)<12:
                events['same_route_before_12']+=1
            if actor in latest:
                events['next_cap']+=1
                if point!=latest.pop(actor):
                    events['different_point']+=1
        if 'V2_AVOID ' in line:
            events['blocked_approach']+=1
            if float(re.search(r' t=([\d.]+)',line)[1])<=300: early['blocked_approach']+=1
        if 'TTC2_REPEAT ' in line and ('op=AMOVE' in line or 'op=CAP' in line):
            events['repeat']+=1
            if float(re.search(r' t=([\d.]+)',line)[1])<=300: early['repeat']+=1
    return dict(key=g['key'],host=g['host'],map=g['map'],version=g['version'],sha=g['sha'],
        shutdown=r.get('shutdown_evidence'),ordnance=check_ordnance(log,bound,g['actions']),
        log=sha(p/'native.log'),script=iso['source_scar'],events=events,early=early,examples=examples,
        lost_last_sample=int(re.findall(r'K/L=\d+/(\d+)',log)[-1]),save=log.count(' SAVE k='),
        blocked_reinforcement=len(re.findall(r'V2_SERIALIZE .* op=REINF',log)),
        cp8=gun_researched,upgrade_at_terminal=equipment,longest_bill=longest,bill_at_terminal=windup,delta=g['delta'],medium=g['medium'],
        capture=g['capture'],seconds=g['seconds'],cmd_ok=g['cmd_ok'])


def audit(run):
    start=load(run/'start.json')
    require(start['dll']==sha(DLL) and start['ppo']==sha(PPO),'release changed')
    with scratch() as tmp:
        from policy import warm
        for side in HOSTS:
            raw=warm(side,Path(tmp)/(side+'.bin'))
            require(sha(raw)==sha(policy(run,'initial',side)),'initial does not match protected parent')
    base=run/'base'
    train=[run/f'round_{i:04d}' for i in range(1,4)]
    last=run/'candidate'
    batches=[load(f/'complete.json') for f in train]
    require(all(b['accepted'] and len(b['games'])==8 for b in batches),'training')
    base_rows=load(base/'report.json')
    final_rows=load(last/'report.json')
    require(len(base_rows)==len(final_rows)==8,'evaluation')
    for a,b in zip(base_rows,final_rows):
        require(a['digest']==b['digest'] and not a['explore'] and not b['explore'] and
                a['version']=='initial' and b['version']=='round_0003' and
                a['isolation']['source_scar']==b['isolation']['source_scar'],'pair mismatch')
    moves=[]
    for b in batches:
        for h in HOSTS:
            s=b['updates'][h]
            dest=policy(run,b['versions'][h],h)
            require(s['parent']==sha(policy(run,b['parents'][h],h)) and s['sha']==sha(dest)
                    and s['opt']==sha(dest.with_suffix('.opt')),'optimizer lineage')
            require(s['epochs']==1 and sum(s['kl'])<=.01 and sum(s['anchor'])<=.01 and
                    s['kl'][4]==s['anchor'][4]==0 and all(m['step']<=.025 for m in s['tactics'].values()),
                    'trust region')
            r=b['results'][h]
            require(r['n']==4 and all(m['n']==r['actions'][k]['opportunities']
                    for k,m in s['tactics'].items()),'PPO sample mismatch')
            # Adam has memory of past rounds. In sparse batches check
            # that absent families did not move under unmeasured momentum.
            from policy import DIM
            before=policy(run,b['parents'][h],h).read_bytes()
            after=dest.read_bytes()
            absent=[]
            for j,name in enumerate(ACTIONS):
                if s['tactics'][name]['n']:continue
                offset=16+4*(97961+j*DIM)
                require(before[offset:offset+4*DIM]==after[offset:offset+4*DIM],
                        'unsampled row changed: '+name)
                absent.append(name)
            moves.append(dict(round=b['round'],host=h,unsampled_unchanged=absent,
                anchor=sum(s['anchor']),step=sum(s['kl']),
                max_tactical=max(m['step'] for m in s['tactics'].values()),tactics=s['tactics']))
    games=[]
    groups={}
    with scratch() as tmp:
        for name,sets in [('base',[(base,base_rows)]),('training',zip(train,[b['games'] for b in batches])),
                          ('candidate',[(last,final_rows)])]:
            rows=[]
            for folder,group in sets:
                for g in group:
                    rows.append(g)
                    games.append(inspect_game(run,folder,g,Path(tmp)))
            groups[name]={h:summary([g for g in rows if g['host']==h]) for h in HOSTS}
    require(len({g['key'] for g in games})==len(games)==40,'duplicate match')
    artifacts=[]
    existing=[]
    rt=BUILD.parent/'realtime_unified_1v1_v2'
    for root in [BUILD,rt,Path(__file__).resolve().parent]:
        for path in root.rglob('*'):
            if path.name.startswith('.gym_pool_'):
                artifacts.append(str(path))
            elif path.is_file() and path.suffix.lower() in ('.rec','.traj','.partial'):
                # Preserve the user's pre-existing interactive demo. No
                # exemptions for any training path or new replay, even in demos.
                if (path.suffix.lower()=='.rec' and path.is_relative_to(rt/'demos') and
                        path.stat().st_mtime<start['start'] and path.stat().st_ctime<start['start']):
                    existing.append(dict(path=str(path),sha=sha(path),bytes=path.stat().st_size))
                else:
                    artifacts.append(str(path))
    admitted=base_rows+final_rows+[g for b in batches for g in b['games']]
    status=dict(artifact_paths=artifacts,protected=verify()[0],processes=no_games(),
                cmd_fail=sum(g['cmd_fail'] for g in admitted),cmd_ok=sum(x['cmd_ok'] for x in games),
                rec=sum(g['rec'] for g in admitted),attempts=sum(len(g['attempts']) for g in admitted),
                shutdown_proofs=sum(bool(g['shutdown']) for g in games),prior_demos=existing)
    require(not artifacts,'artifacts')
    save(run/'verified_hotfix2.json',dict(groups=groups,moves=moves,proofs=games,checks=status))
    print(status)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--live-control',action='store_true')
    parser.add_argument('--live-coverage',action='store_true')
    args=parser.parse_args()
    root=RUNS/args.run
    require(root.is_dir() and root.resolve().parent==RUNS and root.resolve()==root,'run')
    if args.live_control:
        control(root)
    if args.live_coverage:
        coverage(root)
    audit(root)
