"""Re-evaluate recorded engine observations. Fail closed on missing/deceptive receipts."""
import json, re
from sga import EVIDENCE, require, save, sha

RES = dict(mp='manpower', mu='munition', fu='fuel')
GUARD = dict(historical_count=337,historical_diff=[],extended_count=405,extended_diff=[])
ZERO = {'Coh2Battle.exe':0,'RelicCoH2.exe':0}


def read(tag):
    path, = EVIDENCE.glob(f'1218_{tag}_*.json')
    return read_file(path)


def read_file(path):
    require(path.resolve().parent==EVIDENCE and re.fullmatch(r'\d{4}_\d{6}_\d{6}_\w+\.json',path.name),
            'use a recorded session filename inside evidence')
    data=json.loads(path.read_text('utf8'))
    require(data['start']==data['prelaunch']==ZERO and data['before']==data['after']==GUARD, 'guards')
    require(data['personal_local_match']==[5575,6117] and data['initial']==[500,500] and
            data['desktop'].startswith('PromoterCoh2_') and data['isolated'] and data['boundary']
            and data['invocation'] and data['exited'], 'host')
    data['source']=path.name
    data['digest']=sha(path)
    return data


def events(d):
    result=[]
    for line in d['events']:
        clock,kind,*_ = line.split()
        row=dict(re.findall(r'(\w+)=([^ ]*)',line))
        row.update(t=float(clock),kind=kind)
        result.append(row)
    return result


def only(rows):
    rows=list(rows)
    require(len(rows)==1, f'expected exactly one observation, got {len(rows)}')
    return rows[0]


def select(rows,kind,**attrs):
    return [r for r in rows if r['kind']==kind and all(r.get(k)==v for k,v in attrs.items())]


def value(row,k):
    return float(row[k])


def actor(d,pid,key):
    _,race,human=d['binding']['identities'][pid]
    require(race==('soviet' if key.startswith('S') else 'german') and
            (human or d.get('dual')), 'wrong race or seat')
    return 'host' if human else 'script_on_CPU_seat'


def positive(d,key,tree):
    require(not d.get('failure') and not d['faults'] and d['mode']=='bridgeB','incomplete run')
    rows=events(d)
    q=only(select(rows,'REQUEST',key=key))
    pid,t=q['pid'],q['t']
    who=actor(d,pid,key)
    marker=only(select(rows,'RESEARCH',pid=pid,key=tree['marker']))
    require(marker['t']<=t and value(marker,'cp')>=tree['cp'] and value(q,'cp')>=tree['cp'],'CP')
    require(value(q,'cap')-value(q,'pop')>=tree['pop'], 'population')
    paid=only(select(rows,'RETURN',key=key,pid=pid,t=t))
    spend={k:round(value(q,k)-value(paid,k),3) for k in RES}
    for k,name in RES.items():
        require(abs(spend[k]-tree['cost'][name])<.01 and value(paid,k)>=0, 'payment '+k)
    require(paid['cp']==q['cp'], 'CP spent')
    out=dict(file=d['source'],sha256=d['digest'],seat=who,pid=pid,t=t,cp=value(q,'cp'),paid=spend)
    if key in ('S1','S2','S4','G1','G3'):
        call=key in ('S1','S2')
        expected=.125 if call else tree['time']
        u=only(r for r in select(rows,'UNIT',pid=pid,bp=tree['unit']) if t<r['t']<=t+expected+.125)
        require(u['owner']==pid and int(u['sid'])>0 and len(select(rows,'UNIT',sid=u['sid']))==1
                and int(u['count'])==(6 if call else 1) and abs(u['t']-t-expected)<.126, 'spawn')
        out.update(unit=u['bp'],sid=u['sid'],observed=u['t'],count=u['count'])
        if call:
            require(q['can']=='true' and value(paid,'pop')-value(q,'pop')==tree['pop'], 'call-in pop')
            for e in ['EXECUTED','COMPLETE']:
                only(select(rows,e,caster='p'+pid,bp=tree['execution'],t=t))
            changes=select(rows,'CAST_STATE',pid=pid,key=key)
            require(len(changes)>=2 and changes[0]['can']=='false' and changes[0]['t']==t+.125 and
                    changes[1]['can']=='true' and changes[1]['t']==t+tree['cooldown'],'cooldown')
            out.update(pop_delta=tree['pop'],can_again_after=changes[1]['t']-t)
        else:
            require(q['bp']==u['bp'] and int(q['producer'])>0 and
                    only(select(rows,'QUEUE',pid=pid,key=key,t=t))['n']=='1','queue')
            out.update(producer=q['producer'],production_seconds=u['t']-t)
        return out
    require(key in ('G4','G5','S5'),'no effect validator')
    kind='SCOPE' if key=='G4' else 'REPAIR'
    pre=only(select(rows,kind+'_PRE',pid=pid,sid=q['sid'],t=t))
    identity=dict(pid=pid,sid=q['sid'],eid=pre['eid'],bp=pre['bp'])
    unit=only(select(rows,'UNIT',pid=pid,owner=pid,sid=q['sid'],bp=pre['bp']))
    require(unit['t']<=t,'vehicle missing')
    seq=select(rows,kind,**identity)
    out.update(**{k:v for k,v in identity.items() if k!='pid'})
    if key=='G4':
        require(pre['scope']=='false' and seq[0]['queue']=='1','upgrade did not queue')
        ready=next(r for r in seq if r['scope']=='true')
        require(ready['t']==t+tree['time'] and ready['queue']=='0','upgrade time')
        radius=value(pre,'radius')
        stopped=next(r for r in seq if r['t']>=ready['t'] and r['moving']=='false' and
                     r['scope']=='true' and value(r,'radius')==radius*2)
        moving=next(r for r in seq if r['t']>stopped['t'] and r['moving']=='true' and
                    r['scope']=='true' and value(r,'radius')==radius)
        out.update(complete=ready['t'],stopped=stopped['t'],moving=moving['t'],radius=radius)
    else:
        require(q['eid']==pre['eid'] and value(pre,'hp')<value(pre,'max'),'repair target')
        cast=dict(caster='s'+q['sid'],bp=tree['execution'])
        only(select(rows,'EXECUTED',t=t,**cast))
        end=only(r for r in select(rows,'COMPLETE',**cast) if t<=r['t']<t+25)
        if key=='S5':
            only(select(rows,'TOGGLE',sid=q['sid'],t=t,item='true'))
        change=next(r for r in seq if t<r['t']<=end['t']+1 and value(r,'hp')>value(pre,'hp'))
        last=next(r for r in seq if end['t']<=r['t']<=end['t']+1)
        out.update(hp=[value(pre,'hp'),value(change,'hp'),value(last,'hp')],complete=end['t'],
                   cooldown_verified=False,critical_repaired=False)
    return out


def negative(d,key,reason,tree):
    rows=events(d)
    q=only(select(rows,'DENY',key=key,reason=reason))
    pid,t=q['pid'],q['t']
    who=actor(d,pid,key)
    check=only(select(rows,'CHECK',key=key,pid=pid,reason=reason,t=t+.5))
    window=[r for r in rows if t<=r['t']<=check['t']]
    require(d['mode']=='bridgeB' and not any(x['kind']=='FAULT' and x['t']<=check['t'] for x in rows),
            'fault before check')
    require(not select(window,'REQUEST',key=key,pid=pid) and
            not select(window,'UNIT',pid=pid,bp=tree['unit']) and
            not select(window,'EXECUTED',bp=tree['execution']) and
            not select(window,'REPAIR',sid=q.get('sid')),'unwanted effect')
    if q.get('can') is not None:
        require(q['can']=='false','engine gate open')
    price=tree['cost']
    if reason=='cp':
        require(value(q,'cp')<tree['cp'] and value(q,'mp')>=price['manpower'],'wrong CP case')
    else:
        require(value(q,'cp')>=tree['cp'],'other CP blocker')
    if reason in ('mp','mu','fuel'):
        k='fu' if reason=='fuel' else reason
        require(value(q,k)<price[RES[k]],'wrong funds')
    if reason in ('pop','full','cooldown'):
        require(value(q,'mp')>=price['manpower'],'other MP blocker')
        room=value(q,'cap')-value(q,'pop')
        if reason=='full':
            require(room==0,'not full')
        elif reason=='pop':
            require(0<room<tree['pop'],'wrong population')
        else:
            cast=only(select(rows,'REQUEST',key=key,pid=pid))
            require(room>=tree['pop'] and 0<t-cast['t']<tree['cooldown'],'wrong interval')
    err={}
    for k,rate in zip(RES,map(float,q['rates'].split(',')),strict=True):
        err[k]=round(value(check,k)-value(q,k)-.5*rate,5)
        require(abs(err[k])<.04,'balance changed '+k)
    return dict(file=d['source'],sha256=d['digest'],seat=who,t=t,key=key,reason=reason,
                engine_can=q.get('can'),income_residual=err,window=.5,run_failure=d.get('failure'))


def gun_check(d,tree):
    rows=events(d)
    q=only(select(rows,'REQUEST',key='G2'))
    pid=q['pid']
    require(actor(d,pid,'G2')=='host' and value(q,'cp')>=tree['cp'] and q['bp']==tree['execution'],'gun request')
    u=only(r for r in select(rows,'UNIT',owner=pid,pid=pid,bp=tree['unit']) if r['t']>=q['t'])
    squad=only(select(rows,'BATTERY',t=u['t'],sid=u['sid'],pid=pid,crew='4'))
    before=only(select(rows,'FOUNDATION',key='G2',pid=pid,t=u['t'],eid=squad['eid']))
    require(int(u['count'])==5 and len(select(rows,'UNIT',sid=u['sid']))==1,'crew')
    require(max(abs(float(x)) for x in before['measured'].split(','))<.1,'already billed')
    billed=only(select(rows,'SCAR_GUN_COST',key='G2',pid=pid,t=u['t']))
    for k,name in RES.items():
        require(abs(value(before,k)-value(billed,k)-tree['cost'][name])<.01,'gun price')
    trace=select(rows,'GUN',sid=u['sid'],pid=pid,eid=squad['eid'])
    require(value(trace[0],'progress')<1 and trace[0]['built']=='false','missing foundation history')
    built=next(r for r in trace if r['built']=='true' and value(r,'progress')==1 and r['can']=='true')
    failed=[x for x in rows if x['kind']=='FAULT' and x['t']<built['t']]
    require(not failed,'failure before completion')
    return dict(file=d['source'],sha256=d['digest'],pid=pid,sid=u['sid'],eid=squad['eid'],order=q['t'],
                foundation=u['t'],ready=built['t'],crew=4,scar_billed=[400,50],native_billed=False,
                pop_change=value(u,'pop')-value(q,'pop'),after_completion_error=d.get('failure'),
                barrage_executions=select(rows,'EXECUTED',bp='howitzer_105mm_barrage_ability_mp'))


def clean_watch(d):
    ev=events(d)
    require(not d.get('failure') and d['mode']=='bridgeA' and not d.get('dual'),'control')
    revoked=select(ev,'REVOKE')
    require(len(revoked)==5 and all(x['remains']=='false' for x in revoked),'revoke')
    states=[r for r in select(ev,'STATE') if r['t']>=2.5]
    require(states and all(not r['intel'] and not r['upgrades'] for r in states),'residual marker')
    return dict(file=d['source'],last_sample=states[-1]['t'],revoked=[r['key'] for r in revoked],
                ai_cp=max(value(r,'cp') for r in states if r['ai']=='true'),
                stock_category_disabled=False,replay=d.get('replay'))


def native_check(tag,phase):
    d=read(tag)
    spec=json.loads((EVIDENCE/f'build_{phase}.json').read_text('utf8'))
    require(d['archive']==spec['pack_sha256'] and d['scanned'] and not d.get('failure'),'archive')
    require(d['qualified']==['0'*32+':16123440'] and any('VictoryPointPlusAnnihilate.scar' in w
            for w in d['warnings']) and only(select(events(d),'START'))['id']=='nil','re-evaluate pack selection')
    require(any(r['intel'] and r['upgrades'] for r in select(events(d),'STATE',ai='true')), 'baseline changed')
    return dict(file=d['source'],archive=d['archive'],scanned=True,qualified=d['qualified'],selected=False)


def cpu_callins(d,trees):
    """No scripted enemy orders. Require the decoded replay plus execution and new ownership."""
    rows=events(d)
    pid=str(d['binding']['enemy'][0])
    require(not d['dual'] and not d.get('failure') and d['replay']['status']=='decoded'
            and not select(rows,'REQUEST',pid=pid),'not an independent CPU')
    out=[]
    for key,code in (('S1','351'),('S2','346')):
        tree=trees[key]
        cmds=select(rows,'EXECUTED',bp=tree['execution'],caster='p'+pid)
        require(len(cmds)==d['replay']['ability_commands'].get(code,0),'replay mismatch')
        for cmd in cmds:
            t=cmd['t']
            unit=only(r for r in select(rows,'UNIT',bp=tree['unit'],pid=pid,owner=pid) if t<=r['t']<=t+.25)
            require(value(unit,'cp')>=tree['cp'] and int(unit['count'])==6,'AI call-in')
            paid=None
            for prior in select(rows,'CPU_PRE',pid=pid):
                if t<=prior['t']<=t+.125:
                    after=only(select(rows,'CPU_POST',pid=pid,t=prior['t']))
                    dt=after['t']-value(prior,'at')
                    cost=value(prior,'mp')-value(after,'mp')+dt*float(prior['rates'].split(',')[0])
                    if dt==.125 and abs(cost-tree['cost']['manpower'])<.1 and value(after,'pop')-value(prior,'pop')==9:
                        paid=round(cost,3)
            out.append(dict(key=key,t=t,sid=unit['sid'],paid_estimate=paid))
    require(out,'no autonomous calls')
    return dict(file=d['source'],events=out,replay=d['replay'])


def inspect_session(d,trees):
    """Conservative classification for any one archived or new probe."""
    report=dict(source=d['source'],mode=d['mode'],failure=d.get('failure'),qualified=d['qualified'],
                archive_scanned=d['scanned'],observed={},rejected=[],unconfirmed=[],ready_for_training=False)
    ev=events(d)
    if d['mode']=='bridgeA':
        try:
            report['filter']=clean_watch(d)
        except (ValueError,KeyError,IndexError,StopIteration):
            report['unconfirmed'].append('marker control or observation duration')
    if d['mode']!='bridgeB':
        return report
    for key,tree in trees.items():
        if select(ev,'REQUEST',key=key):
            try:
                report['observed'][key]=gun_check(d,tree) if key=='G2' else positive(d,key,tree)
            except (ValueError,KeyError,IndexError,StopIteration) as e:
                report['unconfirmed'].append([key,str(e) or 'missing effect observation'])
        for r in select(ev,'DENY',key=key):
            reason=r.get('reason')
            if reason not in ('full','pop','cp','mp','mu','fuel','cooldown'):
                report['unconfirmed'].append([key,reason])
                continue
            try:
                report['rejected'].append(negative(d,key,reason,tree))
            except (ValueError,KeyError,IndexError,StopIteration) as e:
                report['unconfirmed'].append([key,reason,str(e) or 'ambiguous window'])
    return report


def main():
    import argparse
    from catalog import verify
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',help='One recorded JSON filename from evidence (no directories)')
    args=parser.parse_args()
    trees=verify()['trees']
    if args.trace:
        inspection=inspect_session(read_file(EVIDENCE/args.trace),trees)
        print(json.dumps(inspection,indent=2,ensure_ascii=False))
        return
    samples={'S1':'191714','S2':'191714','S4':'194348','S5':'194608','G1':'194225',
             'G3':'193900','G4':'193900','G5':'193900'}
    observed={k:positive(read(tag),k,trees[k]) for k,tag in samples.items()}
    blocks=[('S1','191714','cp'),('S2','191714','cp'),('S1','191324','mp'),('S2','191324','mp'),
            ('G3','191324','fuel'),('G5','191714','mu'),('S1','191714','cooldown'),
            ('S1','193052','full'),('S2','193052','full'),('S1','192856','pop'),('S2','192856','pop')]
    refusals=[negative(read(tag),key,why,trees[key]) for key,tag,why in blocks]
    checks=[]
    for path in sorted(EVIDENCE.glob('1218_*.json')):
        data=json.loads(path.read_text('utf8'))
        require(data['before']==data['after']==GUARD,'guard '+path.name)
        if 'pid' in data:
            require(data['start']==data['prelaunch']==ZERO and data['isolated'] and data['exited'],
                    'isolation '+path.name)
        checks.append(dict(file=path.name,sha256=sha(path),launched='pid' in data,
                           failure=data.get('failure'),replay=data.get('replay',{}).get('status')))
    save('sessions.json',checks)
    out=dict(observed_effects=observed,refusals=refusals,
             pack=[native_check('194036','A'),native_check('194055','B')],
             local_filter=[clean_watch(read(t)) for t in ['190858','190949','193310','195158']],
             autonomous=[cpu_callins(read('193739'),trees),cpu_callins(read('194225'),trees)],
             artillery=[gun_check(read('194951'),trees['G2'])],
             unresolved=['S3 targeted cast','G2 native construction billing and barrage impact','S5/G5 cooldown and critical repair',
                         'native win selection','category-level exclusion','bilateral policy parity'],
             ready_for_training=False)
    save('acceptance.json',out)
    print('Effects:',list(observed),'Negative windows:',len(refusals),'Native category closure: unverified')


if __name__=='__main__':
    main()
