"""Evidence replay. A receipt or clean process exit is never a pass criterion."""
import json
import re

import acceptance as old
from acceptance import only, value, read_file, actor, ZERO, GUARD
from catalog import verify
from sga import EVIDENCE, HERE, require, save, sha
from mines import SPEC


CYCLE = '204052'
FOCUS = '204146'
GUN = '205304'
MINES = ('203952','204021')
FAIR = ('203606','203527','203759','204541')
NEGATIVE = [('S1','191714','cp'), ('S2','191714','cp'), ('S1','191324','mp'),
            ('S2','191324','mp'), ('G3','191324','fuel'), ('G5','191714','mu'),
            ('S1','191714','cooldown'), ('S1','193052','full'), ('S2','193052','full'),
            ('S1','192856','pop'), ('S2','192856','pop')]


def rows(data, plan):
    require(data.get("finish") == data['prelaunch'] == data['start'] == ZERO and
            data['before'] == data['after'] == GUARD and data['boundary'] and data['exited'] and
            data['isolated'] and not data.get('failure') and not data['faults'] and data['plan'] == plan,
            'invalid launch, runtime or exit')
    if plan in ('cycle', 'focus', 'battery', 'mines'):
        require(data['dual'] and data['mode'] == ('bridgeA' if plan == 'mines' else 'bridgeB'), 'wrong case')
    result = []
    for line in data['events']:
        clock, event, *fields = line.split()
        row = dict(part.split('=', 1) for part in fields if '=' in part)
        row.update(t=float(clock), event=event)
        require(event != "FAULT", "SCAR failure")
        result.append(row)
    if data['dual']:
        require(len(matches(result, "LAB", ai="false")) == 2, 'controller conflict')
    return result


def matches(events, event, **attrs):
    return [r for r in events if r["event"] == event and all(r.get(k) == v for k, v in attrs.items())]


def one(events, event, **attrs):
    return only(matches(events, event, **attrs))


def debit(before, after, **amounts):
    for key, price in amounts.items():
        require(abs(value(before, key)-value(after, key)-price) < .015 and value(after, key) >= 0, key+' balance')


def mine_check(d):
    r = rows(d, 'mines')
    one(r, 'MINES_END')
    one(r, 'STOP')
    sov = d['host'] == 'soviet'
    cases = {'tm35': 1, 'demo': 1} if sov else {'teller': 1, 'field': 4}
    out = {}
    for state in ('false','true'):
        contact=one(r,'CONTACT',suppressed=state,fighting='true')
        refusal=one(r,'MINE_DENY',reason='unsafe',t=contact['t'])
        require(value(refusal,'mu')>=SPEC[refusal['kind']][2] and
                not matches(r,'LAY',t=contact['t']), 'unsafe order')
    seen = set()
    for key in cases:
        aborted = one(r, 'ABORT_CHECK', kind=key, absent='true')
        cancel = one(r, 'ABORT', kind=key)
        require(cancel['t']<aborted['t'] and abs(value(aborted,'net'))<.08, 'missing mine refund')
        tests=matches(r,'SITE_DENY',kind=key)
        require(len(tests)==cases[key]+1 and all(x['reason'] in ('site','blocked') for x in tests), 'site check')
        lays=matches(r,'LAY',kind=key)
        require(len(lays)==len(tests), 'attempt count')
        for lay in lays:
            one(r,'MINE_DENY',kind=key,t=lay['t'],reason='pending')
        require(all(value(x,'price')==SPEC[key][2] for x in matches(r,'MINE_COST',kind=key)), 'price')
        require(lays[0]['t']<cancel['t']<aborted['t']<lays[1]['t'], 'cancel order')
        rate=float(lays[0]['rates'].split(',')[1])
        require(abs(value(lays[0],'mu')+rate*(aborted['t']-lays[0]['t'])-value(aborted,'mu'))<.08, 'cancel balance')
    if not sov:
        require([int(x['total']) for x in matches(r,'FIELD_LIVE')]==[4,8,12,16], 'persistence')
    for kind, count in cases.items():
        _, _, cost, name = SPEC[kind]
        builds = matches(r, 'BUILT', kind=kind)
        require(len(builds) == count, 'product count')
        denied = matches(r, 'MINE_DENY', kind=kind)
        require(all(row['want'] == row['reason'] and value(row, 'diff') == 0 for row in denied), 'denial')
        require(any(x['reason'] == 'ammo' and value(x, 'mu') < cost for x in denied), 'ammo gate')
        result = []
        for b in builds:
            pid, sid, eid = b['pid'], b['sid'], b['eid']
            require(actor(d, pid, 'S' if sov else 'G') == 'host', 'wrong sapper')
            require(b['idle']=='true' and abs(value(b, 'net')-cost)<.1, 'idle/net')
            u = one(r, 'UNIT', owner=pid, sid=sid)
            require(u['bp'] == ('combat_engineer_squad_mp' if sov else 'pioneer_squad_mp'), 'builder')
            window = [x for x in r if b['t']-value(b, 'duration') <= x['t'] <= b['t']]
            start = one(window, 'LAY', kind=kind, pid=pid, sid=sid, bp=name)
            require(value(start, 'mu') >= cost and 0 < value(b, 'duration') <= 42, 'price or duration')
            one(window, 'MINE_DENY', kind=kind, reason='pending', t=start['t'])
            one(window, 'MINE_DENY', kind=kind, reason='overlap', t=b['t'])
            charge = one(window, 'MINE_COST', kind=kind, eid=eid, source='native' if kind=='demo' else 'scar')
            samples = matches(window, 'OBJECT', owner=pid, eid=eid, bp=name)
            require(samples and eid not in seen and value(charge, 'price') == cost, 'billing target')
            seen.add(eid)
            rate = float(start['rates'].split(',')[1])
            require(abs(value(start, 'mu') + rate*(b['t']-start['t']) - value(b, 'mu') - cost) < .1, 'ammo balance')
            release = one(r, 'RELEASE', kind=kind, sid=sid, eid=eid)
            require(value(release, 'move') >= 7 and 3 <= release['t']-b['t'] < 35, "builder not released")
            if kind != 'demo':
                require(value(samples[0], 'progress') < 1 and abs(value(samples[0], 'net')) < .05, 'foundation')
            if kind == 'field':
                children = matches(window, 'OBJECT', owner=pid, bp='mine_field_mine_mp')
                border = matches(window, 'OBJECT', owner=pid, bp='mine_field_border_mp')
                ids = {x['eid'] for x in children if value(x,'hp') > 0}
                require(len(ids) == 4 and not ids & seen and len(border) == 4 and
                        value(b, 'children') == 4, "no field replacement")
                seen.update(ids)
            elif kind == 'demo':
                start_cast = one(window, 'EXECUTED', bp='engineer_demo_mp')
                end_cast = one(window, 'COMPLETE', bp='engineer_demo_mp', caster=start_cast['caster'])
                require(end_cast['t']-start_cast['t'] >= 10 and samples[0]['t']-start_cast['t'] >= 10, 'demo timing')
                shot = one(r, 'DETONATE', eid=eid, friendly12='false')
                for why in ['friendly', 'no_target']:
                    require(any(x['t'] < shot['t'] for x in matches(r, 'SAFE', eid=eid, reason=why)), why)
                lure = one(r, 'LURE', eid=eid, sid=shot['target'])
                require(lure['t'] < shot['t'] and value(shot, 'dist') <= 4, 'unsafe blast')
                enemy = one(r, 'UNIT', sid=shot['target'])
                require(enemy['owner'] != pid and enemy['owner'] == enemy['pid'], 'friendly fire')
                blast = one(r, 'BLAST', eid=eid, target=shot['target'], present='false', valid='false')
                require(0 < blast['t']-shot['t'] < 5 and value(blast,'hp') < value(shot,'hp'), 'no damage')
                out['explosion'] = dict(target=shot['target'], at=shot['t'], distance=value(shot, 'dist'),
                                        hp=[value(shot,'hp'), value(blast,'hp')])
            else:
                require(value(samples[-1], 'progress') == 1 and value(samples[-1], 'hp')>0, 'unfinished')
            result.append(dict(eid=eid, paid=cost, at=b['t'], sid=sid, move=value(release,'move')))
        out[kind] = result
    return out


def gun_check(d):
    r = rows(d, 'battery')
    a, b = matches(r, 'BATTERY')
    pid = a['pid']
    require(actor(d, pid, 'G2') == 'host' and a['eid'] != b['eid'] and a['sid'] != b['sid'], 'distinct guns')
    one(r,'GUN_ROUTE',caster='member')
    require(len(matches(r, 'SCAR_GUN_COST')) == 2, 'double bill')
    for g, q in zip([a, b], matches(r, 'REQUEST', key='G2'), strict=True):
        unit = one(r, 'UNIT', sid=g['sid'], owner=pid, bp='howitzer_105mm_le_fh18_artillery_mp')
        require(g['pid'] == pid and g['crew']=='4' and unit['count']=='5' and value(q,'cp') >= 8 and
                q['t'] < g['t'] and value(g, 'pop')-value(q,'pop') == 13, 'crew or CP')
        pre = one(r, 'FOUNDATION', eid=g['eid'], key='G2')
        require(max(map(abs, map(float, pre['measured'].split(',')))) < .1, 'prior debit')
        cost = one(r, 'SCAR_GUN_COST', key='G2', t=g['t'], pid=pid)
        debit(pre,cost,mp=400,fu=50,mu=0)
    stop = one(r, 'INTERRUPT', eid=a['eid'])
    revoke = one(r, 'CANCEL', eid=a['eid'], sid=a['sid'])
    require(0 < value(stop,'progress') < 1 and stop['progress']==revoke['progress'] and
            revoke['t']-stop['t'] >= 8, 'not interrupted')
    debit(revoke, one(r,'CANCEL_RETURN',pid=pid,t=revoke['t']), mp=-400,fu=-50,pop=13)
    gone = one(r, 'CANCEL_GONE', sid=a['sid'], eid=a['eid'])
    require(abs(value(gone,'mp_delta')-400)<.15 and abs(value(gone,'fuel_delta')-50)<.15 and
            gone['t'] < b['t'], 'refund')
    one(r,'REFUNDED', eid=a['eid'],extra='0,0')
    ab = 'howitzer_105mm_barrage_ability_mp'
    request = one(r,'BARRAGE',pid=pid,sid=b['sid'],eid=b['eid'],bp=ab,x='0',z='0')
    track = matches(r,'GUN',pid=pid,sid=b['sid'],eid=b['eid'])
    one(track,'GUN',t=request['t'],built='true',progress='1',can='true')
    caster = 'e'+b['eid']
    fired = one(r,'EXECUTED',bp=ab,caster=caster)
    done = one(r,'COMPLETE',bp=ab,caster=caster)
    require(request['t']<=fired['t']<done['t'] and
            any(fired['t']<=x['t']<done['t'] and x['marker']==x['active']=='true' and x['can']=='false'
                for x in track), 'no fire state')
    ready = next(x for x in track if x['t']>done['t'] and x['can']=='true')
    return dict(cancel=a['eid'],refund=[400,50],gun=b['eid'],crew=4,request=request['t'],
                fired=fired['t'],complete=done['t'],available=ready['t'])


def repair_check(d, key, tree):
    r = rows(d, 'cycle')
    pay = matches(r,'PAY',key=key)
    first, second = pay
    pid, sid, eid = (first[k] for k in ('pid','sid','eid'))
    seat = actor(d,pid,key)
    unit = one(r, 'UNIT', pid=pid, owner=pid, sid=sid)
    require(unit['bp'] == ('m5_halftrack_squad_mp' if key=='S5' else 'infantry_250_halftrack_mp'), 'vehicle')
    who = dict(pid=pid,sid=sid,eid=eid,key=key)
    require(len(matches(r, 'PAID',**who))==2, 'duplicate fee')
    cast = dict(caster='s'+sid,bp=tree['execution'])
    require(len(matches(r,'EXECUTED',**cast))==2, 'cast count')
    outcomes = []
    for row, event in zip(pay, ['RESTORED','HEALED']):
        t = row['t']
        require(all(row[k]==v for k,v in who.items()), 'vehicle switch')
        require(value(row,'cp')>=tree['cp'] and value(row,'hp')<value(row,'max') and
                row['safe']==row['can']=='true' and row['active']=='false', 'repair prerequisites')
        paid = one(r,'PAID',t=t,**who)
        debit(row,paid,mu=35)
        one(r,'EXECUTED',t=t,**cast)
        healed = one(r,event,**who)
        require(any(t<x['t']<=healed['t']+.5 for x in matches(r,'COMPLETE',**cast))
                and 0<healed['t']-t<26 and value(healed,'hp')>value(row,'hp'), 'no healing')
        outcomes.append(dict(time=t,mu=[value(row,'mu'),value(paid,'mu')],hp=[value(row,'hp'),value(healed,'hp')]))
    block = one(r,'COOLDOWN',**who)
    check = one(r,'RETRY_RESULT',t=block['t'],**who)
    lock = one(r,'GATE_BLOCK',key=key,eid=eid,t=block['t'],reason='cooldown')
    require(first['t'] < block['t'] < first['t']+60 <= second['t'] and lock['engine']==block['can']
            and value(block,'mu')>=35 and value(block,'hp') < value(block,'max') and
            block['hp']==check['hp'] and block['safe']=='true' and block['active']=='false', 'ambiguous cooldown')
    debit(block, check, mu=0)
    require(not any(first['t']<x['t']<second['t'] for x in matches(r,'EXECUTED',**cast)), 'extra effect')
    require(block['can']==('false' if key=='G5' else 'true'), 'recheck native cooldown interpretation')
    return dict(seat=seat,sid=sid,eid=eid,casts=outcomes,blocked=block['t'],native_can=block['can'])


def mark_run(data, plan):
    stream = rows(data, plan)
    require(plan in ('focus','cycle'), 'unexpected mark plan')
    n = 2 if plan == 'focus' else 1
    checked = []
    orders = matches(stream, 'MARK_SEND')
    require(len(orders)==len(matches(stream,'MARK_PAID'))==len(matches(stream,'MARK_EVENT'))==
            len(matches(stream,'EXECUTED',bp='mark_vehicle'))==n, 'mark casts')
    for q in orders:
        t,pid,eid,sid = (q[k] for k in ['t','pid','eid','target'])
        require(actor(data,pid,'S3')=='host' and q['can']==q['visible']=='true' and
                value(q,'cp')>=8 and value(q,'mu')>=80, 'mark prerequisites')
        victim = one(stream,'UNIT',sid=sid,bp='infantry_250_halftrack_mp')
        require(victim['owner']==victim['pid']!=pid and victim['t'] < t, 'wrong target')
        window = [e for e in stream if t<=e['t']<=t+1]
        one(window,'EXECUTED',caster='e'+eid,bp='mark_vehicle')
        one(window,'MARK_EVENT',eid=eid,target=sid,pid=pid)
        plane = one(window,'UNIT',bp='il-2_sturmovik_mark_vehicle_squad_mp',owner=pid,pid=pid)
        paid = one(window,'MARK_PAID',pid=pid,eid=eid,target=sid)
        post = one(window,'MARK_CHECK',pid=pid,target=sid)
        require(plane['t']>t and post['t']>paid['t'] and abs(value(post,'net')-80)<.05, 'mark effect')
        for event in [paid,post]:
            net=value(q,'mu')+(event['t']-t)*float(q['rates'].split(',')[1])-value(event,'mu')
            require(abs(net-80)<.05 and value(event,'mu')>=0, 'unpaid mark')
        checked.append(dict(time=t,paid=80,target=sid,aircraft=plane['sid'],source=paid['source']))
    if plan=='focus':
        cp = one(stream,'PRE_CP',reason='cp',visible='true')
        target = one(stream,'NO_TARGET',reason='target')
        require(value(cp,'cp')<8 and value(cp,'mu')>=80 and value(target,'cp')>=8 and
                value(target,'mu')>=80, 'negative isolation')
        a,b=matches(stream,'MARK_SEND')
        retry=one(stream,'MARK_RETRY',reason='cooldown',target=a['target'],visible='true')
        require(a['target']==b['target']==cp['target'] and a['eid']==b['eid'] and value(retry,'mu')>=80 and
                a['t']<retry['t']<a['t']+105<=b['t'] and
                one(stream,'COMPLETE',caster='e'+a['eid'],bp='mark_vehicle')['t']<b['t'], 'mark cooldown')
        denials = [cp,target,retry]
    else:
        mu = one(stream,'MARK_DENY',reason='mu',visible='true')
        require(value(mu,'cp')>=8 and value(mu,'mu')<80 and mu['target']==orders[0]['target']
                and mu['t']<orders[0]['t'], 'invalid ammo case')
        denials = [mu]
    residuals = []
    for deny in denials:
        follow = next(x for x in stream if x['t']>deny['t'] and deny['pid']==x.get('pid') and 'mu' in x)
        elapsed = follow['t']-deny['t']
        net = value(deny,'mu')+elapsed*float(deny['rates'].split(',')[1])-value(follow,'mu')
        require(elapsed<=3 and abs(net)<.02, 'mark refusal charged')
        residuals.append(dict(at=deny['t'], checked=follow['t'], reason=deny['reason'], net=net))
    return dict(casts=checked,denied=residuals)


def mark_check(d, low):
    focus = mark_run(d,'focus')
    control = mark_run(low,'cycle')
    return dict(casts=focus['casts']+control['casts'],
                denied=sorted(focus['denied']+control['denied'],key=lambda r:r['at']))


def atomic_check(data):
    # Never borrow a successful event from a different game for a live check.
    plan = data['plan']
    require(data['map']=='across_the_rhine_2v2','wrong map')
    if plan=='mines':
        return mine_check(data)
    if plan=='battery':
        return {'G2':gun_check(data)}
    out={'S3':mark_run(data,plan)}
    if plan=='cycle':
        trees=verify()['trees']
        for key in ['S5','G5']:
            out[key]=repair_check(data,key,trees[key])
    return out


def field_mark(d, cpu, stream):
    """Non-scripted enemy Panzer IV. Validate the remote target and local cost."""
    send = one(stream, 'MARK_SEND', bp='panzer_iv_squad_mp', visible='true',can='true')
    t, pid, eid, sid = (send[k] for k in ('t','pid','eid','target'))
    require(actor(d,pid,'S3')=='host' and value(send,'cp')>=8 and value(send,'mu')>=80, 'field gate')
    require(one(stream,'UNIT',owner=cpu,pid=cpu,sid=sid,bp=send['bp'])['t']<t,'enemy missing')
    one(stream,'MARK_EVENT',eid=eid,target=sid,pid=pid,t=t)
    one(stream,'EXECUTED',caster='e'+eid,bp='mark_vehicle',t=t)
    plane = one(stream,'UNIT',bp='il-2_sturmovik_mark_vehicle_squad_mp',owner=pid,pid=pid)
    require(t<plane['t']<=t+.5 and one(stream,'COMPLETE',caster='e'+eid,bp='mark_vehicle')['t']>t,
            'field mark effect')
    for event in ['MARK_PAID','MARK_CHECK']:
        row=one(stream,event,pid=pid,target=sid)
        net=value(send,'mu')+(row['t']-t)*float(send['rates'].split(',')[1])-value(row,'mu')
        require(t<row['t']<=t+1 and abs(net-80)<.05,'field mark debit')
    return dict(target=sid,aircraft=plane['sid'],time=t,net=net)


def fair_check(d,trees):
    r = rows(d,'field')
    replay = d['replay']
    require(d.get('end') and not d['dual'] and replay['status']=='decoded' and replay['payload_errors']==0,
            'need full autonomous replay')
    cpu = only(pid for pid,(_,_,host) in d['binding']['identities'].items() if not host)
    states=[x for x in matches(r,'STATE') if x['t']>=3]
    require({x['pid'] for x in states}==set(d['binding']['identities']) and
            all(x['ai']==('true' if x['pid']==cpu else 'false') and not x['intel'] for x in states)
            and not matches(r,'REQUEST',pid=cpu), 'CPU or intel')
    masks={k:{v['marker']:v['cp'] for v in trees.values() if v['server']==n}
           for k,n in [('soviet',5575),('german',6117)]}
    for row in states:
        allowed=masks[row['race']] if d['mode']=='bridgeB' else {}
        for k in filter(None,row['upgrades'].split(',')):
            require(k in allowed and value(row,'cp')>=allowed[k], 'stock upgrade')
    revoked=matches(r,'REVOKE')
    require(len(revoked)==5 and all(x['remains']=='false' and x['t']<2.5 for x in revoked), 'stock commander')
    ready=[x for x in matches(r,'LOCK3472') if value(x,'cp')>=8 and value(x,'mu')>=100]
    require(ready and all(x['can']=='false' for x in matches(r,'LOCK3472')), 'IL-2 can cast')
    allowed={'346','351','272'} if d['mode']=='bridgeB' else set()
    require(set(replay['ability_commands'])<=allowed and
            not matches(r,'EXECUTED',bp='il-2_sturmovik_attack_advanced'), 'extra strike')
    require(replay['picks'] and all(x['cpu'] in (14919,22,2253,2247,2249,2) for x in replay['picks']), 'unknown pick')
    prices=matches(r,'RATE251',stage='after')
    require(prices and all(value(x,'price')==90 for x in prices), 'persistent bulletin discount')
    if d['host']=='soviet':
        one(r,'NORMALIZED',pid=cpu,before='85.5',after='90')
        one(r,'COUNTER',pid=cpu,key='ability_cost_grenadiers',result='true')
    else:
        one(r,'COUNTER',pid=cpu,key='build_su76_stug',result='true')
    mark=field_mark(d,cpu,r) if d['host']=='soviet' and d['mode']=='bridgeB' else None
    return dict(cpu=cpu,ticks=replay['ticks'],picks=replay['picks'],commands=replay['ability_commands'],mark=mark,
                revoked=[x['key'] for x in revoked],qualified_negative_samples=len(ready))


def entry_check():
    """Recheck the shipped two-argument call and the selected path separately."""
    from sga import ARCH, GYM, ROOT, SEED, Sga
    import probe_commander as probe
    cmd='Game_StartSkirmish("%s", "Promoter_LocalBattleStarted")'
    require(sha(probe.DLL)==probe.BRIDGE and cmd.encode() in probe.DLL.read_bytes(), 'launcher mismatch')
    lines=(GYM/'hook/src/session_bootstrap.cpp').read_text('utf8').splitlines()
    pos=only(i for i,l in enumerate(lines,1) if cmd in l.replace(chr(92)+'"', '"'))
    data=Sga(ARCH/'Data.sga')
    scar=data.read('scar/command.scar').decode('utf8','replace').splitlines()
    api=(ROOT/'game/Tools/WSciteAPI/BIA_ScarFunctions.api').read_text('latin1').splitlines()
    require(not any('Command_PlayerSquadAbility(' in line for line in api) and
            'Util_GetPosition(target)' in ''.join(scar[1239:1268]),'unexpected player target binding')
    selectors=[l.strip() for l in (SEED/'user/configuration_user.lua').read_text('utf8').splitlines()
               if 'setting' in l and re.search(r'win.?condition|victory|game.?mode|skirmish',l,re.I)]
    modes={}
    for phase,tag in [('A','200745'),('B','200811')]:
        d=old.read(tag)
        require(d['finish']==ZERO and not d.get('failure') and d['mode']=='pack'+phase and
                d['archive']==sha(probe.verified_archive(phase).path) and d['scanned'] and
                d['qualified']==['0'*32+':16123440'] and
                any('Win Condition Name: victory_point' in x for x in d['warnings']) and
                any('VictoryPointPlusAnnihilate.scar' in x for x in d['warnings']) and
                any('START id=nil count=nil option=nil' in x for x in d['events']), 'selection result changed')
        modes[phase]=dict(file=d['source'],selected=d['qualified'],scanned=True,custom_active=False)
    return dict(call=cmd,source_line=pos,bridge=probe.BRIDGE,config_selectors=selectors,
                packages=modes,player_squad_overload=False,api_sha=sha(ROOT/'game/Tools/WSciteAPI/BIA_ScarFunctions.api'))


def summarize():
    from probe_commander import protected, no_games
    facts=verify()
    trees=facts['trees']
    paid={'S1':'191714','S2':'191714','S4':'194348','G1':'194225','G3':'193900','G4':'193900'}
    stages={key:old.positive(old.read(tag),key,trees[key]) for key,tag in paid.items()}
    negatives=[old.negative(old.read(tag),key,reason,trees[key]) for key,tag,reason in NEGATIVE]
    cycle=old.read(CYCLE)
    stages['S3']=mark_check(old.read(FOCUS),cycle)
    stages['G2']=gun_check(old.read(GUN))
    require(stages['G2']==gun_check(old.read('203713')), 'battery replication')
    for key in ('G5','S5'):
        stages[key]=repair_check(cycle,key,trees[key])
    require(set(stages)==set(trees),'skill coverage')
    explosives={}
    for tag in MINES:
        explosives.update(mine_check(old.read(tag)))
    require(set(explosives)==set(SPEC)|{'explosion'}, 'sapper coverage')
    fair={t:fair_check(old.read(t),trees) for t in FAIR}
    require(any('il-2_sturmovik_attack_advanced' in r['revoked'] for r in fair.values()), 'missing airstrike challenge')
    cpu=old.cpu_callins(old.read('203759'), trees)
    recorded={}
    for file in sorted(EVIDENCE.glob('1218_2?????_??????_*.json')):
        if not '200733'<=file.name[5:11]<=GUN:
            continue
        session=json.loads(file.read_text('utf8'))
        require(session.get('finish')==ZERO and session['before']==session['after']==GUARD, 'session guard '+file.name)
        if session.get('pid') is not None:
            require(session['start']==session['prelaunch']==ZERO and session['isolated'] and session['exited']
                    and session['personal_local_match']==[5575,6117], 'private desktop/cleanup '+file.name)
        recorded[file.name]=dict(sha256=sha(file),launch=session.get('pid') is not None,
                     plan=session['plan'],failure=session.get('failure'),last=session.get('events',[''])[-1:],
                     complete_replay=session.get('replay',{}).get('status')=='decoded')
    sources={f.name:sha(f) for f in sorted(HERE.iterdir()) if f.suffix in ('.py','.scar','.sga')}
    res=dict(archive=entry_check(), skills=stages, mines=explosives, controls=fair, cpu=cpu, catalog=catalog_refs(),
             baseline=paid, archived_negatives=negatives, newer=dict(cycle=CYCLE,focus=FOCUS,gun=GUN,mines=MINES), runs=recorded,
             files=sources, ready_for_training=False, protected=protected(), games=no_games())
    save('closure.json',res)
    print('Validated skills',len(stages),'sapper actions',len(SPEC),'including detonation')
    print('Bridge replay checks',len(fair), 'custom .win active',False)
    print('Current-stage runs',len(recorded),'launches',sum(s['launch'] for s in recorded.values()),
          'with errors',sum(bool(s['failure']) for s in recorded.values()))
    print(res['protected'],res['games'])
    return res


def catalog_refs():
    import mines
    report=mines.verify()
    facts=verify()
    return dict(mines=report,blueprints=facts['verified'],counters=facts['counters'])


if __name__=='__main__':
    summarize()
