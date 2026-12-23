"""Derive focus tables. Compare pairs on the same map, with tied ranks worth half."""
import csv
from collections import Counter, defaultdict
from statistics import mean, median

from focus_audit import HISTORY, OUT, POINTS, load, save, require
from schedule import OLD

HEADS=('macro','micro','point','gates')
SKILLS=('optics','teller','contact','finish','command_panzer','emergency_repair')


def average(rows):
    return mean(rows) if rows else None


def record(d,t):
    snap=d['stages'].get(str(t))
    if not snap:
        return None
    stats={k:v for k,v in snap.items() if k not in ('time','score')}
    stats.update(caps=sum(f<=t/1.5 for f in d['captures']),
                 breach=int((d['breach'] or 1e6)<=t),
                 exposed=int((d['exposed'] or 1e6)<=t))
    for k in ('t2','t3','t4','pak','mg','gren','pg','mt','p4','cmd','stug','guards','mortar','t85','snare','routes'):
        n=sum(v<=t for v in d[k])
        stats[k]=int(bool(n)) if k in ('t2','t3','t4') else n
    return stats


def compare(groups,key):
    comparisons=score=0
    for rows in groups:
        win=Counter(s[key] for w,s in rows if w)
        loss=Counter(s[key] for w,s in rows if not w)
        comparisons+=win.total()*loss.total()
        score+=sum(n*m*(1 if x>y else .5 if x==y else 0)
                   for x,n in win.items() for y,m in loss.items())
    return dict(n=comparisons,auc=score/comparisons)


def phase(rows,t):
    per_map=defaultdict(list)
    for d in rows:
        s=record(d,t)
        if s is not None:
            per_map[d['map']].append((d['win'],s))
    both=sum(per_map.values(),[])
    result=dict(rank={},pooled={},same_map={},maps={})
    for key in both[0][1]:
        result['pooled'][key]=compare([both],key)
        result['same_map'][key]=compare(per_map.values(),key)
    for method in ('pooled','same_map'):
        result['rank'][method]=sorted(result[method],key=lambda k:abs(result[method][k]['auc']-.5),reverse=True)
    for label,group in [('all',both),*per_map.items()]:
        result['maps'][label]={}
        for status in (True,False):
            data=[s for w,s in group if w==status]
            result['maps'][label]['win' if status else 'loss']=dict(n=len(data),
                **{k:mean(s[k] for s in data) for k in data[0]} if data else {})
    return result


def ending(rows):
    out={k:mean(d[k] for d in rows) for k in ('capture','loss','hq','veh','undef','medium','seconds','delta')}
    out.update(n=len(rows),vp=[mean(d['vp'][i] for d in rows) for i in (0,1)],
               hq0=sum(d['hq']==0 for d in rows),vp0=sum(d['vp'][0]==0 for d in rows),
               positive_loss=sum(d['delta']>0 and not d['win'] for d in rows))
    for k in ('t2','t3','t4','pak','mg','gren','pg','mt','p4','cmd','stug','guards','mortar','t85','snare'):
        times=[d[k][0] for d in rows if d[k]]
        out[k]=dict(n=len(times),first=average(times),median=median(times) if times else None,
                    total=sum(len(d[k]) for d in rows))
    out['tank_gap']=dict(Counter('observed' if d['mt'] else 'no_t3' if not d['t3'] else
        'no_producer' if not d['first']['producer'] else 'fuel' if not d['first']['fuelReady'] else
        'mp' if d['first']['peakMpWithFuel']<350 else 'order' if d['first']['order'] else 'other' for d in rows))
    samples=[(g,z) for d in rows for t,hp,v,h,g,z in d['home'] if hp and v and t<=900]
    out['early']=dict(home_vehicle_samples=len(samples),guard=sum(g>0 for g,z in samples),
        setup=sum(z==1 and g>0 for g,z in samples),
        post_pak_no_setup=sum(any(v and not z and hp and d['pak'][0]<t<=900 for t,hp,v,h,g,z in d['home']) for d in rows),
        t85_before_pak=sum(bool(d['t85']) and d['t85'][0]<d['pak'][0] for d in rows),
        t85_before_mt=sum(bool(d['t85']) and d['t85'][0]<(d['mt'] or [1e6])[0] for d in rows))
    return out


def actions(rows):
    out={}
    for k in SKILLS:
        totals=sum((Counter(d['actions'][k]) for d in rows),Counter())
        probs=[d['prob'][k] for d in rows if k in d['prob']]
        require(sum(v[0] for v in probs)==totals['opportunities'],'opportunity mismatch')
        out[k]=dict(totals,mean_p=sum(v[1] for v in probs)/totals['opportunities'] if probs else None,
                    max_p=max((v[2] for v in probs),default=None))
    return out


def cut(rows,rule):
    out=[]
    for flag in (True,False):
        group=[d for d in rows if bool(rule(d))==flag]
        out.append(dict(n=len(group),wins=sum(d['win'] for d in group),
                        dvp=average([d['delta'] for d in group])))
    return out


def stats():
    data=load(OUT/(HISTORY.name+'.json'))
    train=[d for d in data['rows'] if d['role']=='train' and d['opponent']=='soviet']
    require(all(len(d['mt'])==d['medium'] and (d['mt'] or [0])[0]==d['first']['seen']
                and len(d['captures'])==d['capture'] and not d['cmd_fail'] for d in train),'event inference')
    full={}
    full['phases']={str(t):phase(train,t) for t in POINTS}
    full['end']={k:ending([d for d in train if d['win']==w]) for k,w in (('win',True),('loss',False))}
    full['splits']={k:cut(train,fn) for k,fn in dict(
        vp600=lambda d:d['stages']['600']['vps']>=2,
        vp900=lambda d:d['stages']['900']['vps']>=2,
        zero600=lambda d:d['stages']['600']['vps']==0,
        zero900=lambda d:d['stages']['900']['vps']==0,
        fuel900=lambda d:d['stages']['900']['fr']<13,
        earlyPak=lambda d:d['pak'][0]<=600,
        earlyMT=lambda d:d['mt'] and d['mt'][0]<=900,
        early85=lambda d:d['t85'] and d['t85'][0]<=900,
        first85=lambda d:d['t85'] and d['t85'][0]<(d['mt'] or [1e6])[0],
        earlyGuard=lambda d:d['guards'] and d['guards'][0]<=600,
        earlyMortar=lambda d:d['mortar'] and d['mortar'][0]<=900,
        lostVP=lambda d:d['stages']['600']['vps']==0 and d['stages']['900']['vps']==0,
        afterPak=lambda d:any(v and not z and hp and d['pak'][0]<t<=900 for t,hp,v,h,g,z in d['home']),
        firstCommand=lambda d:d['cmd'] and d['cmd'][0]==d['mt'][0],
        undef=lambda d:d['undef']>=40).items()}
    full['actions']=dict(train=actions(train),
        candidate=actions([d for d in data['rows'] if d['role']=='candidate']),
        parts=[actions(train[i:i+184]) for i in (0,184,368)])
    curve=[]
    for u in data['updates']:
        row={k:u[k] for k in ('round','gen','epochs','projections','backtracks')}
        subset=[d for d in train if int(d['key'][1:5])==u['round']]
        row.update(parent_wins=sum(d['win'] for d in subset),parent_mean_dvp=mean(d['delta'] for d in subset))
        for key in ('anchor','kl'):
            row.update({key+'_'+col:v for col,v in zip(HEADS,u[key])})
            row[key+'_sum']=sum(u[key])
        for a in SKILLS:
            for field in ('n','before','after','step'):
                row[a+'_'+field]=u['tactics'][a][field]
        curve.append(row)
    with (OUT/'backbone.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=curve[0])
        writer.writeheader()
        writer.writerows(curve)
    full['maps']={}
    for name in OLD:
        g=[d for d in train if d['map']==name]
        full['maps'][name]=dict(n=len(g),wins=sum(d['win'] for d in g),dvp=mean(d['delta'] for d in g),
            no_mt=sum(not d['mt'] for d in g),hq0=sum(d['hq']==0 for d in g))
    save(OUT/'history_stats.json',full)


if __name__=='__main__':
    stats()
