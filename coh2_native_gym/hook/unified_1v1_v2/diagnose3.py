"""Recompute Hotfix 3 evidence. Read history only, never start a game."""
from collections import Counter, defaultdict
import json, re, math, statistics as st
from pathlib import Path
from policy import BUILD,RUNS,ACTIONS,require,sha,HOSTS
import run
from episodes import load,save,log_counts
HIST=['20261218_232853_57752','20261220_020307_8460']
OUT=BUILD/'hotfix3'
def mean(xs):
    return round(st.mean(xs),4)

def describe(rows):
    return dict(n=len(rows),wins=sum(x['win'] for x in rows),dvp=mean(x['delta'] for x in rows),
                **{k:sum(x[k] for x in rows) for k in ['medium','capture','t3','t4','seconds','cmd_ok','cmd_fail']},
                actions={k:[sum(x['actions'][k][f] for x in rows) for f in
                   ['opportunities','chosen','dispatched','effective','interrupted']] for k in ACTIONS})

def analyse(folder,g):
    base=folder/g['key']
    require(g==load(base/'verified.json'),'row mismatch')
    dest=base/str(len(g['attempts']))
    log=dest/'native.log'
    s=log.read_text('utf8')
    result=load(dest/'result.json')
    require(log_counts(s)==g['actions'] and g['capture']==s.count('P5_CAPTURE ') and
            not g['explore'] and result['passed'] and result['model_sha']==g['sha'],'log crosscheck')
    def matches(k):
        return [dict(re.findall(r'(\w+)=([^ ]+)',line),line=i) for i,line in enumerate(s.splitlines(),1) if k in line]
    def counter(k,field):
        return dict(Counter(x[field] for x in matches(k)))
    steps={int(f):list(map(float,vals)) for f,*vals in re.findall(
        r'GYM_STEP #(\d+) t=([\d.]+) mp=(\d+) fu=(\d+) fr=([\d.]+) pop=(\d+)/\d+ pts=\d+\(own=(\d+) vp=(\d+)/\d+\).*? K/L=\d+/(\d+)',s)}
    caps=matches('P5_CAPTURE ')
    reads=matches('TTC2_READ ')
    picks=matches('TTC2_PICK ')
    eng=Counter()
    probs=defaultdict(list)
    evade=Counter()
    prev={}
    for x in picks:
        k=ACTIONS[int(x['mask']).bit_length()-2]
        p=math.exp(float(x['logp']))
        probs[k].append(p if int(x['act']) else 1-p)
        if int(x['act']) and x['bp'] in ['pioneer_squad_mp','combat_engineer_squad_mp']:
            end=[float(r['t']) for r in reads if r['id']==x['id'] and int(r['status']) in (2,3,5)]
            if end: eng[k]+=max(0,end[-1]-float(x['t']))
        if k=='evade':
            t=float(x['t'])
            sid=x['sid']
            key=(sid,x['riskId'])
            evade[x['reason']]+=1
            evade['atCap']+=int(x['capturing'])
            evade['same30']+=t-prev.get(key,-100)<30
            evade['any15']+=t-prev.get(sid,-100)<15
            evade['noHit']+=x['hit']=='0'
            evade['smgAbove15']+=x['reason']=='smg' and float(x['d0'])>15
            prev[key]=prev[sid]=t
    avoid=matches('V2_AVOID ')
    contact=[x for x in matches('V2_CONTACT ') if x['op']=='ATK']
    buildings=matches('BUILD_DONE ')
    work=matches('BUILD_SENT ')
    for x in buildings:
        ts=[float(v['t']) for v in work if v['tier']==x['tier'] and float(v['t'])<float(x['t'])]
        if ts:x['elapsed']=round(float(x['t'])-ts[-1],2)
    def pay(k):
        return [dict(t=float(t),k=int(i),detail=tail) for t,i,tail in re.findall(r'CM ([\d.]+) '+k+r' k=(\d+) (.*)',s)]
    t3=next((float(x['t']) for x in buildings if x['tier']=='3'),9999)
    ost=matches('GYM_OST_END ')
    cpu=[x for x in matches('LOCK3472 pid=') if x['pid']!=re.search('P5_BOUND own=(\\d+)',s)[1]]
    return dict(key=g['key'],map=g['map'],file=str(log.relative_to(RUNS)),hash=sha(log),
        digest=g['digest'],policy=g['sha'],result={k:g[k] for k in ['delta','vp','win','seconds','medium','capture','t3','t4','units']},
        steps=steps,capByKind=counter('P5_CAPTURE ','kind'),capByTime=[sum(int(x['frame'])<=f for x in caps) for f in (200,400,600,800)],
        ownUnits=counter('UNIT_SEEN ','bp'),orders=counter('P5_SENT ','op'),price=matches('PROD_SENT '),
        ownTech=buildings,build=work,phase=matches('PHASE_SENT '),pressure=ost,first=matches('GYM_FIRST_MT '),
        loss=steps[max(steps)][-1],engWindow=dict(eng),service=g['combat']['full_release'],capDenied=g['combat']['cap_denied'],
        enemyEconomy30=cpu,cpuPeakPop=max([float(x['pop']) for x in cpu],default=None),
        executed=counter(' EXECUTED ','bp'),save=pay('SAVE'),paid=pay('PURCHASE'),
        actions=g['actions'],avoid=counter('V2_AVOID ','reason'),earlyAvoid=sum(float(x['t'])<600 for x in avoid),
        earlyAtk=sum(float(x['at'])<600 and int(x['cap']) for x in contact),contactCap=sum(int(x['cap']) for x in contact),
        engAtk=sum(x['bp']=='pioneer_squad_mp' for x in contact),farAtk=sum(float(x['d'])>24 for x in contact),
        beforeT3=Counter(ACTIONS[int(x['act'])-1] for x in picks if int(x['act']) and float(x['t'])<t3),
        evade=evade,probability={k:[min(v),mean(v),max(v)] for k,v in probs.items()})

def throughput(root,batches):
    times=[]
    failed=[]
    for batch in batches:
        folder=root/('round_%04d'%batch['round'])
        for g in batch['games']:
            for a in g['attempts']: failed.append(a)
            if g.get('error'):continue
            f=folder/g['key']/str(len(g['attempts']))/'native.log'
            s=f.read_text('utf8')
            def first(tag):
                return int(re.search(r'\[(\d+)\] '+tag,s)[1])/1000
            begin=first('GYM_STEP #1 ')
            wall=first('GYM_EP_END')-begin
            t100=first('GYM_STEP #100 ')-begin if 'GYM_STEP #100 ' in s else None
            times.append(dict(key=g['key'],wall=g['seconds_wall'],game=g['seconds'],sim=wall,
                          setup=begin-first('local battle offline'),overhead=g['seconds_wall']-wall,
                          ms=1000*wall/g['seconds'],first150=t100,log=len(s),eva=g['actions']['evade']['opportunities'],
                          atk=g['actions']['contact']['opportunities'],host=g['host'],opp=g['opponent']))
    def avg(k):return mean(x[k] for x in times if x[k]!=None)
    clean=[b for b in batches if all(not g['attempts'] and len(g['isolation'].get('peers',[]))==4 for g in b['games'])]
    def slow(b,k):
        return sum(max(g[k] for g in b['games'][j:j+4]) for j in range(0,20,4))
    return dict(averages={k:avg(k) for k in ['wall','game','sim','setup','overhead','first150','ms','log','eva','atk']},
        rounds=len(batches),roundSec=mean(x['seconds'] for x in batches),ppo=mean(x['seconds']-x['rollout_seconds'] for x in batches),
        clean4=len(clean),cleanSec=mean(x['seconds'] for x in clean) if clean else None,
        slowGame=mean(slow(b,'seconds') for b in clean) if clean else None,
        slowWall=mean(slow(b,'seconds_wall') for b in clean) if clean else None,
        failed=failed,rows=times)

def compare(root):
    report=load(root/'evaluation/report.json')
    batches=[load(p) for p in sorted(root.glob('round_*/complete.json'))]
    data=[g for x in batches for g in x['games'] if not g.get('error')]
    val=report['games']
    scores={h+'-'+opp:describe([g for g in data if g['host']==h and g['opponent']==opp])
        for h,opp in sorted(set((g['host'],g['opponent']) for g in data))}
    for key,v in scores.items():print(key,*[v[k] for k in ('wins','n','dvp','seconds','medium','capture','t4')])
    timing=throughput(root,batches)
    print({k:v for k,v in timing.items() if k not in ['rows','failed']})
    rows={g['key']:analyse(root/'evaluation',g) for g in val}
    for role in ['base','candidate']:
        for h in HOSTS:
            subset=[g for g in val if g['role']==role and g['host']==h]
            s=describe(subset)
            print(role,h,s['wins'],s['dvp'],{k:v[:2]+v[3:4] for k,v in s['actions'].items() if v[0]})
            rec=[rows[g['key']] for g in subset]
            print('evade',sum((Counter(x['evade']) for x in rec),Counter()))
            if h=='german' and role=='base':
                for x in rec:
                    print(x['key'],x['capByTime'],x['steps'][400][1:7],x['orders'].get('RET',0),x['earlyAtk'],x['earlyAvoid'],x['avoid'],x['beforeT3'])
    changes=[dict(n=b['round'],t=b['updates'].get('soviet',{}).get('tactics',{})) for b in batches]
    return dict(timing=timing,rows=rows,scores=scores,training=changes)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    result={name:compare(RUNS/name) for name in HIST}
    a,b=[x['rows'] for x in result.values()]
    require(all(a[k]['digest']==b[k]['digest'] for k in a),'not paired')
    save(OUT/'history.json',result)
