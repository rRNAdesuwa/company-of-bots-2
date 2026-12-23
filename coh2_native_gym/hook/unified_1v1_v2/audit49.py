"""Reconstruct German match timelines from the 49 complete HF3 batches, excluding interrupted R50."""
from collections import Counter
from statistics import mean
import re
from archive_eval import ORIGIN
from episodes import load,save,log_counts
from policy import BUILD, require,sha

OUT=BUILD/'hotfix3/49r'
def match(folder,g):
    base=folder/g['key']
    require(load(base/'verified.json')==g and g['explore'] and not g['prefix'],'row')
    src=base/str(len(g['attempts']))/'native.log'
    s=src.read_text('utf8')
    require(log_counts(s)==g['actions'] and g['capture']==s.count('P5_CAPTURE ') and
            'GYM_POLICY explore=1' in s and 'human=true ai=false enabled=false actualDiff=0' in s and
            'race='+g['opponent']+' human=false ai=true enabled=true actualDiff=3' in s,'bad log')
    d={k:g[k] for k in ('key','map','opponent','win','delta','medium','t3','t4','seconds','capture','cmd_fail','units')}
    d.update(log=src.relative_to(ORIGIN).as_posix(),hash=sha(src),round=int(g['key'][1:5]))
    for row in re.findall(r'GYM_STEP #(\d+) t=[\d.]+ mp=(\d+) fu=(\d+) fr=([\d.]+) pop=(\d+)/\d+ pts=\d+\(own=(\d+) vp=(\d+)/\d+\) own=(\d+) en=(\d+).*? K/L=(\d+)/(\d+)',s):
        i=int(row[0])
        if i in range(100,901,100):
            d.update({k+str(i):float(v) for k,v in zip('mp fu fr pop own vp squads en kills lost'.split(),row[1:])})
    home=re.search(r'GYM_OST_END lastHP=(\d+) mask=\S+ L=(\d+) within60=(\d+) veh60=(\d+) noGuard=(\d+)',s)
    d.update(zip('hq loss inside veh undef'.split(),map(int,home.groups())))
    for k,pat in dict(breach=r'GYM_OST_HOME t=([\d.]+).*? veh60=[1-9]',hit=r'GYM_OST_HOME t=([\d.]+).*? hit=1',
                      t2time=r'BUILD_DONE t=([\d.]+) tier=2',t3time=r'BUILD_DONE t=([\d.]+) tier=3',
                      t4time=r'BUILD_DONE t=([\d.]+) tier=4',mt=r'GYM_FIRST_MT .* seen=([\d.]+)',
                      phase2=r'PHASE_SENT t=([\d.]+) tier=3').items():
        m=re.search(pat,s)
        if m and float(m[1])>0:d[k]=float(m[1])
    units=re.findall(r'UNIT_SEEN t=([\d.]+) sid=(\d+) bp=(\S+)',s)
    d['composition']=dict(Counter(bp for t,i,bp in units))
    for name,pref in dict(pak='pak40_',mg='mg42_',pg='panzer_grenadier',p4='panzer_iv_squad',cmd='panzer_iv_command',gren3='grenadier_',stug='stug_').items():
        tt=[float(t) for t,i,bp in units if bp.startswith(pref)]
        idx=2 if name=='gren3' else 0
        if len(tt)>idx:d[name]=tt[idx]
    levels=[(float(t),int(z)) for t,z in re.findall(r'V2_VP t=([\d.]+) point=\d+ level=(\d+)',s)]
    vetoes=[(float(t),op,reason) for t,op,reason in re.findall(
        r'V2_AVOID t=([\d.]+) sid=\d+ helper=\d+ op=(\w+) reason=(\w+)',s)]
    for x in (300,600,900):
        d['caps'+str(x)]=sum(int(n)<=x/1.5 for n in re.findall(r'P5_CAPTURE frame=(\d+)',s))
        d['close'+str(x)]=sum(float(t)<=x for t in re.findall(r'V2_CONTACT .*? at=([\d.]+) ',s))
        d['avoid'+str(x)]=sum(float(t)<=x for t in re.findall(r'V2_AVOID t=([\d.]+)',s))
        d['peakRisk'+str(x)]=max((z for t,z in levels if t<=x),default=0)
        d['avoidReason'+str(x)]=dict(Counter(reason for t,op,reason in vetoes if t<=x))
        require(sum(d['avoidReason'+str(x)].values())==d['avoid'+str(x)],'route reasons')
    d['unlocks']={k:float(t) for t,k in re.findall(r'CM ([\d.]+) RESEARCH .*?key=(\S+)',s)}
    d['casts']=dict(Counter(re.findall(r' EXECUTED .*?bp=(\S+)',s)))
    d['equips']=[[round(float(t),3),op,int(cost)] for t,op,cost in re.findall(r'CM ([\d.]+) EQUIP_WAIT op=(\w+) actor=\d+ paid=(\d+)',s)]
    d['seen']=dict(Counter(re.findall(r'\bbp=([^\s]*(?:guard|120|t_34|t34|shock|conscript|penal|maxim|t_70|su_)[^\s]*)',s)))
    d['defers']=[[float(t),i,k] for t,i,k in re.findall(r'V2_SERIALIZE t=([\d.]+) sid=(\d+) helper=\d+ op=(\w+)',s)]
    d['paid']=[[float(t),int(k),float(mu)] for t,k,mu in re.findall(r'CM ([\d.]+) PURCHASE k=(\d+).*? mu=([\d.]+)',s)]
    d['snare']=[[float(t),i,k] for t,k,i in re.findall(r'CM ([\d.]+) NATIVE_(WAIT|DEBIT) op=SNARE sid=(\d+)',s)]
    d['firstarmor']=min([float(t) for t in re.findall(r'TTC2_PICK .*? t=([\d.]+).*? reason=armor',s)]+[d.get('breach',1e5)])
    d['atup']=next((t for t,k,c in d['equips'] if k=='SQUPG' and c==100),None)
    d['lmg']=next((t for t,k,c in d['equips'] if k=='SQUPG' and c==60),None)
    d['medic']=next((t for t,k,c in d['equips'] if k=='HQUPG'),None)
    d['opps']={k:[a[j] for j in ('opportunities','chosen','effective')] for k,a in g['actions'].items()}
    d['reasons']=dict(Counter(re.findall(r'TTC2_PICK .*? reason=(\w+)',s)))
    d['enemyPop']={str(int(float(t))):float(p) for t,p in re.findall(r'CM ([\d.]+) LOCK3472 .*? pop=([\d.]+)',s) if float(t)<=903}
    d['repair_full']=len(g['combat']['full_release'])
    d['died']=int(d['hq']==0)
    d['vsEarly']=int(d.get('breach',1e5)<600)
    d['beforePak']=int(d.get('breach',1e5)<d.get('pak',1e5))
    d['earlyAT']=int(d.get('pak',1e5)<=600)
    d['hasMT']=int(d['medium']>0)
    d['earlyMT']=int(d.get('mt',1e5)<900)
    d['low600']=int(d.get('fr400',0)<13)
    d['noVP600']=int(d.get('vp400',0)==0)
    d['pressure']=int(d['veh']>0)
    d['exposed']=int(d['undef']>0)
    d['long']=int(d['undef']>=40)
    d['paidSnare']=sum(k=='DEBIT' for t,i,k in d['snare'])
    d['lostSnare']=sum(k=='SNARE' for t,i,k in d['defers'])
    d['lostEarly']=sum(k=='SNARE' and t<=900 for t,i,k in d['defers'])
    # Record the equipment exclusion window in log order, including an
    # upgrade started on the same tick as a deferred second command.
    active=None
    blocks=Counter()
    for event,op in re.findall(r'(EQUIP_WAIT|EQUIP_RELEASE|V2_SERIALIZE)(?: t=[\d.]+ sid=\d+ helper=0)? op=(\w+)',s):
        if event=='EQUIP_WAIT':active=op
        elif event=='EQUIP_RELEASE':active=None
        elif op=='SNARE':blocks[active or 'other']+=1
    require(sum(blocks.values())==d['lostSnare'],'ledger attribution')
    d['snareWindow']=dict(blocks)
    nearby=[(float(t),int(v),int(guard)) for t,hp,v,guard in re.findall(
        r'GYM_OST_HOME t=([\d.]+) hp=(\d+).*?veh60=(\d+).*? guard=(\d+)',s) if int(hp)>0 and int(v)>0]
    d['uncovered900']=int(any(t<900 and not guard for t,v,guard in nearby))
    d['beforeMedium']=int(any(t<d.get('mt',1e6) for t,v,guard in nearby))
    d['preHit']=int(any(t<d.get('hit',1e6) and not guard for t,v,guard in nearby))
    d['double900']=int(any(t<=900 and v>=2 for t,v,guard in nearby))
    d['wireUnknown']=int(re.search(r'P5_END .*unknown=(\d+)',s)[1])
    return d

def read():
    OUT.mkdir(exist_ok=True)
    rows=[]
    for p in sorted(ORIGIN.glob('round_*/complete.json')):
        batch=load(p)
        require(batch['accepted'] and len(batch['games'])==20,'batch')
        for g in batch['games']:
            if g['host']=='german':
                rows.append(match(p.parent,g))
    require(len(rows)==490,'incomplete history')
    save(OUT/'german.json',rows)
    return rows

def compare(rows):
    for label,group in [('soviet',[x for x in rows if x['opponent']=='soviet']),
                        ('west',[x for x in rows if x['opponent']!='soviet'])]:
        print(label,len(group))
        for fields in ['win delta seconds t3 t4 medium hasMT capture cmd_fail hq loss inside veh undef died',
          'mg pg gren3 t2time phase2 t3time t4time pak lmg medic atup mt p4 cmd breach hit',
          'vsEarly beforePak earlyAT earlyMT low600 noVP600 pressure exposed long paidSnare lostSnare lostEarly',
          'caps300 caps600 caps900 close300 close600 close900 avoid300 avoid600 avoid900']+[' '.join(k+str(i) for k in 'fr pop own vp squads en kills lost'.split()) for i in (100,200,300,400,500,600,800)]:
            for k in fields.split():
                values=[x[k] for x in group if x.get(k)!=None]
                if values:print(k,round(mean(values),2),('('+str(len(values))+')') if len(values)!=len(group) else '',end=' ')
            print()
        for k in ['casts','seen','composition','reasons']:
            print(k,sum((Counter(x[k]) for x in group),Counter()).most_common(20))
        print('defers',Counter(k for x in group for t,i,k in x['defers']))
        print('early paid',Counter(k for x in group for t,k,mu in x['paid'] if t<600))
        print('pre mt',Counter(k for x in group for t,k,mu in x['paid'] if t+.1<x.get('mt',1e5)))
        print('snare veto',sum((Counter(x['snareWindow']) for x in group),Counter()))
        for t in ('300','600','900'):
            print('point risk',t,Counter(x['peakRisk'+t] for x in group),
                  sum((Counter(x['avoidReason'+t]) for x in group),Counter()))
        for field in ['beforePak','long','preHit','uncovered900','beforeMedium','double900','died']:
            cases=[x for x in group if x[field]]
            print(field,len(cases),sum(x['win'] for x in cases),mean(x['delta'] for x in cases))
        print('tech',Counter(k for x in group for k in x['unlocks']))

def review(folder,baseline):
    """Match the four German rechecks by digest and parent, not by terminal VP."""
    origin=load(baseline/'games.json')
    def detail(root,g):
        p=root/g['key']/str(len(g['attempts']))/'native.log'
        s=p.read_text('utf8')
        require(load(p.parent.parent/'verified.json')==g and not g['explore'] and g['host']=='german','verification')
        visible=[(float(t),sid,bp) for t,sid,bp in re.findall(r'V2_VISIBLE t=([\d.]+) sid=(\d+) bp=(\S+)',s)]
        require(len({sid for t,sid,bp in visible})==len(visible),'duplicate first sight')
        released=[(float(t),i) for t,i in re.findall(r'V2_FAUST_RELEASE t=([\d.]+) sid=(\d+)',s)]
        paid=[(float(t),i,float(v)) for t,i,v in re.findall(r'CM ([\d.]+) NATIVE_DEBIT op=SNARE sid=(\d+) measured=([\d.]+)',s)]
        holds=[(float(t),op) for t,op in re.findall(r'(?:GYM|V2)_FAUST_HOLD t=([\d.]+) .*?op=(\w+)',s)]
        levels=[(float(t),int(z)) for t,z in re.findall(r'V2_VP t=([\d.]+) point=\d+ level=(\d+)',s)]
        out={k:g[k] for k in ('key','map','opponent','delta','win','medium','capture','t3','t4','cmd_ok','cmd_fail','attempts')}
        out.update(log=sha(p),home=re.search(r'GYM_OST_END [^\n]+',s)[0],
                   sight=Counter(bp for t,i,bp in visible),by600=Counter(bp for t,i,bp in visible if t<=600),
                   snare_wait=s.count('NATIVE_WAIT op=SNARE '),snare_blocked=len(re.findall(r'V2_SERIALIZE .*?op=SNARE',s)),
                   snare_paid=len(paid),released=released,hold=Counter(op for t,op in holds),
                   recovered_debit=[r for r in paid if any(r[1]==i and 0<r[0]-t<21 for t,i in released)],
                   paidAfterHold=[r for r in paid if any(0<r[0]-t<21 for t,op in holds)],
                   vp600=Counter(z for t,z in levels if t<=600),vpLevels=Counter(z for t,z in levels))
        return out
    pairs=[]
    controls=[]
    for g in load(folder/'games.json'):
        if g['opponent'] in ('aef','british'):
            controls.append(detail(folder,g))
            continue
        parent,=[q for q in origin if g['sha']==q['sha'] and g['digest']==q['digest']]
        pairs.append(dict(map=g['map'],digest=g['digest'],before=detail(baseline,parent),after=detail(folder,g)))
    require(len(pairs)==4,'recheck length')
    save(folder/'comparison.json',pairs)
    if controls:
        save(folder/'point_controls.json',controls)
    return pairs,controls

if __name__=='__main__':
    compare(read())
