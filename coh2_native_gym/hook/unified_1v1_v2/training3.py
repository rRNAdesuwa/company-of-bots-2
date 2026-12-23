"""Map-matched economic and timing evidence. Compute only on admitted games."""
from collections import Counter
from diagnose3 import HIST,OUT,load,save,mean,RUNS,re

def early(root):
    # Falsification check. Compare initial simulation in the absence of the
    # three logged high-frequency events, before large armies dominate.
    data=[]
    for path in sorted(root.glob('round_*/complete.json')):
        for g in load(path)['games']:
            if g.get('error') or g['attempts'] or len(g['isolation'].get('peers',[]))!=4:continue
            s=(path.parent/g['key']/'0/native.log').read_text('utf8')
            end=re.search(r'\[(\d+)\] GYM_STEP #100 ',s)
            if not end:continue
            e=s[:end.start()]
            picks=len(re.findall(r'TTC2_PICK .*? mask=(?:5|8388609) ',e))
            t=(int(end[1])-int(re.search(r'\[(\d+)\] GYM_STEP #1 ',e)[1]))*.001
            data.append(dict(key=g['key'],m=g['map'],h=g['host'],o=g['opponent'],
                        c=picks,cap=e.count('V2_AVOID'),t=t))
    sub=[x['t'] for x in data if x['c']==0 and x['cap']==0]
    print(root.name,len(data),len(sub),mean(sub))
    save(OUT/('early_'+root.name+'.json'),data)

def for_run(root):
    rows=[]
    clocks=[]
    for file in sorted(root.glob('round_*/complete.json')):
        batch=load(file)
        valid=[x for x in batch['games'] if not x.get('error')]
        for g in valid:
            if g['host']!='german' or g['opponent']!='soviet':continue
            log=file.parent/g['key']/str(len(g['attempts']))/'native.log'
            s=log.read_text('utf8')
            def at(pattern,default=1e6):
                m=re.search(pattern,s)
                return float(m[1]) if m and float(m[1])>0 else default
            mt=at(r'GYM_FIRST_MT .* seen=([\d.]+)')
            ready=at(r'GYM_FIRST_MT .* fuelReady=(\d+)',0)>0
            t3=at(r'BUILD_DONE t=([\d.]+) tier=3')
            t4=at(r'BUILD_DONE t=([\d.]+) tier=4')
            site=[float(t) for t in re.findall(r'CM ([\d.]+) PURCHASE k=14 ',s)]
            hold=[float(t) for t in re.findall(r'CM ([\d.]+) SAVE k=14 ',s)]
            contacts=re.findall(r'V2_CONTACT .*? at=([\d.]+) .*? cap=1 .*?op=ATK ',s)
            sand=re.findall(r'TTC2_PICK side=german t=([\d.]+) .*?act=4 ',s)
            avoid=re.findall(r'V2_AVOID t=([\d.]+)',s)
            fr=at(r'GYM_STEP #400 .*? fr=([\d.]+)',-1)
            own=at(r'GYM_STEP #400 .*? pts=\d+\(own=(\d+)',-1)
            frames=re.findall(r'P5_CAPTURE frame=(\d+)',s)
            fuel=[int(x) for x in re.findall(r'P5_CAPTURE frame=(\d+) .*? kind=1\b',s)]
            pressure=re.search(r'GYM_OST_END lastHP=(\d+) mask=\S+ L=(\d+) within60=\d+ veh60=(\d+) noGuard=(\d+)',s)
            dead,loss,veh,empty=map(int,pressure.groups())
            rows.append(dict(id=g['key'],map=g['map'],seconds=g['seconds'],dvp=g['delta'],wins=g['win'],
                caps=g['capture'],cap600=sum(int(x)<=400 for x in frames),fuel600=sum(x<=400 for x in fuel),
                fr600=fr,own600=own,lost=loss,hq_lost=dead==0,armor_frames=veh,empty_frames=empty,
                t3=g['t3'],t4=g['t4'],mt=g['medium'],fuel_short=g['medium']==0 and not ready,
                sand_before_t3=sum(float(t)<t3 for t in sand),avoid600=sum(float(t)<600 for t in avoid),
                contact600=sum(float(t)<600 for t in contacts),bids=len(hold),
                bid_before_mt=any(t<mt for t in hold),paid=len(site),paid_before_mt=any(t<mt for t in site),
                paid_before_t4=any(t<t4 for t in site),built=g['actions']['lefh']['effective'],
                repair_toggles=len(re.findall(r' EXECUTED caster=\S+ bp=vehicle_crew_repair_toggle_mp',s))))
        # Clean 4-way closed waves, decompose the actual critical path.
        if len(valid)!=20 or any(x['attempts'] or len(x['isolation'].get('peers',[]))!=4 for x in valid):
            continue
        clock=Counter()
        for i in range(0,20,4):
            g=max(valid[i:i+4],key=lambda r:r['seconds_wall'])
            log=file.parent/g['key']/'0/native.log'
            s=log.read_text('utf8')
            def t(label):return int(re.search(r'\[(\d+)\] '+label,s)[1])/1000
            setup=t('GYM_STEP #1 ')-t('local battle offline')
            sim=t('GYM_EP_END')-t('GYM_STEP #1 ')
            clock.update(dict(boot=setup,sim=sim,other=g['seconds_wall']-setup-sim,simSec=g['seconds']))
        clock.update(dict(roundSec=batch['seconds'],ppo=batch['seconds']-batch['rollout_seconds'],
            gaps=batch['rollout_seconds']-clock['boot']-clock['sim']-clock['other']))
        clocks.append(clock)
    def table(group):
        return dict(n=len(group),**{k:round(sum(x[k] for x in group),3) for k in rows[0] if k not in ('map','id')})
    return dict(rows=rows,total=table(rows),byMap={m:table([x for x in rows if x['map']==m]) for m in sorted(set(r['map'] for r in rows))},
                clock={k:mean(x[k] for x in clocks) for k in clocks[0]} if clocks else {})
if __name__=='__main__':
    for name in HIST:early(RUNS/name)
    all_runs={name:for_run(RUNS/name) for name in HIST}
    for key,s in all_runs.items():
        print(key,s['total'],s['clock'])
        print([(k,v['wins'],v['n'],round(v['dvp']/v['n']),round(v['fr600']/v['n'],1),v['hq_lost']) for k,v in s['byMap'].items()])
    save(OUT/'matched.json',all_runs)
