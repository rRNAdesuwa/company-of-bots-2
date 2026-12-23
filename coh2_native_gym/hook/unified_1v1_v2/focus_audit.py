"""Read-only extraction from retained match evidence, never from a discarded attempt."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import re
import shutil
import sys

import run   # install the private roster/reader path
from episodes import load, save, log_counts
from policy import ROOT, BUILD, RUNS, PARENTS, SOURCES, HOSTS, ACTIONS, sha, require
from guard import verify
from safety import no_games

OUT = BUILD/'focus'
HISTORY = RUNS/'20261221_032231_74640'
ARCHIVES = ROOT/'checkpoints_unified_1v1_v2'
POINTS = (300,600,900,1200)
WEST = ('aef','british')


def fingerprint(label):
    status = dict(processes=no_games(),guard=verify()[0],files={},archives={},artifacts={})
    for root in sorted(ARCHIVES.glob('archive_*')):
        data = load(root/'MANIFEST.json')
        files = {p.relative_to(root).as_posix():[sha(p),p.stat().st_mtime_ns]
                 for p in root.rglob('*') if p.is_file()}
        for entry in data['entries']:
            for ext, f in entry['files'].items():
                name = f"{entry['host']}/{entry['round']}/{entry['host']}.{ext}"
                require(files[name][0]==f['sha256'],name)
        status['archives'][root.name] = files
    for h,(folder,gen,digest) in zip(HOSTS,SOURCES):
        path = PARENTS/folder/(h+'.bin')
        require(sha(path)==digest,'frozen parent')
        status['files'][str(path)] = [digest,path.stat().st_mtime_ns]
    for root in (BUILD, BUILD.parent/'realtime_unified_1v1_v2', Path(__file__).resolve().parent):
        status['artifacts'][root.name+('/build' if root.parent==BUILD.parent else '/source')] = {
            str(p):sha(p) if p.is_file() else None for pattern in ('*.rec','*.traj','*.partial','.gym_pool*')
            for p in root.rglob(pattern)}
    status['free'] = shutil.disk_usage(ROOT).free
    if label=='after':
        old = load(OUT/'before.json')
        for k in ('files','archives','guard','artifacts'):
            require(status[k]==old[k], 'changed '+k)
    save(OUT/(label+'.json'),status)
    print(label,status['guard'],status['processes'],status['free'],[len(v) for v in status['archives'].values()],
          status['artifacts'])


def facts(folder,g):
    path = folder/g['key']
    require(not g.get('error') and load(path/'verified.json')==g,'not verified')
    d = {k:g[k] for k in ('key','host','opponent','map','win','vp','delta','medium','capture','seconds',
                           'cmd_fail','cmd_ok','role','version','actions','gen','sha','explore','attempts','rec')}
    log = path/str(len(g['attempts']))/'native.log'
    s = log.read_text('utf8')
    require(log_counts(s)==g['actions'] and g['capture']==s.count('P5_CAPTURE ') and not g['prefix']
            and f"GYM_POLICY explore={int(g['explore'])}" in s and
            'race=german human=true ai=false enabled=false actualDiff=0' in s and
            'race='+g['opponent']+' human=false ai=true enabled=true actualDiff=3' in s,'log provenance')
    d.update(log=log.relative_to(folder.parent).as_posix(),hash=sha(log))
    d['stages']={}
    frames = re.findall(r'GYM_STEP #(\d+) t=([\d.]+) mp=(\d+) fu=(\d+) fr=([\d.]+) pop=(\d+)/\d+ pts=\d+\(own=(\d+) vp=(\d+)/\d+\) own=(\d+) en=(\d+).*? K/L=(\d+)/(\d+)',s)
    totals = {i:(float(a),float(b)) for i,a,b in re.findall(r'GYM_SCORE #(\d+) vp=([\d.]+)/([\d.]+)',s)}
    for row in frames:
        if int(row[0])%200==0:
            t=int(row[0])*3//2
            d['stages'][str(t)]=dict(zip('time mp fuel fr pop owned vps squads enemy kills lost'.split(),map(float,row[1:])))
            if row[0] in totals:
                d['stages'][str(t)]['score']=totals[row[0]]
    d['captures']=[int(x) for x in re.findall(r'P5_CAPTURE frame=(\d+)',s)]
    units = re.findall(r'UNIT_SEEN t=([\d.]+) sid=(\d+) bp=(\S+)',s)
    d['units']=dict(Counter(bp for _,_,bp in units))
    for key,name in dict(pak='pak40_',mg='mg42_',gren='grenadier_',pg='panzer_grenadier_',p4='panzer_iv_squad',
                         cmd='panzer_iv_command',mt='panzer_iv_',stug='stug_').items():
        d[key]=[float(t) for t,_,bp in units if bp.startswith(name)]
    for tier in (2,3,4):
        d['t'+str(tier)]=[float(t) for t in re.findall(r'BUILD_DONE t=([\d.]+) tier='+str(tier)+' ',s)]
    home = re.search(r'GYM_OST_END lastHP=(\d+) mask=\S+ L=(\d+) within60=(\d+) veh60=(\d+) noGuard=(\d+)',s)
    d.update(zip('hq loss inside veh undef'.split(),map(int,home.groups())))
    seen = re.findall(r'V2_VISIBLE t=([\d.]+) sid=(\d+) bp=(\S+)',s)
    d['visible']=dict(Counter(bp for _,_,bp in seen))
    for k,part in dict(guards='guards_troops',mortar='120',t85='t_34_85').items():
        d[k]=[float(t) for t,_,bp in seen if part in bp]
    obs = [tuple(map(float,row)) for row in re.findall(
        r'GYM_OST_HOME t=([\d.]+) hp=(\d+).*?veh60=(\d+).*? hit=(\d+).*? guard=(\d+).*? setup=(\d+)',s)]
    d['home'] = obs
    for key,which in dict(breach=lambda v,h,g,z:v,hit=lambda v,h,g,z:h,
            exposed=lambda v,h,g,z:v and not g,setup=lambda v,h,g,z:v and z).items():
        d[key]=next((t for t,hp,*rest in obs if hp and which(*rest)),None)
    d['first']=dict((key,float(value)) for key,value in re.findall(r'(\w+)=([\d.]+)',re.search('GYM_FIRST_MT .*',s)[0]))
    d['snare']=[float(t) for t in re.findall(r'CM ([\d.]+) NATIVE_DEBIT op=SNARE',s)]
    d['defer']=dict(Counter(re.findall(r'V2_SERIALIZE .*? op=(\w+)',s)))
    d['routes']=[float(t) for t in re.findall(r'V2_AVOID t=([\d.]+)',s)]
    d['faust_hold']=s.count('V2_FAUST_HOLD ')
    probs=defaultdict(list)
    for act,mask,lp in re.findall(r'TTC2_PICK .*? act=(\d+) .*?mask=(\d+) .*?logp=(-?[\d.]+)',s):
        key = ACTIONS[int(mask).bit_length()-2]
        p=math.exp(float(lp))
        probs[key].append(p if int(act) else 1-p)
    d['prob']={k:[len(v),sum(v),max(v)] for k,v in probs.items()}
    require(all(len(probs[k])==a['opportunities'] for k,a in g['actions'].items()),'picks')
    return d


def repair_intervals(s):
    last={}
    matches=re.findall(r'CM ([\d.]+) EXECUTED caster=s(\d+) bp=german_vehicle_emergency_repair_ability_mp',s)
    for i,(t,sid) in enumerate(matches):
        if sid in last:
            yield dict(sid=sid,t=float(t),interval=float(t)-last[sid],
                       fault=i==len(matches)-1 and 'repair debit not confirmed' in s)
        last[sid]=float(t)


def extract(root):
    rows,curve,repairs=[],[],[]
    for src in [*sorted(root.glob('round_*/complete.json')),root/'evaluation/report.json']:
        batch=load(src)
        if 'round' in batch:
            require(batch['accepted'],'rejected batch')
            u=batch['updates']['german']
            curve.append(dict(round=batch['round'],**u))
        for g in batch['games']:
            if g['host']!='german':
                continue
            for i in range(len(g['attempts'])+int(not g.get('error'))):
                p=src.parent/g['key']/str(i)/'native.log'
                if p.exists():
                    repairs.extend(dict(key=g['key'],opponent=g['opponent'],attempt=i,**q)
                                   for q in repair_intervals(p.read_text('utf8')))
            if not g.get('error'):
                rows.append(facts(src.parent,g))
    target = [d for d in rows if d['role']=='train' and d['opponent']=='soviet']
    if root==HISTORY:
        require([x['round'] for x in curve]==list(range(50,119)) and len(target)==552 and
                sum(d['win'] for d in target)==184,'coverage')
    print(root.name,len(rows),len(target),sum(d['win'] for d in target),sum(d['delta'] for d in target),
          'mt mismatches',sum(d['medium']!=len(d['mt']) for d in rows),
          'repairs',Counter((min(t['interval'],66),t['fault']) for t in repairs))
    save(OUT/(root.name+'.json'),dict(rows=rows,updates=curve,repairs=repairs))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        if name in ('before','after'):
            fingerprint(name)
        else:
            extract(HISTORY if name=='history' else RUNS/name)
