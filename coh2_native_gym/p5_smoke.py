"""Reproduce the six acceptance cases. Discard all learning state at exit."""
import argparse
import json
import tempfile
from pathlib import Path
import uuid
import psutil
from p5_roster import ROOT, need, sample
from p5_train import Pool, exclusive, champion, save, ppo

# The three team seeds are deterministic coverage cases, not a random win-rate sample.
CASES = (
    ('okw3','soviet',1,'west_german','arnhem_checkpoint',51),
    ('usf','german',1,'aef','arnhem_checkpoint',52),
    ('ukf','german',1,'british','arnhem_checkpoint',53),
    ('two','soviet',2,None,'across_the_rhine_2v2',0),
    ('three','german',3,None,'across_the_rhine_3v3',381),
    ('four','soviet',4,None,'redball_express',482),
)


def cases():
    return [sample(tag,host,n,seed,opponent=opp,map_id=map_id) for tag,host,n,opp,map_id,seed in CASES]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',action='store_true')
    ap.add_argument('--workers',type=int,default=1)
    ap.set_defaults(soft_timeout=None,hard_timeout=None)
    args=ap.parse_args()
    if args.plan:
        print(json.dumps(cases(),indent=2))
        return
    need(args.workers>0,'worker count')
    with exclusive(),tempfile.TemporaryDirectory(prefix='.gym_pool_p5_',dir=ROOT) as temp:
        need(not any((p.info['name'] or '').lower() in ('coh2battle.exe','reliccoh2.exe')
                     for p in psutil.process_iter(['name'])),'game already running')
        log=ROOT/'multi_faction_team_audit'/'phase5a'/('rerun_'+uuid.uuid4().hex)
        log.mkdir(parents=True)
        print(log,flush=True)
        pool=Pool(args,Path(temp),log)
        entries=[(d,champion(d['host']),'train') for d in cases()]
        soviet=[]
        for r,file in pool.run(entries):
            need(r['production_matches']>0 and r['capture_events']>0 and not r['P5_WIRE']['reduced'],
                 'unconfirmed production or capture, or candidate reduction')
            if r['roster']['active_per_team']==4:
                b=r['binding']
                need(any(pid<b['own'][0] and b['identities'][str(pid)][1]=='soviet' for pid in b['ally']),
                     'missing same-faction stress case')
            if r['roster']['host']=='soviet':
                soviet.append((r,file))
            else:
                file.unlink()
        s=champion('soviet')
        audit=ppo.update(Path(temp)/'discard','soviet',s.model,s.sha,None,soviet,[0,0,1,0],.0001,1,smoke=True)
        need(audit['steps']==[0,0,1,0,0] and audit['frozen']==96472,'unexpected update')
        for host in ('soviet','german'):
            champion(host)
        save(log/'ppo.json',audit)


if __name__=='__main__':
    main()

