"""Read a completed Hotfix 3 regression. Separate validity from the user's score gate."""
from pathlib import Path
import argparse
from statistics import mean
from policy import BUILD,RUNS,ACTIONS,DLL,PPO,sha,require
import run,safety
from episodes import load,save
from validate3 import snapshot

OUT=BUILD/'hotfix3'
RT=BUILD.parent/'realtime_unified_1v1_v2'
PREVIOUS=RT/'demos/20261219_173751_155342_soviet_vs_german/20261219_173753_soviet_interrupted_VP499-476.rec'
PREVIOUS_SHA='5f65d6c703f7bcfb727576a7397aae8f91b15e951fa57751151a8a375fa95dd9'

def final_state():
    idle=safety.no_games()
    directories=[p for folder in [BUILD,RT] for p in folder.glob('.gym_pool*')]
    require(not directories,'worker scratch present')
    paths=[p for folder in [Path(__file__).resolve().parent,BUILD,RT]
           for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.rec','.traj','.partial')]
    protected=run.verify()[0]
    record=dict(processes=idle,protected=protected,previous_replay=str(PREVIOUS),previous_replay_sha=sha(PREVIOUS),
        previous_size=PREVIOUS.stat().st_size,worker_directories=list(map(str,directories)),
        all_artifacts=list(map(str,paths)),new_artifacts=list(map(str,[p for p in paths if p!=PREVIOUS])),
        builds={f'{d.name}/{p}':sha(d/p) for d in (BUILD,RT) for p in
                ('bin/Release/coh2_fastsim_bridge.dll','Release/joint_ppo.exe')})
    require(record['previous_replay_sha']==PREVIOUS_SHA and paths==[PREVIOUS],'artifact drift')
    save(OUT/'isolation_final.json',record)
    return record

def assess(root):
    require(root.resolve()==root and root.parent==RUNS,'run folder')
    s=load(root/'start.json')
    r=load(root/'verified_hotfix3.json')
    require(s['dll']==sha(DLL) and s['ppo']==sha(PPO) and s['source']==snapshot(),'source drift')
    require(s['rounds'] in (2,3) and r['games']==32+20*s['rounds'],'incomplete test')
    verify=final_state()
    rounds=[x['seconds'] for x in r['updates']]
    picked={key:{h:{k:d[k] for k in ('n','wins','dvp','medium','capture','t4')} for h,d in r['scores'][key].items()}
            for key in ('base','candidate')}
    passed={key:{h:p['n']==8 and p['wins']>=5 and p['dvp']>0 for h,p in pair.items()} for key,pair in picked.items()}
    groups=[g for key,hs in r['scores'].items() if key.startswith('round_') for g in hs.values()]
    missing_effect=[k for k in ACTIONS if not any(g['actions'][k][3] for g in groups)]
    unchanged=[k for k in ACTIONS if not any(m['moved'] for m in r['moves'] if m['action']==k)]
    evade={key:r['scores'][key]['soviet']['actions']['evade'] for key in picked}
    objectives=dict(all_score_groups=all(all(q.values()) for q in passed.values()),
                    no_failed_command=r['cmd_fail']==0,all_training_effects=not missing_effect,
                    all_actions_updated=not unchanged,average_at_most_750s=mean(rounds)<=750,
                    no_500_evade_offers=all(row[0]<500 for row in evade.values()),
                    cleanup=not verify['new_artifacts'] and not any(verify['processes'].values()))
    result=dict(measured_checks_pass=all(objectives.values()),objectives=objectives,
          sample_pass=passed,scores=picked,missing_effect=missing_effect,unchanged=unchanged,
          seconds=rounds,average=mean(rounds),soviet_evade=evade,commands=[r['cmd_ok'],r['cmd_fail']],
          repeatability_demonstrated=False,world_seed_verified=False)
    save(root/'acceptance.json',result)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run')
    args=ap.parse_args()
    with run.exclusive():
        result=assess(RUNS/args.run)
        print(result)
        raise SystemExit(0 if result['measured_checks_pass'] else 2)
