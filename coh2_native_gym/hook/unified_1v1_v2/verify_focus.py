"""Recheck a bounded two-round German pilot, including the final independent pairs."""
from collections import Counter
from statistics import mean
from pathlib import Path
import sys

import psutil
from focus_audit import OUT, RUNS, BUILD, HISTORY, POINTS, facts, extract, load, save, sha, require, no_games
from policy import DLL, PPO
from continuation import check_adam
from schedule import OLD, train_plan, paired_plan
from run import policy

ZERO={'Coh2Battle.exe':0,'RelicCoH2.exe':0}


def inspect_game(root,g,start):
    lane=root/g['key']
    path=lane/str(len(g['attempts']))
    evidence=load(path/'result.json')
    require(evidence['passed'] and evidence['clean'] and evidence['isolated'] and evidence['exited']
            and not evidence['rec'] and evidence['shutdown_evidence']==dict(files=[],residual=[],failures=[],restored=True),
            'shutdown')
    own,opp=sorted(evidence['players'],key=lambda a:a['team_zero_based'])
    require(own['race']=='german' and own['human'] and not own['ai_enabled'] and not own['ai_is_ai_player']
            and opp['race']==g['opponent'] and not opp['human'] and opp['ai_enabled']
            and opp['ai_is_ai_player'] and opp['ai_difficulty']==3 and evidence['initial']==[500,500],
            'seat or difficulty')
    require(g['isolation']['prelaunch']==g['isolation']['finish']==ZERO and
            g['bridge']==start['dll'] and evidence['desktop'].startswith('PromoterCoh2_'),'isolation')
    require(g['role'] in ('train','base','candidate') and g['explore']==(g['role']=='train')
            and g['reason']=='scar_ccm_winning_team' and g['vp']==evidence['vp'] and
            g['delta']==g['vp'][0]-g['vp'][1] and g['win']==(evidence['winner']==0) and
            abs(g['reward']-((2.5 if g['win'] else -2.5)+1.4*g['delta']/500))<1e-5,'outcome')
    require(sha(policy(root.parent,g['version'],'german'))==g['sha']==evidence['model_sha'] and
            evidence['roster']['digest']==g['digest'] and not g['prefix'] and
            g['cmd_ok']+g['cmd_fail']==evidence['P5_END']['checked'],'identity')
    require(g['fairness']['markers_cleared'] and not any(g['fairness'][k]
            for k in ('controller_errors','executions_3472','casts_allowed')),'fairness')
    d=facts(root,g)
    scores=[stage['score'] for stage in d['stages'].values()]
    require(all(all(0<=v<=500 for v in s) for s in scores),'VP range')
    return d


def breakdown(rows):
    scores={}
    for t in POINTS:
        seen=[d['stages'][str(t)]['score'] for d in rows if str(t) in d['stages']]
        if seen:
            scores[t]=dict(n=len(seen),vp=[mean(x[i] for x in seen) for i in (0,1)])
    scores['end']=dict(n=len(rows),vp=[mean(d['vp'][i] for d in rows) for i in (0,1)])
    return dict(n=len(rows),wins=sum(d['win'] for d in rows),mean_dvp=mean(d['delta'] for d in rows),
            scores=scores,hq0=sum(not d['hq'] for d in rows),loss=sum(d['loss'] for d in rows),
            **{k:sum(d[k] for d in rows) for k in ('capture','medium','cmd_ok','cmd_fail','rec')})


def verify(root):
    start=load(root/'start.json')
    spec=start['continuation']
    require(start['processes']==ZERO and start['dll']==sha(DLL) and start['ppo']==sha(PPO)
            and spec['only_faction']=='german' and spec['max_rounds']==2 and spec['eval_latest'] and
            not spec['eval_west'] and spec['backbone_anchor_kl']==.04,'configuration')
    require(not list(root.rglob('soviet.*')) and spec['versions']=={'german':'resume'},'soviet output')
    parent=spec['parents']['german']
    before=policy(root,'resume','german')
    require(sha(before)==parent['sha']==sha(Path(parent['source'])) and
            sha(before.with_suffix('.opt'))==parent['opt']==sha(Path(parent['source']).with_suffix('.opt'))
            and check_adam(before.with_suffix('.opt'),'german',1689)==130,'archive pair')
    proof=dict(run=root.name,dll=start['dll'],ppo=start['ppo'],rounds=[],source=parent,
               realtime=sha(BUILD.parent/'realtime_unified_1v1_v2/bin/Release/coh2_fastsim_bridge.dll'))
    rows=[]
    previous='resume'
    step=130
    for n in (119,120):
        version=f'round_{n:04d}'
        folder=root/version
        info=load(folder/'complete.json')
        require(info['accepted'] and set(info['updates'])=={'german'} and
                info['parents']=={'german':previous} and info['versions']=={'german':version},'focus step')
        expected=train_plan(start['seed'],n,16,'german')
        require([r['digest'] for r in info['games']]==[d['digest'] for d in expected] and
                all(r['version']==previous for r in info['games']),'schedule')
        group=[inspect_game(folder,g,start) for g in info['games']]
        require(Counter(d['map'] for d in group if d['opponent']=='soviet')==dict.fromkeys(OLD,2),'coverage')
        rows.extend(group)
        u=info['updates']['german']
        child=policy(root,version,'german')
        step+=u['epochs']
        require(u['epochs'] and u['backbone_anchor_kl']==.04 and 0<sum(u['kl'])<=.01 and sum(u['anchor'])<=.04
                and max(t['step'] for t in u['tactics'].values())<=.025 and
                u['gen']==1689+n-118 and check_adam(child.with_suffix('.opt'),'german',u['gen'])==step
                and u['parent']==sha(before) and sha(child)==u['sha'] and sha(child.with_suffix('.opt'))==u['opt'],
                'PPO step')
        changed=sum(a!=b for a,b in zip(memoryview(before.read_bytes())[16:16+97961*4].cast('f'),
                                         memoryview(child.read_bytes())[16:16+97961*4].cast('f')))
        require(changed>0,'unchanged backbone')
        proof['rounds'].append(dict(round=n,gen=u['gen'],step=step,seconds=info['seconds'],
            rollout=info['rollout_seconds'],kl=sum(u['kl']),anchor=sum(u['anchor']),parent_anchor=sum(u['parent_anchor']),
            peak=u['peak_trial_anchor'],changed=changed,projections=u['projections'],backtracks=u['backtracks'],
            max_action_kl=max(x['step'] for x in u['tactics'].values()),sha=u['sha'],opt=u['opt'],
            **{o:breakdown([d for d in group if d['opponent']==o]) for o in ('soviet','aef','british')}))
        previous,before=version,child
    total_seconds=sum(r['seconds'] for r in proof['rounds'])
    history=[load(p) for p in HISTORY.glob('round_*/complete.json')]
    old_seconds=sum(r['seconds'] for r in history)
    proof['speed']=dict(old_seconds=old_seconds,new_seconds=total_seconds,
        old_per_hour=689*3600/old_seconds,new_per_hour=40*3600/total_seconds,
        ratio=(40/total_seconds)/(689/old_seconds),soviet_match_ratio=(32/total_seconds)/(552/old_seconds))
    proof['train']=breakdown(rows)
    sov=[x for x in rows if x['opponent']=='soviet']
    proof['soviet_matches']=breakdown(sov)
    for key in ('wins','losses'):
        group=[d for d in sov if d['win']==(key=='wins')]
        if group:
            proof[key]=breakdown(group)
    folder=root/'evaluation'
    report=load(folder/'report.json')
    require(report['complete'] and report['selected']=={'german':previous} and
            report['baseline']=={'german':'resume'} and 'soviet' not in report and
            [(g['digest'],g['role']) for g in report['games']]==
            [(d['digest'],r) for d,r in paired_plan(start['seed'],('german',))],'pairs')
    group=[inspect_game(folder,g,start) for g in report['games']]
    require(len(group)==16 and len(report['german']['pairs'])==8,'pair count')
    for label,ver in [('base','resume'),('candidate',previous)]:
        done=[d for d in group if d['role']==label]
        require(all(d['version']==ver and d['opponent']=='soviet' for d in done),'comparison policy')
        proof[label]=breakdown(done)
    rows.extend(group)
    summary=load(root/'summary.json')
    require(summary['rounds']==2 and summary['skipped']==summary['invalid_batches']==0
            and summary['processes']==ZERO and summary['evaluation']==report,'summary')
    proof.update(total=breakdown(rows),attempts=sum(len(d['attempts']) for d in rows),
                 failures=[str(p.relative_to(root)) for p in root.rglob('error.json')],
                 eval_pairs=report['german']['pairs'],total_elapsed=start['budget']-summary['remaining_seconds'])
    require(not any(root.rglob('*.traj')) and not any(root.rglob('*.rec')) and not any(BUILD.glob('.gym_pool*')),
            'private storage')
    proof.update(games=no_games(),workers=[p.pid for p in psutil.process_iter(['name','cmdline'])
        if ((p.info['name'] or '').lower()=='joint_ppo.exe' or
           any(flag in (p.info['cmdline'] or []) for flag in ('--dispatch','--watch')) and
           any('unified_1v1_v2' in x for x in p.info['cmdline']))])
    save(OUT/'verified.json',proof)
    print(proof['total'],proof['attempts'],proof['workers'],proof['speed'])
    require(not proof['workers'] and not proof['attempts'] and not proof['failures'] and
            not proof['total']['cmd_fail'] and not proof['total']['rec'],'pilot errors')


if __name__=='__main__':
    path=RUNS/sys.argv[1]
    require(path.parent==RUNS and path.resolve()==path,'run directory')
    verify(path)
    extract(path)
