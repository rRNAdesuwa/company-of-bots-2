"""Paired late-game VP routing test. Do not train or select on the test maps."""
from pathlib import Path
import argparse, time
from verify_hotfix3 import (run, safety, RUNS, BUILD, DLL, PPO, sha, snapshot, load,
                            save, require, verify_game, describe, analyse)

def trial(root):
    previous=load(root/'start.json')
    require(root.resolve()==root and root.parent==RUNS and previous['rounds']==2,'wrong comparison run')
    trial_source=snapshot()
    require([k for k in trial_source if trial_source[k]!=previous['source'][k]]==['overlay.py'],'only routing may differ')
    digest=sha(DLL)
    require(digest!=previous['dll'] and DLL.with_suffix('.sha256').read_text().strip()==digest,'trial fingerprint')
    target=root/'vp_trial'
    with run.exclusive():
        before=dict(guard=run.verify()[0],processes=safety.no_games(),ownership=safety.authorized(),
                    dll=digest,source=trial_source,threshold=dict(wins=5,positive_dvp=True),training=False)
        target.mkdir()
        save(target/'start.json',before)
        jobs=[]
        for d,tag in run.paired_plan(42):
            if d['host']!='german': continue
            version='initial' if tag=='base' else 'round_0002'
            jobs.append((d,tag,version,run.policy(root,version,'german')))
        require(len(jobs)==16,'paired roster')
        with run.scratch() as tmp:
            data=run.Pool(8,digest).series(target,Path(tmp),jobs,'eval',time.time()+3600)
            require(len(data)==16 and not any(g.get('error') or g['explore'] for g in data),'trial incomplete')
            proofs=[]
            for g in data:
                original=load(root/g['role']/g['key']/'verified.json')
                require(all(original[k]==g[k] for k in ('digest','map','host','opponent','sha','version','role')) and
                    g['isolation']['source_scar']==original['isolation']['source_scar'],'changed comparison')
                proofs.append(verify_game(root,target,g,Path(tmp)))
        details={g['key']:analyse(target,g) for g in data}
        def group(tag):
            rows=[g for g in data if g['role']==tag]
            stats=describe(rows)
            z=[r[6] for g in rows for t,r in details[g['key']]['steps'].items() if t>800 and t%100==0]
            stats.update(majority=sum(x>=2 for x in z),zero=sum(x==0 for x in z),late=len(z))
            return stats
        scores={tag:group(tag) for tag in ('base','candidate')}
        result=dict(scores=scores,proofs=proofs,games=data,details=details,
              score_pass=all(s['wins']>=5 and s['dvp']>0 for s in scores.values()),
              protected=run.verify()[0],processes=safety.no_games())
        save(target/'summary.json',result)
        for tag,v in scores.items():print(tag,{k:x for k,x in v.items() if k!='actions'})
        print('passes both:',result['score_pass'])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true',required=True)
    ap.add_argument('root')
    trial(RUNS/ap.parse_args().root)
