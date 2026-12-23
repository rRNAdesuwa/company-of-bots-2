"""Read-only HF3 archive evaluation. Same eight rosters as the overnight comparison."""
import argparse
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

import run
from episodes import Pool, load, save
from policy import BUILD, DLL, HOSTS, PPO, ROOT, RUNS, require, sha
from safety import authorized, no_games
from schedule import paired_plan, paired_report, summary

ARCHIVE = ROOT/'checkpoints_unified_1v1_v2/archive_20261220_hf3_49r'
ORIGIN = RUNS/'20261220_142101_46340'
ROUNDS = {'soviet': (27, 48), 'german': (14, 49)}


def check_archive():
    manifest = ARCHIVE/'MANIFEST.json'
    data = load(manifest)
    require(data['completed_rounds'] == 49 and Path(data['source_run']) == ORIGIN, 'archive run')
    files = {}
    for e in data['entries']:
        for ext, info in e['files'].items():
            f = ARCHIVE/e['host']/e['round']/(e['host']+'.'+ext)
            require(f == Path(info['path']) == f.resolve() and f.is_relative_to(ARCHIVE)
                    and f.stat().st_size == info['bytes'] and sha(f) == info['sha256'], 'archive mismatch')
            files[str(f.relative_to(ARCHIVE))] = info['sha256']
    return dict(manifest=sha(manifest), files=files)


def verify_rows(folder, rows):
    from verify_hotfix3 import verify_game
    from verify_hotfix2 import check_ordnance
    from episodes import log_counts
    import u_scar
    proof=[]
    with tempfile.TemporaryDirectory(dir=BUILD) as t:
        for g in rows:
            if not g['cmd_fail']:
                proof.append(verify_game(ARCHIVE/g['host'],folder,g,Path(t)))
                continue
            # A failed order is a measured outcome. Preserve the loss and
            # the exact diagnostic instead of replacing it with a new game.
            d=folder/g['key']/str(len(g['attempts']))
            log=(d/'native.log').read_text('utf8')
            r=load(d/'result.json')
            task=load(d/'task.json')
            iso=load(d/'isolation.json')
            failures=re.findall(r'CMD_FAIL [^\n]*',log)
            render=Path(t)/'proof.scar'
            u_scar.build(render,task['roster'])
            require(g==load(d.parent/'verified.json') and iso==g['isolation'] and
                    sha(render)==iso['source_scar'] and r['passed'] and r['exited'] and r['isolated'] and
                    r['clean'] and r['blocker'] and not r['rec'] and r['auth']>=3 and
                    not r['explore'] and not task['explore'] and r['P5_WIRE']['failed']==0 and
                    r['shutdown_evidence']==dict(residual=[],restored=True,files=[],failures=[]) and
                    g['cmd_fail']==len(failures) and g['cmd_ok']+len(failures)==r['P5_END']['checked'] and
                    g['sha']==task['sha']==r['model_sha']==sha(run.policy(ARCHIVE/g['host'],g['version'],g['host'])) and
                    g['bridge']==sha(DLL)==r['bridge']==task['dll'] and g['traj_sha']==r['traj_sha'] and
                    g['digest']==r['roster']['digest']==task['roster']['digest'] and
                    g['actions']==log_counts(log) and 'human=true ai=false enabled=false actualDiff=0' in log and
                    'race='+g['opponent']+' human=false ai=true enabled=true actualDiff=3' in log,'command audit')
            proof.append(dict(key=g['key'],log=sha(d/'native.log'),script=sha(render),failures=failures,
                              ordnance=check_ordnance(log,re.search(r'P5_BOUND own=(\d+)',log)[1],g['actions'])))
            render.unlink()
    save(folder/'proof.json', proof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', action='store_true', required=True)
    ap.add_argument('--recheck-german', choices=(14,49), type=int)
    ap.add_argument('--include-west', action='store_true',
                    help='append one US and one British point-risk control on the first map')
    args = ap.parse_args()
    repeat = args.recheck_german
    if args.include_west and not repeat:
        ap.error('--include-west requires --recheck-german')
    with run.exclusive():
        run.free_space()
        checks = dict(processes=no_games(), account=authorized(), protected=run.verify()[0],
                      archive=check_archive(), dll=sha(DLL), ppo=sha(PPO), seed=42,
                      world_seed_verified=False, explore=0, commander=run.FAIRNESS)
        require(checks['dll'] == DLL.with_suffix('.sha256').read_text('ascii').strip(), 'DLL')
        if not repeat:
            require(all(load(ORIGIN/'start.json')[k] == checks[k] for k in ('dll','ppo')), 'HF3 build')
        pool = Pool(min(10, max(1,(os.cpu_count() or 2)//2)),checks['dll'])
        folder = RUNS/(datetime.now().strftime('%Y%m%d_%H%M%S')+('_hf3_check' if repeat else '_hf3_eval'))
        folder.mkdir()
        jobs = []
        for d, role in paired_plan(42):
            h = d['host']
            n = ROUNDS[h][int(role=='candidate')]
            if repeat and (h != 'german' or n != repeat or len(jobs) >= 4):
                continue
            version = f'round_{n:04d}'
            model = run.policy(ARCHIVE/h,version,h)
            require(sha(model)==checks['archive']['files'][str(model.relative_to(ARCHIVE))], 'unlisted')
            jobs.append((d,role,version,model))
        if args.include_west:
            from u_roster import make
            first,role,version,model=jobs[0]
            for side in ('aef','british'):
                d=make('ew'+side,['german',side],first['map_id'],first['roster_seed'])
                jobs.append((d,role,version,model))
        save(folder/'start.json',dict(**checks, jobs=[(d['episode_id'],role,v) for d,role,v,_ in jobs]))
        print(folder, len(jobs), 'games', flush=True)
        try:
            with run.scratch() as work:
                rows = pool.series(folder,Path(work),jobs,'eval',time.time()+5400)
            save(folder/'games.json',rows)
            require(len(rows)==len(jobs)==(6 if args.include_west else 4 if repeat else 32) and all(not (r.get('error') or r['prefix']
                    or r['explore'] or r['rec']) for r in rows),'failed matches')
            if args.include_west:
                save(folder/'controls.json',rows[4:])
            scored=rows[:4] if repeat else rows
            report = summary(scored) if repeat else paired_report(scored)
            save(folder/'report.json',report)
            verify_rows(folder,rows)
            for h in HOSTS:
                for n in ROUNDS[h]:
                    s = summary([r for r in scored if r['host']==h and r['version']==f'round_{n:04d}'])
                    if s['n']:
                        print(h,n,[(k,v) for k,v in s.items() if k not in ('actions','by_map')],flush=True)
        finally:
            end = dict(processes=no_games(), protected=run.verify()[0],
                       archive_unchanged=check_archive()==checks['archive'],
                       pools=[p.name for p in BUILD.glob('.gym_pool*')])
            save(folder/'end.json',end)
            print(end,flush=True)


if __name__ == '__main__':
    main()
