"""Preflight for private isolated matches. Read-only checks on existing local records."""
import sys,os,json,re,time
from pathlib import Path
from functools import lru_cache
from policy import ROOT,BUILD,DLL,sha,require
CM=ROOT/'hook/commander_mod'
sys.path[:0]=[str(CM),str(BUILD/'python') if not any('realtime_unified_1v1_v2' in x for x in sys.path) else str(BUILD.parent/'realtime_unified_1v1_v2/python')]
sys.path.extend([str(ROOT),str(ROOT/'hook/build/p5/pytest_deps')])
from sga import HERE as STAGE1, SEED,RULES
import guard
def no_games():
    import subprocess
    command = ("$ErrorActionPreference='Stop'; "
               "@(Get-Process | Where-Object { $_.ProcessName -in 'Coh2Battle','RelicCoH2' }).Count")
    r = subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'),
                        '-NoProfile','-NonInteractive','-Command',command],
                       capture_output=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    require(r.returncode==0 and r.stdout.strip()==b'0','game running or process check failed')
    return {'Coh2Battle.exe':0,'RelicCoH2.exe':0}


def rendezvous(out,task,phase):
    """A closed group checks zero games before any launch and after all exits."""
    peers=task.get('peers',[])
    if not peers:
        return
    require(phase in ('ready','done') and 2<=len(peers)<=10 and out.name in peers and
            len(set(peers))==len(peers) and out.parent.parent==BUILD and
            all(re.fullmatch(r'[a-zA-Z0-9_]+_0',s) and (out.parent/s).resolve()==out.parent/s
                for s in peers),'unsafe private group')
    (out/phase).touch(exist_ok=False)
    limit=min(task['deadline']+(5 if phase=='done' else 0),
              time.time()+(60 if phase=='ready' else task['hard']+100))
    while not all((out.parent/s/phase).is_file() for s in peers):
        require(time.time()<limit,'group timeout '+phase)
        if phase=='ready':
            require(not any((out.parent/s/'done').exists() for s in peers),'group setup failed')
        time.sleep(.1)


def before_launch(out,task):
    no_games()
    rendezvous(out,task,'ready')


def personal():
    from commander_audit import preflight
    account, _ = preflight.active_account()
    filename = account+'item-coh2-coh2.dat'
    data, _ = preflight.snapshot(SEED/'user'/filename)
    require(data == preflight.snapshot(preflight.documents()/filename)[0], 'private seed is stale')
    rows, _ = preflight.inventory(data, account)
    require({5575,6117} <= {x['itemDefinition.id'] for x in rows}, 'pair missing from local records')
    return {'personal_local_match':[5575,6117], 'server_entitlement_checked':False}


def watch():
    # Observe only. A CPU can choose other doctrines in the baseline.
    rows = {}
    with RULES.open('rb') as stream:
        for i,line in enumerate(stream,1):
            if i in (2377,2383,2385,2401,2405,2410,2414) or line.startswith(b'{"blueprint":"commander_ability/'):
                t = json.loads(line)
                key = t['blueprint']
                rows[(key.split('/')[0],key.split('/')[1],Path(key).stem)] = t['rules']
    result = {}
    for (kind,race,_),obj in rows.items():
        if kind == 'commander':
            for name in obj['commander_bag']['commander_abilities'].values():
                tech = rows['commander_ability',race,name]['commander_ability_bag']['upgrade']
                require(re.fullmatch(r'[a-z0-9_-]+', tech), 'watch list')
                result.setdefault(race,set()).add(tech)
    return '{'+','.join(k+'={'+','.join(map(json.dumps,sorted(v)))+'}' for k,v in result.items())+'}'



def clear_loose(stage):
    base=stage/'engine/CoH2/Data'
    require(base.resolve()==base and (base.is_relative_to(BUILD) or base.is_relative_to(Path(__file__).parent)), 'private stage')
    for f in list(base.rglob('*')):
        require(f.resolve()==f and not f.is_junction(),'unexpected link')
        if f.is_file():
            require(f.stat().st_nlink==1 and f.suffix.lower() in ('.rgd','.lua','.scar'),'unknown loose file')
            f.unlink()

@lru_cache(1)
def authorized():
    from catalog import verify as verify_pair
    from mines import verify as verify_mines
    from sga import Sga
    info=personal()
    verify_pair()
    verify_mines()
    track=(CM/'pair.scar').read_bytes().decode('utf8').replace('\r\n','\n')
    require(Sga(CM/'cm_pair_vp.sga').read('scar/winconditions/cm_pair_vp.scar').decode('utf8').endswith(track),'pair mismatch')
    return info
