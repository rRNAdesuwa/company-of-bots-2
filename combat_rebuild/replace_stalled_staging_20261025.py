"""Stop only the inspected prelaunch copies; preserve every live game."""
from pathlib import Path
import json,time,hashlib
import psutil
from .compact import W,write_json

def main():
    out=W/'combat_rebuild/target_2000_20261025';s=json.loads((out/'PROGRESS.json').read_bytes());records={}
    for lane,pid in [('4',48056),('6',22884)]:
        item=s['raw_jobs'][lane];assert item['pid']==pid
        ep=Path(item['episode']).resolve();p=psutil.Process(pid)
        assert abs(p.create_time()-item['create_time'])<.01 and 'combat_rebuild.collect_standard_20261025_v6' in p.cmdline()
        p.suspend()
        try:
            assert not (ep/'LIVE_AI_LIFECYCLE_V90.json').exists()
            assert not (ep/'FRONTEND_STARTUP_LEASE_V81.json').exists()
            assert not (ep/'COLLECTION_RESULT.json').exists()
            assert not (ep/'physical_instance/engine/Coh2Battle.exe').exists()
            children=[dict(pid=c.pid,name=c.name(),create_time=c.create_time()) for c in p.children()]
            assert all(c['name'].lower()=='conhost.exe' for c in children)
            for other in psutil.process_iter(['name','exe']):
                if (other.info['name'] or '').lower() in ('coh2battle.exe','reliccoh2.exe'):
                    assert not Path(other.info['exe']).resolve().is_relative_to(ep)
            row=dict(pid=pid,create_time=p.create_time(),episode=str(ep),at=time.time(),native_never_launched=True,
                children=children,source='py-spy copy2 stack and private staging artifacts',partial_files_preserved=True)
        except BaseException:
            p.resume();raise
        p.terminate();p.wait(20)
        report=dict(failure='RuntimeError: diagnosed non-runtime build staging stalled before native launch',
            natural_terminal=False,raw_capture_closed=False,native_never_launched=True,session=None,
            finished=time.time(),recovery_receipt=str(out/'STAGING_PRELAUNCH_REPLACEMENTS.json'))
        ep.mkdir(parents=True,exist_ok=True);write_json(ep/'COLLECTION_RESULT.json',report)
        row.update(worker_terminated=True,result_sha256=hashlib.sha256((ep/'COLLECTION_RESULT.json').read_bytes()).hexdigest())
        records[str(ep)]=row;write_json(out/'STAGING_PRELAUNCH_REPLACEMENTS.json',dict(records=records,active_game_processes_not_targeted=True))
    print(json.dumps(dict(replaced_workers=[48056,22884],active_games_untouched=True)))

if __name__=='__main__':main()
