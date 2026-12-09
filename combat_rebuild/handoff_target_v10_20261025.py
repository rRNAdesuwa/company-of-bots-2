"""Replace only the coordinator; keep all game/convert children alive."""
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil
from .compact import W,write_json


def main():
    out=W/'combat_rebuild/target_2000_20261025'
    pause=json.loads((out/'USER_ACCOUNT_SWITCH_PAUSE.json').read_bytes())
    assert pause.get('user_switch_complete') is True
    state=json.loads((out/'PROGRESS.json').read_bytes())
    p=psutil.Process(state['pid'])
    assert abs(p.create_time()-state['create_time'])<.01
    assert 'combat_rebuild.pipeline_target_2000_v9' in p.cmdline()
    p.suspend()
    try:
        state=json.loads((out/'PROGRESS.json').read_bytes())
        tracked={j['pid'] for k in ('raw_jobs','offline_jobs') for j in state[k].values()}
        untracked=[c.pid for c in p.children() if c.pid not in tracked and 'python' in c.name().lower()]
        assert not untracked,('handoff during unpublished launch; retry later',untracked)
        write_json(out/'PRE_HANDOFF_V10.json',state)
    except BaseException:
        p.resume();raise
    p.terminate();p.wait(10)
    with (W/'combat_rebuild/TARGET_2000_V10_STDOUT.txt').open('xb') as stdout, \
         (W/'combat_rebuild/TARGET_2000_V10_STDERR.txt').open('xb') as stderr:
        child=subprocess.Popen([sys.executable,'-X','utf8','-B','-m','combat_rebuild.pipeline_target_2000_v10','--resume'],
            cwd=W,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
    receipt=dict(at=time.time(),old_coordinator=p.pid,new_coordinator=child.pid,
        new_create_time=psutil.Process(child.pid).create_time(),native_processes_not_targeted=True,
        reason='bounded recovery only for native-proved view request expiry without dispatch; preserve active games and conversion')
    write_json(out/'COORDINATOR_HANDOFF_V10.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
