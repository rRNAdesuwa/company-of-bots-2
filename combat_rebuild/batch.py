"""Eight finite raw games, two compact converters; no learner or deletion."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .compact import W,write_json
from .run_collection import ROOT


def run():
    out=W/'combat_rebuild/batch_001';out.mkdir(exist_ok=False)
    assert not ROOT.exists(),'do not duplicate an existing collection namespace'
    raw={};offline={};done={};failed={};started=time.time()
    ready=W/'fresh_start_20261006_trial/native_live_ui_candidate_v102/DIAGNOSTIC_NATIVE.json'
    ready_sha='48b9cc0de1b7719f06489a2f42f4c495280bbff18afeb9a728d6687a4ecd9f9c'
    def launch(key,command):
        stdout=(out/(key+'_STDOUT.txt')).open('xb');stderr=(out/(key+'_STDERR.txt')).open('xb')
        try:return subprocess.Popen([sys.executable,'-X','utf8','-B',*command],cwd=W,stdout=stdout,stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW)
        finally:stdout.close();stderr.close()
    for lane in range(8):
        raw[lane]=launch(f'raw_{lane:02d}',['-m','combat_rebuild.run_collection','--run','--lane',str(lane),
            '--episodes','1','--ready',str(ready),'--ready-sha256',ready_sha])
    while len(done)+len(failed)<8:
        for lane,p in list(offline.items()):
            code=p.poll()
            if code is None:continue
            episode=ROOT/f'lane_{lane:02d}/episode_001';compact=ROOT/f'lane_{lane:02d}/compact_001'
            if code==0:
                result=json.loads((compact/'RESULT.json').read_bytes())
                done[lane]=dict(compact=str(compact),raw=str(episode),result=result)
            else:failed[lane]=dict(stage='compact_conversion',exit_code=code)
            del offline[lane]
        for lane,p in raw.items():
            if lane in done or lane in failed or lane in offline:continue
            code=p.poll()
            if code is None:continue
            episode=ROOT/f'lane_{lane:02d}/episode_001'
            if code!=0 or not (episode/'CONVERSION_READY.json').exists():
                failed[lane]=dict(stage='raw_collection',exit_code=code);continue
            if len(offline)<2:
                offline[lane]=launch(f'compact_{lane:02d}',['-m','combat_rebuild.compact',str(episode),str(ROOT/f'lane_{lane:02d}/compact_001')])
        progress=dict(pid=os.getpid(),started=started,updated=time.time(),requested_lanes=8,requested_native_speed=16,
            raw={str(k):dict(pid=p.pid,exit_code=p.poll()) for k,p in raw.items()},
            offline={str(k):p.pid for k,p in offline.items()},done=done,failed=failed,
            training_started=False,new_games_per_lane=1,delete_data=False)
        write_json(out/'PROGRESS.json',progress)
        if len(done)+len(failed)<8:time.sleep(2)
    write_json(out/'RESULT.json',dict(progress,finished=time.time(),all_converted=len(done)==8))


if __name__=='__main__':run()
