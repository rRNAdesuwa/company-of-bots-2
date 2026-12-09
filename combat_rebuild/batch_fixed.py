"""Eight finite corrected standard games; retain data and finish full labels."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import psutil
from .compact import W,write_json

ROOT=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/combat_rebuild_20261016/standard_base_epoch')

class Adopted:
    def __init__(self,pid,created):
        self.pid=pid;self.created=created
        try:
            p=psutil.Process(pid);assert p.create_time()==created and 'combat_rebuild.collect_base_epoch' in p.cmdline()
        except psutil.NoSuchProcess:assert (ROOT/'lane_00/episode_001/RAW_COLLECTION_RESULT.json').exists()
    def poll(self):
        try:
            if psutil.Process(self.pid).create_time()==self.created:return None
        except psutil.NoSuchProcess:pass
        return 0 if (ROOT/'lane_00/episode_001/CONVERSION_READY.json').exists() else 1

def run(pid,created):
    out=W/'combat_rebuild/batch_fixed';out.mkdir(exist_ok=False)
    proof=json.loads((W/'combat_rebuild/FAST_FACTS_REAL_PREFIX_QA.json').read_bytes());assert proof['all_facts_and_receipts_exact'] and len(proof['verified'])>=16
    raw={0:Adopted(pid,created)};offline={};done={};failed={};started=time.time()
    def launch(key,args):
        with (out/(key+'_STDOUT.txt')).open('xb') as stdout,(out/(key+'_STDERR.txt')).open('xb') as stderr:
            return subprocess.Popen([sys.executable,'-X','utf8','-B',*args],cwd=W,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
    for lane in range(1,8):
        assert not (ROOT/f'lane_{lane:02d}').exists(),'do not duplicate lane'
        raw[lane]=launch(f'raw_{lane:02d}',['-m','combat_rebuild.collect_base_epoch','--run','--lane',str(lane),'--episodes','1',
            '--ready',str(W/'fresh_start_20261006_trial/native_live_ui_candidate_v102/DIAGNOSTIC_NATIVE.json'),
            '--ready-sha256','48b9cc0de1b7719f06489a2f42f4c495280bbff18afeb9a728d6687a4ecd9f9c'])
    while len(done)+len(failed)<8:
        for lane,p in list(offline.items()):
            code=p.poll()
            if code is None:continue
            if code==0:done[lane]=dict(raw=str(ROOT/f'lane_{lane:02d}/episode_001'),compact=str(ROOT/f'lane_{lane:02d}/compact_001'))
            else:failed[lane]=dict(stage='conversion_or_alignment',exit_code=code)
            del offline[lane]
        for lane,p in raw.items():
            if lane in done or lane in failed or lane in offline:continue
            code=p.poll()
            if code is None:continue
            episode=ROOT/f'lane_{lane:02d}/episode_001'
            if code!=0 or not (episode/'CONVERSION_READY.json').exists():failed[lane]=dict(stage='raw_collection',exit_code=code);continue
            if len(offline)<4:offline[lane]=launch(f'finish_{lane:02d}',['-m','combat_rebuild.finish_lane',str(episode),str(ROOT/f'lane_{lane:02d}/compact_001')])
        progress=dict(pid=os.getpid(),started=started,updated=time.time(),raw={str(k):dict(pid=p.pid,exit_code=p.poll()) for k,p in raw.items()},
            offline={str(k):p.pid for k,p in offline.items()},done=done,failed=failed,requested_lanes=8,requested_native_speed=16,
            standard_versus_standard=True,shared_base_preserved=True,training_started=False,delete_data=False)
        write_json(out/'PROGRESS.json',progress)
        if len(done)+len(failed)<8:time.sleep(2)
    write_json(out/'RESULT.json',dict(progress,finished=time.time(),all_converted_and_aligned=len(done)==8))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--adopt-pid',type=int,required=True);p.add_argument('--adopt-created',type=float,required=True);a=p.parse_args();run(a.adopt_pid,a.adopt_created)
