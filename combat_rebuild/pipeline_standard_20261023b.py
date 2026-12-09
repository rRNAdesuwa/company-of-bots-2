"""Eight continuous AI capture lanes and bounded compact conversion workers.

This process does not load models, train, delete data, clear old stops, or relaunch
failed lanes. Compact conversion and original-order action alignment are separate
from raw capture. Conversion failures are retained independently; storage pressure is reported without an 80-GiB automatic batch stop.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil
from .compact import W, write_json
from .collect_standard_20261023b import runtime

ROOT = runtime.ROOT
OUT = W/'combat_rebuild/standard_continuous_20261023b'
READY = W/'fresh_start_20261006_trial/native_live_ui_candidate_v102/DIAGNOSTIC_NATIVE.json'
READY_SHA = '48b9cc0de1b7719f06489a2f42f4c495280bbff18afeb9a728d6687a4ecd9f9c'


def run():
    if ROOT.exists() or OUT.exists():
        raise ValueError('fresh continuous collection namespace required; never resume used outputs')
    others = []
    for p in psutil.process_iter(['pid', 'name', 'cmdline']):
        cmd = p.info['cmdline'] or []
        if p.pid == os.getpid() or 'python' not in (p.info['name'] or '').lower():
            continue
        modules = [cmd[i+1] for i,v in enumerate(cmd[:-1]) if v == '-m']
        if any(m.startswith('combat_rebuild.collect') or m.startswith('combat_rebuild.live_diagnostic') or m.startswith('combat_rebuild.pipeline_standard') for m in modules):
            if modules == ['combat_rebuild.pipeline_standard_20261022']:
                old=json.loads((W/'combat_rebuild/standard_continuous_20261022/PROGRESS.json').read_bytes())
                assert old['pid']==p.pid and abs(old['create_time']-p.create_time())<.01
                assert all(v['exit_code'] is not None for v in old['raw'].values()), 'old raw workers still active'
                continue
            others.append(dict(pid=p.pid,modules=modules))
    if others:
        raise ValueError('another project game-control process is active: '+repr(others))
    assert shutil.disk_usage(ROOT.parent.parent).free > 64 * 1024**3, 'insufficient free disk for continuous capture'
    OUT.mkdir(exist_ok=False)
    raw, offline, finished, failures = {}, {}, {}, {}
    started = time.time()

    def launch(key, command, low_priority=False):
        with (OUT/(key+'_STDOUT.txt')).open('xb') as stdout, (OUT/(key+'_STDERR.txt')).open('xb') as stderr:
            child = subprocess.Popen([sys.executable, '-X', 'utf8', '-B', *command], cwd=W,
                stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
        if low_priority:
            psutil.Process(child.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        return child

    for lane in range(8):
        raw[lane] = launch(f'raw_{lane:02d}', ['-m','combat_rebuild.collect_standard_20261023b',
            '--run','--lane',str(lane),'--episodes','0','--ready',str(READY),'--ready-sha256',READY_SHA])
    while True:
        for key, item in list(offline.items()):
            code = item['process'].poll()
            if code is None:
                continue
            result_path = Path(item['compact'])/'RESULT.json'
            aligned = Path(item['compact'])/'ALIGNMENT.json'
            if code == 0 and result_path.exists() and aligned.exists():
                finished[key] = dict(raw=key,compact=item['compact'],finished=time.time())
            else:
                failures[key] = dict(phase='conversion_or_alignment',exit_code=code,compact=item['compact'],at=time.time())
                # Keep the failed conversion and raw evidence; continue independent capture.
            del offline[key]
        free = shutil.disk_usage(ROOT.parent.parent).free
        # New raw evidence is NTFS-compressed on creation. Never emit a disk-threshold STOP.
        queue = []
        for marker in sorted(ROOT.glob('lane_*/episode_*/CONVERSION_READY.json')):
            episode = marker.parent
            key = str(episode)
            if key in finished or key in failures or key in offline:
                continue
            queue.append(episode)
        queue.sort(key=lambda episode: json.loads((episode/'CONVERSION_READY.json').read_bytes())['queued_at'])
        for episode in queue:
            if len(offline) >= 2:
                break
            key = str(episode)
            claim = episode/'COMPACT_CONVERSION_CLAIM_20261023b.json'
            try:
                with claim.open('x', encoding='utf8') as stream:
                    json.dump(dict(coordinator_pid=os.getpid(),claimed_at=time.time()),stream)
            except FileExistsError:
                failures[key] = dict(phase='existing_claim_not_retried',at=time.time())
                continue
            compact = episode.parent/episode.name.replace('episode_', 'compact_')
            name = episode.parent.name+'_'+episode.name
            offline[key] = dict(process=launch('compact_'+name, ['-m','combat_rebuild.finish_lane',key,str(compact)],True), compact=str(compact),started=time.time())
        report = dict(schema='continuous_standard_ai_compact_pipeline_20261023b',pid=os.getpid(),
            create_time=psutil.Process().create_time(),started=started,updated=time.time(),
            root=str(ROOT),requested_lanes=8,requested_native_speed=16,
            own_controller='game_builtin_ai',enemy_controller='game_builtin_ai',
            requested_difficulty='Standard',required_actual_ai_difficulty=1,
            model_loaded=False,training_started=False,delete_data=False,
            raw={str(k):dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time() if p.poll() is None else None,exit_code=p.poll()) for k,p in raw.items()},
            offline={k:dict(pid=v['process'].pid,compact=v['compact'],started=v['started']) for k,v in offline.items()},
            converted_and_aligned=finished,failures=failures,queued_raw=sum(str(p) not in offline for p in queue),free_disk_gib=free/1024**3,
            stopped_at_disk_limit=False,storage_pressure_warning=free<80*1024**3,raw_compressed_on_creation=True,minimum_new_match_capacity_gib=24,old_conversion_coordinator_retained=True)
        write_json(OUT/'PROGRESS.json',report)
        if all(p.poll() is not None for p in raw.values()) and not offline and not queue:
            write_json(OUT/'RESULT.json',dict(report,finished=time.time()))
            break
        time.sleep(5.)


if __name__ == '__main__':
    run()
