"""Lossless LZX storage maintenance for immutable, naturally sealed raw evidence."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import time
import psutil
from .compact import W,write_json
from .reclaim_closed_raw_20261023 import allocated,sha

D=Path(r'F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261006_trial\human_input_v68\diagnostics')
OUT=W/'combat_rebuild/storage_lzx_20261025'


def active_conversions():
    values=[]
    for p in psutil.process_iter(['name','cmdline']):
        cmd=p.info['cmdline'] or []
        if 'python' not in (p.info['name'] or '').lower():continue
        if any(s in ('combat_rebuild.finish_lane',) or s.endswith('ai_live_ui_offline_v105.py') for s in cmd):
            values.extend(Path(s) for s in cmd if 'episode_' in s and Path(s).is_dir())
    return values


def episodes():
    roots=list(D.glob('ai_live_ui_collection_v*'))
    for group in D.glob('combat_rebuild_*'):
        roots.extend(p for p in group.iterdir() if p.is_dir() and p.name.startswith('standard_'))
    for root in roots:
        yield from root.glob('lane_*/episode_*')
        yield from root.glob('episode_*')


def run():
    OUT.mkdir(exist_ok=True)
    import msvcrt
    lock=(OUT/'RUN.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    ledger=OUT/'FILES.jsonl';done=set();reclaimed=0;count=0
    if ledger.exists():
        for line in ledger.read_bytes().splitlines():
            r=json.loads(line);done.add(r['path']);reclaimed+=r['reclaimed_bytes'];count+=1
    state=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started=time.time(),phase='compressing',
               no_deletion=True,no_path_changes=True,algorithm='Windows transparent LZX',files=count,reclaimed_bytes=reclaimed)
    while not (OUT/'STOP').exists():
        active=active_conversions();candidates=[]
        for ep in episodes():
            if ep in active:continue
            rpath=ep/'RAW_COLLECTION_RESULT.json';cpath=ep/'RAW_JOURNAL_CLOSED_V94.json'
            if not rpath.exists() or not cpath.exists():continue
            r=json.loads(rpath.read_bytes());c=json.loads(cpath.read_bytes())
            if not r.get('natural_terminal') or not all(r.get('cleanup',{}).values()) or not c.get('verified'):continue
            session=r.get('session') or {}
            try:
                if psutil.Process(session['pid']).create_time()==session['create_time']:continue
            except psutil.NoSuchProcess:pass
            except (KeyError,psutil.Error):continue
            expected={str(ep/'CALLBACKS_V90.jsonl'):c['callbacks_sha256'],str(ep/'BRACKET_JOURNAL_V94.jsonl'):c['journal_sha256'],
                      c['closed_trace']['path']:c['closed_trace']['sha256']}
            paths=[ep/'CALLBACKS_V90.jsonl',ep/'BRACKET_JOURNAL_V94.jsonl',ep/'BRACKETS_V90.jsonl',ep/'TIMELINE.jsonl',
                   *ep.glob('episode_*/states.jsonl'),*ep.glob('native_logs/coh2_player_render_semantic_*.jsonl')]
            for path in paths:
                if str(path) in done or not path.exists() or path.stat().st_size<16*1024**2:continue
                assert path.resolve().is_relative_to(D.resolve()) and path.stat().st_nlink==1
                candidates.append((allocated(path),ep,path,expected.get(str(path))))
        candidates.sort(key=lambda row:row[0],reverse=True)
        state.update(candidates=len(candidates),updated=time.time(),free_disk_gib=shutil.disk_usage(D).free/1024**3)
        write_json(OUT/'PROGRESS.json',state)
        for _,ep,path,expected in candidates:
            if (OUT/'STOP').exists():break
            if ep in active_conversions():continue
            before=sha(path);stat=path.stat();old=allocated(path)
            assert expected is None or before==expected,'sealed evidence hash differs'
            command=subprocess.run(['compact.exe','/C','/F','/Q','/EXE:LZX',str(path)],capture_output=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            assert command.returncode==0,repr(command.stderr)
            assert sha(path)==before and path.stat().st_size==stat.st_size and path.stat().st_mtime_ns==stat.st_mtime_ns
            new=allocated(path)
            receipt=dict(path=str(path),sha256=before,bytes=stat.st_size,allocated_before=old,allocated_after=new,
                         reclaimed_bytes=old-new,content_length_mtime_unchanged=True,at=time.time())
            with ledger.open('ab') as stream:stream.write(json.dumps(receipt).encode()+b'\n');stream.flush()
            done.add(str(path));state['files']+=1;state['reclaimed_bytes']+=old-new
            state.update(updated=time.time(),free_disk_gib=shutil.disk_usage(D).free/1024**3,current_file=str(path))
            write_json(OUT/'PROGRESS.json',state)
        if (W/'combat_rebuild/target_2000_20261025/CAPTURE_COMPLETE.json').exists() and not candidates:break
        time.sleep(60.)
    state.update(phase='completed',finished=time.time());write_json(OUT/'RESULT.json',state)


if __name__=='__main__':
    try:run()
    except BaseException as e:
        OUT.mkdir(exist_ok=True);write_json(OUT/'FAILURE.json',dict(error=repr(e),at=time.time()));raise
