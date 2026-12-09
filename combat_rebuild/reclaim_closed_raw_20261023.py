"""Lossless NTFS compression of sealed, unclaimed raw files; no deletions."""
from pathlib import Path
import ctypes
import hashlib
import json
import shutil
import subprocess
import time
import psutil
from .compact import W, write_json

OUT=W/'combat_rebuild/storage_recovery_20261023'
ROOT=Path(r'F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261006_trial\human_input_v68\diagnostics\combat_rebuild_20261022\standard_continuous_001')
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.GetCompressedFileSizeW.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_uint32)]
k.GetCompressedFileSizeW.restype=ctypes.c_uint32
k.GetFileAttributesW.argtypes=[ctypes.c_wchar_p];k.GetFileAttributesW.restype=ctypes.c_uint32

def allocated(path):
    high=ctypes.c_uint32();low=k.GetCompressedFileSizeW(str(path),ctypes.byref(high))
    if low==0xffffffff and ctypes.get_last_error():raise ctypes.WinError(ctypes.get_last_error())
    return (high.value<<32)+low

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def run():
    OUT.mkdir(exist_ok=False)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    candidates=[]
    for episode in ROOT.glob('lane_*/episode_*'):
        raw=episode/'RAW_COLLECTION_RESULT.json'
        if not raw.exists() or any(episode.glob('*CLAIM*.json')):continue
        r=json.loads(raw.read_bytes());closed=json.loads((episode/'RAW_JOURNAL_CLOSED_V94.json').read_bytes())
        assert r['natural_terminal'] and r['raw_capture_closed'] and all(r['cleanup'].values())
        assert closed['verified'] and all(closed['cleanup'].values())
        ready=json.loads((episode/'CONVERSION_READY.json').read_bytes())
        assert sha(raw)==ready['raw_result_sha256']
        try:
            assert psutil.Process(r['session']['pid']).create_time()!=r['session']['create_time']
        except psutil.NoSuchProcess:pass
        paths=[episode/'CALLBACKS_V90.jsonl',episode/'BRACKET_JOURNAL_V94.jsonl',
               episode/'BRACKETS_V90.jsonl',episode/'TIMELINE.jsonl',
               *episode.glob('episode_*/states.jsonl'),
               *episode.glob('native_logs/coh2_player_render_semantic_*.jsonl')]
        expected={str(episode/'CALLBACKS_V90.jsonl'):closed['callbacks_sha256'],
                  str(episode/'BRACKET_JOURNAL_V94.jsonl'):closed['journal_sha256'],
                  closed['closed_trace']['path']:closed['closed_trace']['sha256']}
        for path in paths:
            if path.exists() and path.stat().st_size>1024*1024 and not k.GetFileAttributesW(str(path))&0x800:
                assert path.resolve().is_relative_to(ROOT.resolve()) and path.stat().st_nlink==1
                candidates.append((path.stat().st_size,episode,path,expected.get(str(path))))
    candidates.sort(key=lambda x:x[0],reverse=True)
    state=dict(started=time.time(),pid=psutil.Process().pid,phase='compressing',files=[],
        candidates=len(candidates),candidate_logical_bytes=sum(x[0] for x in candidates),
        reclaimed_bytes=0,target_reclaimed_bytes=600*1024**3,max_seconds=7200,
        no_deletion=True,no_path_changes=True,free_before=shutil.disk_usage(ROOT).free)
    write_json(OUT/'PROGRESS.json',state)
    try:
        for _,episode,path,expected in candidates:
            if state['reclaimed_bytes']>=state['target_reclaimed_bytes'] or time.time()-state['started']>7200:break
            if any(episode.glob('*CLAIM*.json')):continue
            before=sha(path);assert expected is None or before==expected,'sealed hash mismatch'
            stat=path.stat();old=allocated(path)
            if any(episode.glob('*CLAIM*.json')):continue
            command=subprocess.run(['compact.exe','/C','/Q',str(path)],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
            assert command.returncode==0,command.stdout.decode(errors='replace')
            assert sha(path)==before and path.stat().st_size==stat.st_size and path.stat().st_mtime_ns==stat.st_mtime_ns
            new=allocated(path);assert new<=old
            state['files'].append(dict(path=str(path),sha256=before,bytes=stat.st_size,
                allocated_before=old,allocated_after=new,content_length_mtime_unchanged=True))
            state['reclaimed_bytes']+=old-new
            state.update(updated=time.time(),free_now=shutil.disk_usage(ROOT).free)
            write_json(OUT/'PROGRESS.json',state)
        state['phase']='completed'
    except BaseException as error:
        state.update(phase='failed',failure=repr(error));raise
    finally:
        state.update(finished=time.time(),free_now=shutil.disk_usage(ROOT).free)
        write_json(OUT/'PROGRESS.json',state);write_json(OUT/'RESULT.json',state)

if __name__=='__main__':run()
