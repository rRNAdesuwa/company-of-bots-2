"""Bounded lossless transparent compression of sealed raw evidence only."""
import os,json,time,subprocess,ctypes,hashlib
from pathlib import Path
import psutil
from .compact import W,write_json

D=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics').resolve()
OUT=W/'audit/resume_after_power_20261026/storage_20261026/maintenance'
K=ctypes.WinDLL('kernel32',use_last_error=True)
K.GetCompressedFileSizeW.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_uint32)]
K.GetCompressedFileSizeW.restype=ctypes.c_uint32
def allocated(p):
    ctypes.set_last_error(0);hi=ctypes.c_uint32();lo=K.GetCompressedFileSizeW(str(p),ctypes.byref(hi))
    if lo==0xffffffff and ctypes.get_last_error():raise ctypes.WinError(ctypes.get_last_error())
    return (hi.value<<32)+lo
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(p.read_bytes())
def safe(p):
    p=Path(p).absolute()
    if not p.is_relative_to(D) or p==D:raise ValueError('outside declared evidence directory')
    for a in (p,*p.parents):
        if a.exists() and a.lstat().st_file_attributes&0x400:raise ValueError('reparse path excluded')
    return p
def alive(s):
    try:return abs(psutil.Process(s['pid']).create_time()-s['create_time'])<.01
    except (psutil.Error,KeyError):return False
def active_raw():
    result=set()
    for p in psutil.process_iter(['name','cmdline']):
        try:
            c=p.info['cmdline'] or []
            if 'python' not in (p.info['name']or'').lower():continue
            for name in ('combat_rebuild.finish_lane','combat_rebuild.finish_lane_v2'):
                if name in c:result.add(os.path.normcase(os.path.abspath(c[c.index(name)+1])))
        except (psutil.Error,IndexError):pass
    return result
def candidates():
    values=[];seen=set();busy=active_raw()
    roots=list(D.glob('ai_live_ui_collection_v*'))
    for group in D.glob('combat_rebuild_*'):roots.extend(p for p in group.glob('standard_*') if p.is_dir())
    for root in roots:
        for ep in [*root.glob('lane_*/episode_*'),*root.glob('episode_*')]:
            if os.path.normcase(str(ep)) in busy:continue
            try:
                r=load(ep/'RAW_COLLECTION_RESULT.json');c=load(ep/'RAW_JOURNAL_CLOSED_V94.json')
                if not r.get('natural_terminal') or not r.get('raw_capture_closed') or not c.get('verified'):continue
                if not all(r.get('cleanup',{}).get(k) is True and c.get('cleanup',{}).get(k) is True for k in ('private_native_gone','ports_released','loose_files_restored')):continue
                if alive(r.get('session') or {}):continue
                expected={str(ep/'CALLBACKS_V90.jsonl'):c['callbacks_sha256'],str(ep/'BRACKET_JOURNAL_V94.jsonl'):c['journal_sha256'],c['closed_trace']['path']:c['closed_trace']['sha256']}
                paths=[ep/'CALLBACKS_V90.jsonl',ep/'BRACKET_JOURNAL_V94.jsonl',ep/'BRACKETS_V90.jsonl',ep/'TIMELINE.jsonl',*ep.glob('episode_*/states.jsonl'),*ep.glob('native_logs/coh2_player_render_semantic_*.jsonl')]
                for p in paths:
                    if not p.is_file():continue
                    s=p.lstat()
                    if s.st_file_attributes&0x400 or s.st_nlink!=1 or s.st_size<32*1024**2:continue
                    safe(p);a=allocated(p)
                    if a<16*1024**2 or str(p) in seen:continue
                    seen.add(str(p));values.append(dict(path=str(p),episode=str(ep),bytes=s.st_size,allocated=a,expected=expected.get(str(p)),mtime_ns=s.st_mtime_ns))
            except (OSError,KeyError,ValueError):continue
    # First establish actual small-file compression, then prioritize most occupied bytes.
    values.sort(key=lambda v:(0 if 128*1024**2<=v['bytes']<=1024**3 and v['allocated']/v['bytes']>.35 else 1,-v['allocated']))
    return values
def run():
    OUT.mkdir(parents=True,exist_ok=False);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    state=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),started=time.time(),phase='planning',files=0,reclaimed_bytes=0,
        free_before=psutil.disk_usage('F:/').free,no_data_deleted=True,no_paths_changed=True,algorithm='NTFS transparent LZX',target_free_bytes=650*1024**3)
    write_json(OUT/'PROGRESS.json',state);items=candidates();write_json(OUT/'PLAN.json',dict(files=items,created=time.time()))
    state.update(phase='compressing',candidate_files=len(items),candidate_allocated_bytes=sum(v['allocated'] for v in items))
    write_json(OUT/'PROGRESS.json',state)
    for item in items:
        if (OUT/'STOP').exists() or psutil.disk_usage('F:/').free>=state['target_free_bytes']:break
        if os.path.normcase(item['episode']) in active_raw():continue
        p=safe(item['path']);s=p.stat()
        if s.st_size!=item['bytes'] or s.st_mtime_ns!=item['mtime_ns']:raise ValueError('sealed candidate changed')
        h=sha(p)
        if item['expected'] and h!=item['expected']:raise ValueError('sealed evidence hash differs')
        if os.path.normcase(item['episode']) in active_raw():continue
        old=allocated(p);state.update(current_file=str(p),updated=time.time());write_json(OUT/'PROGRESS.json',state)
        done=subprocess.run(['compact.exe','/C','/F','/Q','/EXE:LZX',str(p)],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if done.returncode:raise RuntimeError('compression failed: '+repr(done.stderr))
        after=p.stat();new=allocated(p)
        if sha(p)!=h or after.st_size!=s.st_size or after.st_mtime_ns!=s.st_mtime_ns:raise ValueError('lossless compression verification failed')
        row=dict(**item,sha256=h,allocated_before=old,allocated_after=new,reclaimed_bytes=old-new,finished=time.time(),content_length_mtime_preserved=True)
        with (OUT/'FILES.jsonl').open('ab') as f:f.write(json.dumps(row).encode()+b'\n');f.flush();os.fsync(f.fileno())
        state.update(files=state['files']+1,reclaimed_bytes=state['reclaimed_bytes']+old-new,updated=time.time(),free_now=psutil.disk_usage('F:/').free)
        write_json(OUT/'PROGRESS.json',state)
    state.update(phase='completed',finished=time.time(),free_now=psutil.disk_usage('F:/').free);write_json(OUT/'RESULT.json',state)
if __name__=='__main__':
    try:run()
    except BaseException as e:
        if OUT.exists():write_json(OUT/'FAILURE.json',dict(error=repr(e),at=time.time()))
        raise
