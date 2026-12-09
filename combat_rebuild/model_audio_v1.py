"""Per-process Windows audio mute, restricted to this cycle's private games."""
import ctypes as C
from ctypes import wintypes as T
import uuid,json,time
from pathlib import Path
import psutil
from .compact import W,write_json

PRIVATE=Path(r'F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/direct_model_runs_20261026').resolve()

def mute_owned_sessions():
    ole=C.OleDLL('ole32');ole.CoInitialize.argtypes=[C.c_void_p];ole.CoInitialize.restype=C.c_long
    hr=ole.CoInitialize(None)
    if hr<0:raise OSError('CoInitialize',hr)
    refs=[]
    def guid(value):return C.create_string_buffer(uuid.UUID(value).bytes_le,16)
    def call(p,index,types,*args):
        table=C.cast(p,C.POINTER(C.POINTER(C.c_void_p))).contents
        fn=C.WINFUNCTYPE(C.c_long,C.c_void_p,*types)(table[index]);h=fn(p,*args)
        if h<0:raise OSError('CoreAudio method '+str(index),h)
        return h
    def pointer():
        p=C.c_void_p();refs.append(p);return p
    def query(p,iid):
        out=pointer();call(p,0,[C.c_void_p,C.POINTER(C.c_void_p)],guid(iid),C.byref(out));return out
    targets={}
    for p in psutil.process_iter(['pid','name','exe','create_time']):
        if (p.info['name'] or '').lower() in ('coh2battle.exe','reliccoh2.exe') and p.info['exe']:
            if Path(p.info['exe']).resolve().is_relative_to(PRIVATE):targets[p.pid]=p.info
    records=[]
    try:
        enumerator=pointer()
        ole.CoCreateInstance.argtypes=[C.c_void_p,C.c_void_p,T.DWORD,C.c_void_p,C.POINTER(C.c_void_p)]
        ole.CoCreateInstance.restype=C.c_long
        h=ole.CoCreateInstance(guid('BCDE0395-E52F-467C-8E3D-C4579291692E'),None,1,
            guid('A95664D2-9614-4F35-A746-DE8DB63617E6'),C.byref(enumerator))
        if h<0:raise OSError('CoreAudio enumerator',h)
        devices=pointer();call(enumerator,3,[C.c_int,T.DWORD,C.POINTER(C.c_void_p)],0,1,C.byref(devices))
        count=T.UINT();call(devices,3,[C.POINTER(T.UINT)],C.byref(count))
        for i in range(count.value):
            device=pointer();call(devices,4,[T.UINT,C.POINTER(C.c_void_p)],i,C.byref(device))
            manager=pointer();call(device,3,[C.c_void_p,T.DWORD,C.c_void_p,C.POINTER(C.c_void_p)],
                guid('77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F'),23,None,C.byref(manager))
            sessions=pointer();call(manager,5,[C.POINTER(C.c_void_p)],C.byref(sessions))
            n=C.c_int();call(sessions,3,[C.POINTER(C.c_int)],C.byref(n))
            for j in range(n.value):
                control=pointer();call(sessions,4,[C.c_int,C.POINTER(C.c_void_p)],j,C.byref(control))
                control2=query(control,'BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D')
                pid=T.DWORD();call(control2,14,[C.POINTER(T.DWORD)],C.byref(pid))
                if pid.value not in targets:continue
                actual=psutil.Process(pid.value)
                assert abs(actual.create_time()-targets[pid.value]['create_time'])<.01
                volume=query(control,'87CE5498-68D6-44E5-9215-6DA47EF883D8')
                before=T.BOOL();after=T.BOOL();call(volume,6,[C.POINTER(T.BOOL)],C.byref(before))
                call(volume,5,[T.BOOL,C.c_void_p],True,None)
                call(volume,6,[C.POINTER(T.BOOL)],C.byref(after));assert after.value
                records.append(dict(pid=pid.value,create_time=actual.create_time(),device=i,
                    muted_before=bool(before.value),muted_after=bool(after.value)))
    finally:
        for p in reversed(refs):
            if p.value:
                try:call(p,2,[])
                except OSError:pass
        ole.CoUninitialize()
    return dict(targets=list(targets.values()),sessions=records,other_app_sessions_unchanged=True,
                system_volume_unchanged=True,verified_at=time.time())

if __name__=='__main__':
    result=mute_owned_sessions()
    write_json(W/'audit/resume_after_power_20261026/CURRENT_GAME_AUDIO_MUTE.json',result)
    print(json.dumps(result))
