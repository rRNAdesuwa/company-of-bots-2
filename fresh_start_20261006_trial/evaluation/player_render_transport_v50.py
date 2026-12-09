"""Private UI diagnostic transport. The frozen session transport is unchanged."""
from pathlib import Path
import ctypes
import json
import os
import time
import uuid


def set_private_ui_trace(pid, create_time, output, *, enabled, pipe_prefix):
    import msvcrt
    import psutil
    from promoter_coh2.session_backend import control_pipe_name
    output=Path(output).resolve()
    if (output.parent.name not in ('diagnostics','formal_v50') or not output.name.startswith('player_view_v23_')):
        raise ValueError('UI trace requires a newly owned private diagnostic')
    process=psutil.Process(pid)
    if process.create_time()!=create_time or not Path(process.exe()).resolve().is_relative_to(output/'physical_instance'):
        raise ValueError('private native lifetime/path identity mismatch')
    if type(enabled) is not bool:
        raise TypeError('explicit UI trace boolean required')
    token=uuid.uuid4().hex
    command=dict(cmd='player_ui_trace',enabled=enabled,control_receipt_token=token)
    if enabled:
        root=output/'native_logs';root.mkdir(exist_ok=True)
        command['log_root']=root.as_posix()
    payload=(json.dumps(command,separators=(',',':'))+'\n').encode('utf8')
    if len(payload)>4095:raise ValueError('native command exceeds one message')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    peek=kernel.PeekNamedPipe
    peek.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong),ctypes.c_void_p]
    peek.restype=ctypes.c_int
    deadline=time.monotonic()+4
    # One command, one token. Opening a temporarily busy pipe is not a game retry.
    while True:
        if process.create_time()!=create_time:raise ValueError('private PID reused')
        try:
            fd=os.open(control_pipe_name(pid,pipe_prefix=pipe_prefix),os.O_RDWR|os.O_BINARY)
            break
        except OSError as error:
            if getattr(error,'winerror',None) not in (2,231) or time.monotonic()>=deadline:raise
            time.sleep(.02)
    try:
        if os.write(fd,payload)!=len(payload):raise RuntimeError('incomplete private command write')
        reply=bytearray()
        while time.monotonic()<deadline:
            available=ctypes.c_ulong()
            if not peek(msvcrt.get_osfhandle(fd),None,0,None,ctypes.byref(available),None):
                raise ctypes.WinError(ctypes.get_last_error())
            if available.value:
                reply.extend(os.read(fd,min(available.value,4096-len(reply))))
                if len(reply)>=4096:raise RuntimeError('private receipt exceeds budget')
                if b'\n' in reply:break
            time.sleep(.005)
        if b'\n' not in reply:raise TimeoutError('private UI trace receipt deadline')
        ack=json.loads(reply.decode('utf8'))
        if (ack.get('protocol')!='native-control-receipt-v2' or ack.get('pid')!=pid or
            ack.get('token')!=token or ack.get('cmd')!='player_ui_trace' or ack.get('applied') is not True or
            ack.get('player_ui_trace_enabled') is not enabled):
            raise RuntimeError('private UI trace receipt/state mismatch')
        receipt=dict(at=time.time(),request=command,ack=ack)
        with (output/'control_receipts.jsonl').open('a',encoding='utf8') as stream:
            stream.write(json.dumps(receipt,separators=(',',':'))+'\n')
        return receipt
    finally:os.close(fd)
