"""Keep registered player capture enabled through private normal bootstrap.

Clone only this adapter instance's bootstrap globals. No shared toolchain or
formal service is changed. The sole rewritten command controls capture, never
simulation, FOW, clock, resources or opponent behavior.
"""
from pathlib import Path
from types import FunctionType,MethodType
import json
import time

def wrap_loader(loader,guard,receipt):
    def private_loader(pid,*args,**kwargs):
        original=kwargs['send_command']
        def send(target,command):
            actual=dict(command)
            if command.get('cmd')=='capture' and command.get('enabled') is False:
                guard(target)
                if set(command)!={'cmd','enabled'}:
                    raise ValueError('unreviewed bootstrap capture command')
                actual['enabled']=True
                value=original(target,actual)
                receipt(dict(at=time.time(),pid=target,requested=command,applied_request=actual,
                    capture_only=True,simulation_command_changed=False))
                return value
            return original(target,actual)
        return loader(pid,*args,**dict(kwargs,send_command=send))
    return private_loader

def install(adapter,session,create_time,output,history):
    import psutil
    root=Path(output).resolve()
    expected=(root/'physical_instance/engine/Coh2Battle.exe').resolve()
    if not root.name.startswith('player_view_v23_') or history.ready['baseline_sequence']!=0 or history.ready['baseline_failures']!=0:
        raise ValueError('private capture registration required')
    def guard(pid):
        process=psutil.Process(pid)
        if pid!=session.pid or process.create_time()!=create_time or Path(process.exe()).resolve()!=expected:
            raise ValueError('private bootstrap capture identity differs')
        history.check()
    guard(session.pid)
    original=adapter.bootstrap.__func__
    loader=original.__globals__['request_scripted_session']
    def receipt(value):
        with (root/'BOOTSTRAP_CAPTURE_CONTINUITY.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(value,separators=(',',':'))+'\n');f.flush()
    wrapped=wrap_loader(loader,guard,receipt)
    clone=FunctionType(original.__code__,dict(original.__globals__,request_scripted_session=wrapped),
        original.__name__,original.__defaults__,original.__closure__)
    adapter.bootstrap=MethodType(clone,adapter)
    return dict(installed_at=time.time(),pid=session.pid,create_time=create_time,
        scope='this exact private adapter instance',registered_baseline=history.ready,
        policy_input_added=False,simulation_command_changed=False)
