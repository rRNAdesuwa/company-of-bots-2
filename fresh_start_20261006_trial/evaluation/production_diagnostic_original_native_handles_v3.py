"""Source-only private launcher clone retaining the original creation HANDLES.
No creation on import; no external PID adoption; no production globals modified.
The caller must pin native_process/adapter and authenticate private sources/argv.
An outer owned-Python supervisor is still required to bound a blocked caller.
"""
import ctypes
from pathlib import Path
import time
import math
import copy
from types import FunctionType
from . import production_diagnostic_owned_job_candidate_v3 as owned

def clone(function, **changes):
    result=FunctionType(function.__code__,dict(function.__globals__,**changes),
                        function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=dict(function.__kwdefaults__ or {})
    return result

class OriginalNativeHandles:
    def __init__(self, executable, expected_arguments):
        self.executable=Path(executable).resolve()
        self.expected_arguments=list(expected_arguments)
        self.k=owned.windows_api();self.job=None;self.process=None;self.thread=None
        self.pid=None;self.identity=None;self.admitted=False;self.close_receipt=None

    def private_launcher(self,native):
        """Clone launch_suspended before creation, never mutate native globals."""
        original_create=native._CreateProcessW
        original_close=native._CloseHandle
        owner=self
        def create(*arguments):
            owned.require(owner.close_receipt is None,"closed owner cannot create a native lifetime")
            owned.require(not owner.admitted,"one native creation attempt only")
            owned.require(Path(arguments[0]).resolve()==owner.executable,"private native executable changed")
            owner.admitted=True
            owner.job=owned.checked(owner.k.CreateJobObjectW(None,None))
            limits=owned.ExtendedLimits();limits.basic.flags=0x2000
            owned.checked(owner.k.SetInformationJobObject(owner.job,9,ctypes.byref(limits),ctypes.sizeof(limits)))
            success=original_create(*arguments)
            if not success:return success
            pi=arguments[-1]._obj
            # Capture immediately after CreateProcessW and before any later
            # bridge/injection/adapter operation can fail or return a PID view.
            owner.process=pi.hProcess;owner.thread=pi.hThread;owner.pid=int(pi.dwProcessId)
            owner.identity=owned.process_identity(owner.k,owner.process)
            owned.require(Path(owner.identity['executable']).resolve()==owner.executable,
                          "creation HANDLE image mismatch")
            owned.checked(owner.k.AssignProcessToJobObject(owner.job,owner.process))
            membership=owned.W.BOOL()
            owned.checked(owner.k.IsProcessInJob(owner.process,owner.job,ctypes.byref(membership)))
            owned.require(bool(membership.value),"original creation HANDLE not in private job")
            return success
        def close(handle):
            if handle in (owner.process,owner.thread) and handle is not None:return True
            return original_close(handle)
        private=clone(native.launch_suspended,_CreateProcessW=create,_CloseHandle=close)
        def launch(executable,arguments,**kwargs):
            owned.require(owner.close_receipt is None,"closed owner cannot create a native lifetime")
            owned.require(Path(executable).resolve()==owner.executable and list(arguments)==owner.expected_arguments,
                          "reviewed private native argv mismatch before creation")
            owned.require(isinstance(kwargs.get('desktop_name'),str) and
                          kwargs['desktop_name'].startswith('WinSta0\\PromoterCoh2_'),
                          "isolated desktop creation-HANDLE branch required")
            return private(executable,arguments,**kwargs)
        return launch

    def authenticate(self):
        owned.require(self.process is not None and self.identity is not None,"original creation HANDLE unknown")
        owned.require(self.k.WaitForSingleObject(self.process,0)==258,"original native HANDLE no longer live")
        owned.require(owned.process_identity(self.k,self.process)==self.identity,"original native HANDLE changed")
        membership=owned.W.BOOL();owned.checked(self.k.IsProcessInJob(self.process,self.job,ctypes.byref(membership)))
        owned.require(bool(membership.value),"original native job membership changed")
        return dict(pid=self.pid,**self.identity,OS_original_creation_HANDLE_verified=True,
                    original_private_job_membership_verified=True)

    def close(self, cleanup_seconds=20):
        """Controls only the original created job/process, closes every HANDLE."""
        owned.require(type(cleanup_seconds) in (int,float) and math.isfinite(cleanup_seconds) and
                      0 < cleanup_seconds <= 30,"finite cleanup wait in (0,30] required")
        if self.close_receipt is not None:
            owned.require(not self.close_receipt['errors'],
                          "permanent original native closure failure: "+repr(self.close_receipt['errors']))
            return copy.deepcopy(self.close_receipt)
        errors=[];native_signalled=self.process is None;empty=False
        try:
            if self.process is not None and self.k.WaitForSingleObject(self.process,0)==258:
                # Assignment failure can leave the original suspended process
                # outside our job. This exact original HANDLE is still ours.
                owned.checked(self.k.TerminateProcess(self.process,2))
            if self.job is not None:
                owned.checked(self.k.TerminateJobObject(self.job,2))
            if self.process is not None:
                native_signalled=self.k.WaitForSingleObject(self.process,int(cleanup_seconds*1000))==0
                owned.require(native_signalled,"original native HANDLE not signalled")
                owned.require(owned.process_creation(self.k,self.process)==self.identity['creation_filetime'],
                              "original exited HANDLE creation changed")
            if self.job is not None:
                deadline=time.monotonic()+cleanup_seconds
                while owned.job_members(self.k,self.job) and time.monotonic()<deadline:time.sleep(.05)
                empty=not owned.job_members(self.k,self.job)
                owned.require(empty,"private native job still has members")
            else:empty=True
        except BaseException as exc:errors.append(repr(exc))
        finally:
            for name in ('thread','process','job'):
                handle=getattr(self,name)
                if handle is not None:
                    try:owned.checked(self.k.CloseHandle(handle));setattr(self,name,None)
                    except BaseException as exc:errors.append(name+': '+repr(exc))
        self.close_receipt=dict(original_native_HANDLE_signalled=native_signalled,
            private_job_empty=empty,all_original_HANDLES_closed=not errors,errors=errors,
            native_identity=self.identity,native_pid=self.pid,admitted_once=self.admitted)
        owned.require(not errors,"original native cleanup failed: "+repr(errors))
        return copy.deepcopy(self.close_receipt)
