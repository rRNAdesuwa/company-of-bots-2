"""Undeployed Windows owned-Python job supervisor component; no game entry.

Only the exact Python and a SHA-bound local worker are created, suspended.
The returned process HANDLE is assigned to a private, unnamed, non-inheritable
job before its first instruction executes. No external PID can be adopted or
assigned through this API. Child processes inherit this same owned job with
no breakaway allowance. Timeout controls only that job and those original
HANDLES. Neither name/PID scans nor training/game processes are controlled.

This component is not independent QA, a READY gate, native authentication,
an executable diagnostic backend, or proof that a real COH2 child is compatible
with job inheritance. Caller still needs complete source/role/channel guards.
Execution waits and cleanup waits are bounded; Windows creation/query APIs
themselves cannot be preempted by this component. Keep that limitation explicit.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes as W
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import time

CODE = Path('E:/work/Programming/Promoter_Game_training/fresh_start_20261006_trial')
PYTHON = Path('C:/Users/14108/.conda/envs/Promoter_COH2/python.exe')
FILE_HELPER = CODE/'ops/reward_storage_recovery_v7.py'
FILE_HELPER_SHA = 'ca5ef21c30caa7d0bd4e41c2747989b89ad16987ca5f45982de235d9b703b917'


def require(value, reason):
    if not value: raise ValueError(reason)


class Startup(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("lpReserved", W.LPWSTR), ("lpDesktop", W.LPWSTR),
                ("lpTitle", W.LPWSTR), ("dwX", W.DWORD), ("dwY", W.DWORD),
                ("dwXSize", W.DWORD), ("dwYSize", W.DWORD), ("dwXCountChars", W.DWORD),
                ("dwYCountChars", W.DWORD), ("dwFillAttribute", W.DWORD), ("dwFlags", W.DWORD),
                ("wShowWindow", W.WORD), ("cbReserved2", W.WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", W.HANDLE), ("hStdOutput", W.HANDLE), ("hStdError", W.HANDLE)]


class ProcessInfo(ctypes.Structure):
    _fields_ = [("process", W.HANDLE), ("thread", W.HANDLE), ("pid", W.DWORD), ("tid", W.DWORD)]


class BasicLimits(ctypes.Structure):
    _fields_ = [("per_process", ctypes.c_int64), ("per_job", ctypes.c_int64),
                ("flags", W.DWORD), ("minimum_ws", ctypes.c_size_t), ("maximum_ws", ctypes.c_size_t),
                ("active_limit", W.DWORD), ("affinity", ctypes.c_size_t),
                ("priority", W.DWORD), ("scheduling", W.DWORD)]


class IOCounts(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io", IOCounts), ("process_memory", ctypes.c_size_t),
                ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class PIDList(ctypes.Structure):
    _fields_ = [("assigned", W.DWORD), ("listed", W.DWORD), ("pids", ctypes.c_size_t * 64)]


def windows_api():
    require(os.name == 'nt', 'Windows supervisor only')
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    signatures = {
        'CreateJobObjectW': (W.HANDLE, [ctypes.c_void_p, W.LPCWSTR]),
        'SetInformationJobObject': (W.BOOL, [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]),
        'QueryInformationJobObject': (W.BOOL, [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD, ctypes.c_void_p]),
        'AssignProcessToJobObject': (W.BOOL, [W.HANDLE, W.HANDLE]),
        'IsProcessInJob': (W.BOOL, [W.HANDLE, W.HANDLE, ctypes.POINTER(W.BOOL)]),
        'TerminateJobObject': (W.BOOL, [W.HANDLE, W.UINT]),
        'CreateProcessW': (W.BOOL, [W.LPCWSTR, W.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
            W.BOOL, W.DWORD, ctypes.c_void_p, W.LPCWSTR, ctypes.POINTER(Startup), ctypes.POINTER(ProcessInfo)]),
        'GetProcessTimes': (W.BOOL, [W.HANDLE, ctypes.POINTER(W.FILETIME), ctypes.POINTER(W.FILETIME),
                                     ctypes.POINTER(W.FILETIME), ctypes.POINTER(W.FILETIME)]),
        'QueryFullProcessImageNameW': (W.BOOL, [W.HANDLE, W.DWORD, W.LPWSTR, ctypes.POINTER(W.DWORD)]),
        'WaitForSingleObject': (W.DWORD, [W.HANDLE, W.DWORD]),
        'GetExitCodeProcess': (W.BOOL, [W.HANDLE, ctypes.POINTER(W.DWORD)]),
        'ResumeThread': (W.DWORD, [W.HANDLE]),
        'TerminateProcess': (W.BOOL, [W.HANDLE, W.UINT]),
        'OpenProcess': (W.HANDLE, [W.DWORD, W.BOOL, W.DWORD]),
        'CloseHandle': (W.BOOL, [W.HANDLE]),
        'CreateFileW': (W.HANDLE, [W.LPCWSTR, W.DWORD, W.DWORD, ctypes.c_void_p, W.DWORD, W.DWORD, W.HANDLE]),
    }
    for name, (restype, argtypes) in signatures.items():
        fn = getattr(k, name); fn.restype = restype; fn.argtypes = argtypes
    return k


def checked(value):
    if not value: raise ctypes.WinError(ctypes.get_last_error())
    return value


def process_creation(k, handle):
    stamps = [W.FILETIME() for _ in range(4)]
    checked(k.GetProcessTimes(handle, *(ctypes.byref(x) for x in stamps)))
    creation = (int(stamps[0].dwHighDateTime) << 32) | int(stamps[0].dwLowDateTime)
    return creation


def process_identity(k, handle):
    creation = process_creation(k, handle)
    image = ctypes.create_unicode_buffer(32768); size = W.DWORD(len(image))
    checked(k.QueryFullProcessImageNameW(handle, 0, image, ctypes.byref(size)))
    return dict(creation_filetime=creation, create_time=creation/10000000-11644473600,
                executable=image.value)


def job_members(k, job):
    value = PIDList()
    checked(k.QueryInformationJobObject(job, 3, ctypes.byref(value), ctypes.sizeof(value), None))
    require(value.listed <= 64 and value.assigned == value.listed, 'bounded complete job PID list required')
    return [int(value.pids[i]) for i in range(value.listed)]


def observe_job_members(k, job, *, root_creation):
    """Read exact original-job membership and current identity without adoption.

    Console hosts can be real additional job members. Retain them explicitly;
    do not equate number of Python workers with the complete OS lifetime.
    An exited process may no longer answer image/argv queries. In that case its
    signalled original HANDLE/creation FILETIME proves closure; identity is not
    reconstituted from a requested argv. No outside PID is controlled here.
    """
    import psutil
    records=[]
    for pid in job_members(k,job):
        h=k.OpenProcess(0x1000|0x100000,False,pid)
        if not h:
            require(pid not in job_members(k,job), 'listed owned member unqueryable while still active')
            records.append(dict(pid=pid, already_gone_from_original_job=True, identity='UNKNOWN_EXITED'))
            continue
        try:
            in_job=W.BOOL();checked(k.IsProcessInJob(h,job,ctypes.byref(in_job)))
            creation=process_creation(k,h)
            require(bool(in_job.value) and creation >= root_creation, 'job member HANDLE/source lifetime mismatch')
            if k.WaitForSingleObject(h,0)==0:
                records.append(dict(pid=pid,creation_filetime=creation,
                    original_HANDLE_signalled=True, identity='UNKNOWN_EXITED',original_job_membership_verified=True))
                continue
            identity=process_identity(k,h)
            row=dict(pid=pid,**identity,original_job_membership_verified=True)
            try:
                p=psutil.Process(pid)
                require(abs(p.create_time()-identity['create_time'])<.001,'PID reuse during job member observation')
                row.update(name=p.name(),argv=p.cmdline(),parent_pid=p.ppid())
            except (psutil.NoSuchProcess,psutil.AccessDenied) as error:
                row.update(argv='UNKNOWN',argv_query_error=type(error).__name__)
            records.append(row)
        finally:checked(k.CloseHandle(h))
    return records


def run_owned_python_budget(worker, *, worker_sha256, arguments=(), budget_seconds,
                            cleanup_seconds=5.0):
    """Component API, not a deployed entry. Caller supplies an already reviewed worker.

    HOLD a read-only, no-write/no-delete worker file HANDLE for the whole lifetime.
    The source must be under this trial code tree. The Python path is fixed.
    No `-c`, arbitrary executable, existing PID, shell or breakaway flags allowed.
    Return a failed status on timeout even when kernel cleanup is complete.
    """
    require(type(budget_seconds) in (int, float) and math.isfinite(budget_seconds)
            and .2 <= budget_seconds <= 240, 'bounded finite execution budget')
    require(type(cleanup_seconds) in (int, float) and math.isfinite(cleanup_seconds)
            and .2 <= cleanup_seconds <= 10, 'bounded finite cleanup wait')
    require(type(worker_sha256) is str and len(worker_sha256) == 64 and
            all(x in '0123456789abcdef' for x in worker_sha256), 'explicit worker source SHA')
    require(type(arguments) in (tuple, list) and all(type(x) is str and '\0' not in x for x in arguments),
            'literal worker arguments required')
    require(hashlib.sha256(FILE_HELPER.read_bytes()).hexdigest() == FILE_HELPER_SHA, 'file helper source changed')
    spec = importlib.util.spec_from_file_location('owned_budget_file_helpers', FILE_HELPER)
    files = importlib.util.module_from_spec(spec); spec.loader.exec_module(files)
    requested_worker=Path(worker).resolve()
    require(requested_worker.is_relative_to(CODE.resolve()),'worker outside current trial source tree')
    worker = files.safe_path(requested_worker, CODE)
    require(worker.suffix == '.py', 'explicit local Python worker required')
    k, fk = windows_api(), files.kernel_api()
    source = k.CreateFileW(str(worker), 0x80000000, 1, None, 3, 0x80, None)
    require(source not in (None, ctypes.c_void_p(-1).value), 'original no-write/delete worker HANDLE')
    job, pi, assigned, resumed = None, ProcessInfo(), False, False
    result = dict(schema='owned_python_job_budget_candidate_v3', native_game_launch_count=0,
                  independent_QA=False, SOURCE_READY=False, diagnostic_backend_verified=False,
                  operation_creation_and_queries_not_preemptible=True, events=[])
    begin = time.monotonic(); deadline = begin + float(budget_seconds)
    try:
        file_before = files.file_info(fk, source, worker)
        require(file_before['links'] == file_before['standard_links'] == 1 and not file_before['reparse']
                and not file_before['delete_pending'] and 0 < file_before['bytes'] <= 1024**2,
                'bounded single original worker source')
        digest, size, _ = files.handle_hash(fk, source, file_before['bytes'], collect=False)
        require(digest == worker_sha256 and files.file_info(fk, source, worker) == file_before, 'worker source pin changed')
        result['worker'] = dict(path=str(worker), sha256=digest, file=file_before)
        job = checked(k.CreateJobObjectW(None, None))
        limits = ExtendedLimits(); limits.basic.flags = 0x2000  # KILL_ON_JOB_CLOSE; no breakaway flags.
        checked(k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        result['events'].append('private_non_inherited_job_created')
        argv = [str(PYTHON.resolve()), '-B', str(worker), *arguments]
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
        startup = Startup(); startup.cb = ctypes.sizeof(startup)
        checked(k.CreateProcessW(argv[0], command, None, None, False, 0x4 | 0x08000000,
                                None, str(worker.parent), ctypes.byref(startup), ctypes.byref(pi)))
        result['events'].append('created_suspended_no_inherited_handles')
        identity = process_identity(k, pi.process)
        require(Path(identity['executable']).resolve() == PYTHON.resolve(), 'new HANDLE Python image mismatch')
        result['process'] = dict(pid=int(pi.pid), thread_id=int(pi.tid), argv_requested=argv, **identity)
        checked(k.AssignProcessToJobObject(job, pi.process)); assigned = True
        in_job = W.BOOL(); checked(k.IsProcessInJob(pi.process, job, ctypes.byref(in_job)))
        require(bool(in_job.value) and job_members(k, job) == [int(pi.pid)], 'original suspended process job identity')
        result['events'].append('assigned_and_membership_verified_before_resume')
        require(time.monotonic() < deadline, 'creation exhausted execution budget before resume')
        require(k.ResumeThread(pi.thread) == 1, 'original primary thread suspend count')
        resumed = True; result['events'].append('resumed_original_primary_thread_once')
        import psutil
        live = psutil.Process(int(pi.pid))
        observed_argv = live.cmdline()
        require(observed_argv == argv and abs(live.create_time()-identity['create_time']) < .001 and
                Path(live.exe()).resolve() == PYTHON.resolve(), 'actual worker PID/birth/Python/argv mismatch')
        result['process']['argv_observed'] = observed_argv
        result['process']['actual_identity_verified_after_resume'] = True
        wait_ms = max(0, math.ceil((deadline - time.monotonic()) * 1000))
        wait = k.WaitForSingleObject(pi.process, wait_ms)
        require(wait in (0, 258), 'original process HANDLE wait failed')
        result['initial_members_after_process_wait']=job_members(k,job)
        # V2 actual fixtures observed the system-owned console host between
        # Python exit and natural console-host exit. Permit a bounded natural
        # settle within the ORIGINAL execution deadline; do not extend budget,
        # ignore live members, retry a worker, or reinterpret stale PID counts.
        if wait==0:
            settle_deadline=min(deadline,time.monotonic()+.25)
            while job_members(k,job) and time.monotonic()<settle_deadline:
                time.sleep(.01)
        members_before_cleanup = job_members(k, job)
        result.update(wait_result=int(wait), members_before_cleanup=members_before_cleanup,
                      owned_member_identities=observe_job_members(k,job,root_creation=identity['creation_filetime']),
                      timed_out=(wait == 258), residual_descendants_after_worker_exit=(wait == 0 and bool(members_before_cleanup)))
        # The same original HANDLE, creation FILETIME and image still identify
        # the child. Terminate only this newly created private job.
        # QueryFullProcessImageNameW on an exited Python process actually
        # returned WinError31 in the retained V1 tests. Keep the original HANDLE
        # and exact creation FILETIME; don't invent a current image after exit.
        require(process_creation(k,pi.process)==identity['creation_filetime'],'original HANDLE creation changed')
        if wait==258:
            require(process_identity(k,pi.process)==identity,'live original HANDLE identity changed')
        else:
            result['post_exit_current_executable']='UNKNOWN_EXITED'
            result['post_exit_creation_verified_on_original_HANDLE']=True
        if members_before_cleanup:
            checked(k.TerminateJobObject(job, 0xE0000001))
            result['events'].append('terminated_only_original_owned_job')
        close_deadline = time.monotonic() + float(cleanup_seconds)
        require(k.WaitForSingleObject(pi.process, math.ceil(float(cleanup_seconds)*1000)) == 0,
                'original worker did not close within cleanup wait')
        while job_members(k, job) and time.monotonic() < close_deadline:
            time.sleep(.02)
        require(job_members(k, job) == [], 'owned job still has active descendants')
        exit_code = W.DWORD(); checked(k.GetExitCodeProcess(pi.process, ctypes.byref(exit_code)))
        require(files.file_info(fk, source, worker) == file_before, 'held worker source changed')
        result.update(exit_code=int(exit_code.value), all_owned_job_members_gone=True,
                      process_signal_verified_on_original_HANDLE=True,
                      source_identity_held_stable=True, elapsed_seconds=time.monotonic()-begin)
        result['status'] = ('FAILED_TIMEOUT_CLOSED' if result['timed_out'] else
                            'FAILED_RESIDUAL_DESCENDANTS_CLOSED' if result['residual_descendants_after_worker_exit'] else
                            'FAILED_WORKER_EXIT_CLOSED' if exit_code.value != 0 else 'OWNED_PYTHON_FIXTURE_CLOSED')
    finally:
        # If a pre-resume failure occurs, the original suspended HANDLE is the
        # only eligible unassigned process; never scan or adopt any external PID.
        cleanup_errors = []
        try:
            if pi.process and k.WaitForSingleObject(pi.process, 0) == 258:
                if assigned and job: checked(k.TerminateJobObject(job, 0xE0000002))
                else: checked(k.TerminateProcess(pi.process, 0xE0000002))
                require(k.WaitForSingleObject(pi.process, math.ceil(float(cleanup_seconds)*1000)) == 0,
                        'failed lifetime original HANDLE did not close')
        except Exception as error:
            cleanup_errors.append(repr(error))
        # Always attempt every original HANDLE close even if a prior shutdown
        # or close fails. KILL_ON_JOB_CLOSE contains residual descendants.
        for original in (job, pi.thread, pi.process, source):
            if original:
                try: checked(k.CloseHandle(original))
                except Exception as error: cleanup_errors.append(repr(error))
        require(not cleanup_errors, 'original HANDLE cleanup errors: ' + repr(cleanup_errors))
        result['original_job_process_thread_source_HANDLES_closed'] = True
    return result
