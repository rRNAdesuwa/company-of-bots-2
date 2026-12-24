"""Minimal Windows process/injection helpers for an owned COH2 process.

The module supports both a suspended direct launch and exact-PID adoption of a
Steam-created process. Callers retain creation-time and executable identity so
injection and shutdown cannot drift onto another process.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import psutil
from .external_process import external_environment, system_dll_search


IS_WINDOWS = os.name == "nt"
CREATE_SUSPENDED = int(getattr(subprocess, "CREATE_SUSPENDED", 0x00000004))

if IS_WINDOWS:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _OpenProcess = _kernel32.OpenProcess
    _OpenProcess.restype = wintypes.HANDLE
    _OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _VirtualAllocEx = _kernel32.VirtualAllocEx
    _VirtualAllocEx.restype = wintypes.LPVOID
    _VirtualAllocEx.argtypes = [wintypes.HANDLE, wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    _VirtualFreeEx = _kernel32.VirtualFreeEx
    _VirtualFreeEx.restype = wintypes.BOOL
    _VirtualFreeEx.argtypes = [wintypes.HANDLE, wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD]
    _WriteProcessMemory = _kernel32.WriteProcessMemory
    _WriteProcessMemory.restype = wintypes.BOOL
    _WriteProcessMemory.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.LPCVOID,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _GetModuleHandleW = _kernel32.GetModuleHandleW
    _GetModuleHandleW.restype = wintypes.HMODULE
    _GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _GetProcAddress = _kernel32.GetProcAddress
    _GetProcAddress.restype = ctypes.c_void_p
    _GetProcAddress.argtypes = [wintypes.HMODULE, wintypes.LPCSTR]
    _CreateRemoteThread = _kernel32.CreateRemoteThread
    _CreateRemoteThread.restype = wintypes.HANDLE
    _CreateRemoteThread.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        ctypes.c_size_t,
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPVOID,
    ]
    _WaitForSingleObject = _kernel32.WaitForSingleObject
    _WaitForSingleObject.restype = wintypes.DWORD
    _WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _GetExitCodeThread = _kernel32.GetExitCodeThread
    _GetExitCodeThread.restype = wintypes.BOOL
    _GetExitCodeThread.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.restype = wintypes.BOOL
    _OpenThread = _kernel32.OpenThread
    _OpenThread.restype = wintypes.HANDLE
    _OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _GetThreadTimes = _kernel32.GetThreadTimes
    _GetThreadTimes.restype = wintypes.BOOL
    _GetThreadTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    ]
    _CloseHandle.argtypes = [wintypes.HANDLE]
    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR), ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD), ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                    ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]

    _CreateProcessW = _kernel32.CreateProcessW
    _CreateProcessW.restype = wintypes.BOOL
    _CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD,
        ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(_STARTUPINFOW),
        ctypes.POINTER(_PROCESS_INFORMATION)]
    _TerminateProcess = _kernel32.TerminateProcess
    _TerminateProcess.restype = wintypes.BOOL
    _TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]


_PROCESS_ACCESS = 0x0002 | 0x0400 | 0x0008 | 0x0020 | 0x0010
_MEM_COMMIT = 0x1000
_MEM_RESERVE = 0x2000
_MEM_RELEASE = 0x8000
_PAGE_READWRITE = 0x04
_WAIT_OBJECT_0 = 0
_THREAD_QUERY_LIMITED_INFORMATION = 0x0800


class AdoptedProcess:
    """Small ``Popen``-compatible view of a newly Steam-created process.

    It records creation time at adoption and refuses mutations after PID reuse.
    Steam remains the creator; the adapter owns only the exact PID returned by
    its fresh App 231430 launch request.
    """

    def __init__(self, pid: int, create_time: float) -> None:
        self.pid = int(pid)
        self.create_time = float(create_time)
        self.returncode: int | None = None

    def _process(self) -> psutil.Process:
        process = psutil.Process(self.pid)
        if abs(float(process.create_time()) - self.create_time) > 0.01:
            raise RuntimeError("owned Steam PID creation time no longer matches")
        return process

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        try:
            process = self._process()
            if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                return None
        except psutil.NoSuchProcess:
            pass
        self.returncode = 0
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        try:
            result = self._process().wait(timeout=timeout)
        except psutil.TimeoutExpired as exc:
            raise subprocess.TimeoutExpired(str(self.pid), timeout) from exc
        self.returncode = int(result or 0)
        return self.returncode

    def terminate(self) -> None:
        self._process().terminate()

    def kill(self) -> None:
        self._process().kill()


def oldest_thread_id(pid: int) -> int:
    """Return the earliest-created accessible thread in an owned process."""

    if not IS_WINDOWS:
        raise OSError("native COH2 thread inspection is Windows-only")
    try:
        thread_ids = [int(item.id) for item in psutil.Process(int(pid)).threads()]
    except (psutil.Error, OSError) as exc:
        raise OSError(f"cannot enumerate owned process {pid} threads: {exc}") from exc
    candidates: list[tuple[int, int]] = []
    for thread_id in thread_ids:
        handle = _OpenThread(_THREAD_QUERY_LIMITED_INFORMATION, False, thread_id)
        if not handle:
            continue
        try:
            created = wintypes.FILETIME()
            exited = wintypes.FILETIME()
            kernel = wintypes.FILETIME()
            user = wintypes.FILETIME()
            if not _GetThreadTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(exited),
                ctypes.byref(kernel),
                ctypes.byref(user),
            ):
                continue
            created_value = (int(created.dwHighDateTime) << 32) | int(
                created.dwLowDateTime
            )
            candidates.append((created_value, thread_id))
        finally:
            _CloseHandle(handle)
    if not candidates:
        raise RuntimeError(f"no accessible thread creation evidence for owned process {pid}")
    candidates.sort()
    return int(candidates[0][1])


def launch_suspended(
    executable: Path,
    arguments: tuple[str, ...],
    *,
    environment: dict[str, str] | None = None,
    desktop_name: str | None = None,
) -> subprocess.Popen | AdoptedProcess:
    if not IS_WINDOWS:
        raise OSError("native COH2 launch is Windows-only")
    executable = executable.resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    env = os.environ.copy()
    env.update({str(key): str(value) for key, value in (environment or {}).items()})
    flags = CREATE_SUSPENDED | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    if desktop_name is not None:
        if not desktop_name.startswith("WinSta0\\PromoterCoh2_"):
            raise ValueError("unreviewed native desktop name")
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(
            [str(executable), *arguments]))
        clean_env = external_environment(env)
        block = ctypes.create_unicode_buffer(
            "\0".join(f"{key}={value}" for key, value in
                      sorted(clean_env.items(), key=lambda item: item[0].casefold())) + "\0\0"
        )
        startup = _STARTUPINFOW()
        startup.cb = ctypes.sizeof(startup)
        startup.lpDesktop = desktop_name
        information = _PROCESS_INFORMATION()
        with system_dll_search():
            created = _CreateProcessW(str(executable), command, None, None, False,
                flags | 0x00000400, ctypes.cast(block, ctypes.c_void_p),
                str(executable.parent), ctypes.byref(startup),
                ctypes.byref(information))
        if not created:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            for attempt in range(20):
                try:
                    process = psutil.Process(int(information.dwProcessId))
                    return AdoptedProcess(process.pid, process.create_time())
                except psutil.NoSuchProcess:
                    if attempt == 19:
                        raise
                    time.sleep(0.05)
        except BaseException:
            _TerminateProcess(information.hProcess, 1)
            raise
        finally:
            _CloseHandle(information.hThread)
            _CloseHandle(information.hProcess)
    with system_dll_search():
        return subprocess.Popen(
            [str(executable), *arguments],
            cwd=str(executable.parent),
            env=external_environment(env),
            creationflags=flags,
            close_fds=True,
        )


def suspended_primary_thread_id(pid: int) -> int:
    """Return the sole primary thread before any bridge thread is injected.

    The adapter calls this immediately after ``CREATE_SUSPENDED``.  Failing
    closed when more than one thread exists prevents guessing which engine
    thread is allowed to execute the scripted-front-end loader.
    """

    try:
        threads = psutil.Process(int(pid)).threads()
    except (psutil.Error, OSError) as exc:
        raise OSError(f"cannot inspect suspended process {pid} threads: {exc}") from exc
    if len(threads) != 1:
        raise RuntimeError(
            f"expected exactly one thread in suspended process {pid}, found {len(threads)}"
        )
    thread_id = int(threads[0].id)
    if thread_id <= 0:
        raise RuntimeError(f"invalid primary thread id for suspended process {pid}: {thread_id}")
    return thread_id


def inject_dll(pid: int, dll_path: Path, *, timeout_ms: int = 30_000) -> None:
    if not IS_WINDOWS:
        raise OSError("DLL loading is Windows-only")
    dll = dll_path.resolve()
    if not dll.is_file():
        raise FileNotFoundError(dll)
    process_handle = _OpenProcess(_PROCESS_ACCESS, False, int(pid))
    if not process_handle:
        raise ctypes.WinError(ctypes.get_last_error())
    remote = None
    try:
        raw = (str(dll) + "\0").encode("utf-16-le")
        remote = _VirtualAllocEx(
            process_handle, None, len(raw), _MEM_COMMIT | _MEM_RESERVE, _PAGE_READWRITE
        )
        if not remote:
            raise ctypes.WinError(ctypes.get_last_error())
        written = ctypes.c_size_t()
        if not _WriteProcessMemory(process_handle, remote, raw, len(raw), ctypes.byref(written)):
            raise ctypes.WinError(ctypes.get_last_error())
        if int(written.value) != len(raw):
            raise OSError(f"short remote DLL-path write: {written.value}/{len(raw)}")
        kernel = _GetModuleHandleW("kernel32.dll")
        load_library = _GetProcAddress(kernel, b"LoadLibraryW")
        if not load_library:
            raise ctypes.WinError(ctypes.get_last_error())
        thread = _CreateRemoteThread(
            process_handle, None, 0, ctypes.c_void_p(load_library), remote, 0, None
        )
        if not thread:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            wait_result = int(_WaitForSingleObject(thread, max(1, int(timeout_ms))))
            if wait_result != _WAIT_OBJECT_0:
                raise TimeoutError(f"LoadLibraryW remote thread wait result={wait_result}")
            exit_code = wintypes.DWORD()
            if not _GetExitCodeThread(thread, ctypes.byref(exit_code)):
                raise ctypes.WinError(ctypes.get_last_error())
            if int(exit_code.value) == 0:
                raise OSError("LoadLibraryW returned NULL in the owned game process")
        finally:
            _CloseHandle(thread)
    finally:
        if remote:
            _VirtualFreeEx(process_handle, remote, 0, _MEM_RELEASE)
        _CloseHandle(process_handle)


def resume_owned_process(pid: int) -> None:
    try:
        psutil.Process(int(pid)).resume()
    except (psutil.Error, OSError) as exc:
        raise OSError(f"cannot resume owned process {pid}: {exc}") from exc


def terminate_owned_process(
    pid: int,
    *,
    expected_executable: Path,
    expected_create_time: float,
    timeout: float = 10.0,
) -> None:
    """Terminate only when PID, executable and creation time still match."""

    try:
        process = psutil.Process(int(pid))
        actual_executable = Path(process.exe()).resolve()
        actual_create_time = float(process.create_time())
    except psutil.NoSuchProcess:
        return
    if str(actual_executable).casefold() != str(expected_executable.resolve()).casefold():
        raise RuntimeError("refusing to terminate: owned PID now resolves to a different executable")
    if abs(actual_create_time - float(expected_create_time)) > 0.01:
        raise RuntimeError("refusing to terminate: PID creation time no longer matches ownership record")
    process.terminate()
    try:
        process.wait(timeout=max(0.1, float(timeout)))
    except psutil.TimeoutExpired:
        process.kill()
        process.wait(timeout=max(0.1, float(timeout)))
