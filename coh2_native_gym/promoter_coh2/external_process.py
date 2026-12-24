"""Keep bundled DLLs out of external game and training processes."""
from __future__ import annotations

import ctypes
import os
import sys
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path


def external_environment(environment: dict[str, str]) -> dict[str, str]:
    result = dict(environment)
    bundle = getattr(sys, "_MEIPASS", None)
    if not bundle:
        return result
    prefix = str(Path(bundle)).replace("/", "\\").rstrip("\\").casefold()
    def bundled(entry: str) -> bool:
        entry = entry.strip('"').replace("/", "\\").rstrip("\\").casefold()
        return entry == prefix or entry.startswith(prefix + "\\")
    result["PATH"] = os.pathsep.join(p for p in result.get("PATH", "").split(os.pathsep) if not bundled(p))
    for key in list(result):
        if key.startswith("_PYI_"):
            result.pop(key)
    return result


@contextmanager
def system_dll_search():
    """Temporarily undo PyInstaller's inherited Windows DLL search directory.

    https://pyinstaller.org/en/stable/common-issues-and-pitfalls.html#launching-external-programs-from-the-frozen-application
    """
    if os.name != "nt" or not getattr(sys, "frozen", False):
        yield
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get_directory = kernel.GetDllDirectoryW
    get_directory.argtypes = [wintypes.DWORD, wintypes.LPWSTR]
    get_directory.restype = wintypes.DWORD
    set_directory = kernel.SetDllDirectoryW
    set_directory.argtypes = [wintypes.LPCWSTR]
    set_directory.restype = wintypes.BOOL
    size = get_directory(0, None)
    buffer = ctypes.create_unicode_buffer(size + 1)
    get_directory(len(buffer), buffer)
    previous = buffer.value or None
    if not set_directory(None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        if not set_directory(previous):
            raise ctypes.WinError(ctypes.get_last_error())
