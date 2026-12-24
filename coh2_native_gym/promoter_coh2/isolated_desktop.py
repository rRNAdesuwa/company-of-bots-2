"""A per-game Windows desktop that cannot become the user's input desktop.

The desktop belongs to WinSta0 so the owned game keeps its normal graphics and
Steam IPC, but it is never switched into view.  CreateDesktop is called on a
dedicated thread because it changes that thread's desktop association.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
import threading
import uuid


_DESKTOP_ALL_ACCESS = 0x000F01FF


if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _CreateDesktopW = _user32.CreateDesktopW
    _CreateDesktopW.restype = wintypes.HANDLE
    _CreateDesktopW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR,
                                ctypes.c_void_p, wintypes.DWORD,
                                wintypes.DWORD, ctypes.c_void_p]
    _CloseDesktop = _user32.CloseDesktop
    _CloseDesktop.restype = wintypes.BOOL
    _CloseDesktop.argtypes = [wintypes.HANDLE]


@dataclass
class IsolatedDesktop:
    name: str
    handle: int
    closed: bool = False

    @property
    def startup_name(self) -> str:
        return "WinSta0\\" + self.name

    def close(self) -> None:
        if self.closed:
            return
        if not _CloseDesktop(wintypes.HANDLE(self.handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        self.closed = True


def create_isolated_desktop() -> IsolatedDesktop:
    if os.name != "nt":
        raise OSError("isolated game desktop is Windows-only")
    name = "PromoterCoh2_" + uuid.uuid4().hex
    result: list[int] = []
    errors: list[BaseException] = []

    def create() -> None:
        handle = _CreateDesktopW(name, None, None, 0, _DESKTOP_ALL_ACCESS, None)
        if handle:
            result.append(int(handle))
        else:
            errors.append(ctypes.WinError(ctypes.get_last_error()))

    thread = threading.Thread(target=create, name="promoter-isolated-desktop-create")
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    if len(result) != 1:
        raise RuntimeError("isolated desktop creation returned no handle")
    return IsolatedDesktop(name, result[0])
