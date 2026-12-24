"""PID-scoped Windows message used only to pass COH2's load-complete gate."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os


WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
VK_SPACE = 0x20
VK_PAUSE = 0x13
SW_HIDE = 0


def hide_process_windows(pid: int, desktop_handle: int | None = None) -> tuple[int, ...]:
    """Hide every top-level window owned by exactly ``pid``.

    The native runner also forces COH2's ``-window`` launch option and disables
    rendering through the reviewed bridge.  Repeating this PID-scoped helper
    covers the short interval before the graphics hook is installed and any
    top-level window that the engine recreates during initialization.
    """

    if os.name != "nt" or int(pid) <= 0:
        return ()
    user32 = ctypes.windll.user32
    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    hidden: list[int] = []

    @enum_proc_type
    def collect(hwnd: int, _parameter: int) -> bool:
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if int(owner.value) != int(pid):
            return True
        if user32.ShowWindow(hwnd, SW_HIDE):
            hidden.append(int(hwnd))
        return True

    if desktop_handle is None:
        user32.EnumWindows(collect, 0)
    else:
        user32.EnumDesktopWindows.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPARAM]
        user32.EnumDesktopWindows.restype = wintypes.BOOL
        ctypes.set_last_error(0)
        if not user32.EnumDesktopWindows(wintypes.HANDLE(desktop_handle),
                                         ctypes.cast(collect, ctypes.c_void_p), 0):
            error = ctypes.get_last_error()
            if error:
                raise ctypes.WinError(error)
    return tuple(hidden)


def _post_key_to_process(
    pid: int, virtual_key: int, desktop_handle: int | None = None
) -> int | None:
    if os.name != "nt" or int(pid) <= 0:
        return None
    user32 = ctypes.windll.user32
    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    windows: list[dict] = []

    @enum_proc_type
    def collect(hwnd: int, _parameter: int) -> bool:
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if int(owner.value) != int(pid):
            return True
        kind = ctypes.create_unicode_buffer(256)
        rect = wintypes.RECT()
        user32.GetClassNameW(hwnd, kind, len(kind))
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        windows.append({"hwnd": int(hwnd), "window_class": kind.value,
                        "width": rect.right-rect.left, "height": rect.bottom-rect.top})
        return True

    if desktop_handle is None:
        user32.EnumWindows(collect, 0)
    else:
        user32.EnumDesktopWindows.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPARAM]
        user32.EnumDesktopWindows.restype = wintypes.BOOL
        ctypes.set_last_error(0)
        if not user32.EnumDesktopWindows(wintypes.HANDLE(desktop_handle),
                                         ctypes.cast(collect, ctypes.c_void_p), 0):
            error = ctypes.get_last_error()
            if error:
                raise ctypes.WinError(error)
    hwnd = select_game_window(windows)
    if hwnd is None:
        return None
    owner = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
    if int(owner.value) != int(pid):
        return None
    scan = int(user32.MapVirtualKeyW(int(virtual_key), 0))
    down, up = key_message_lparams(scan)
    if not user32.PostMessageW(hwnd, WM_KEYDOWN, int(virtual_key), down):
        return None
    if not user32.PostMessageW(hwnd, WM_KEYUP, int(virtual_key), up):
        return None
    return hwnd


def post_space_to_process(pid: int, desktop_handle: int | None = None) -> int | None:
    """Post Space to the titled top-level window owned by exactly ``pid``.

    This is not a gameplay input backend.  It is called only while the world
    tick is frozen at the load-complete "Press any key" gate, and returns the
    HWND used so the runner can record provenance.
    """

    return _post_key_to_process(pid, VK_SPACE, desktop_handle)


def post_pause_to_process(pid: int, desktop_handle: int | None = None) -> int | None:
    """Toggle COH2's local pause state for exactly ``pid`` without focusing it."""

    return _post_key_to_process(pid, VK_PAUSE, desktop_handle)


def key_message_lparams(scan: int) -> tuple[int, int]:
    """Win32 repeat count, scan code, previous state and transition bits."""
    return ((int(scan) & 0xff) << 16) | 1, ((int(scan) & 0xff) << 16) | 0xC0000001


def mission_started(path, launched_at):
    """A current mission log ends loading input; absent/stale logs are unknown."""
    try:
        if path.stat().st_mtime < launched_at:
            return False
        with path.open('rb') as f:
            f.seek(max(0, path.stat().st_size-65536))
            return b'GAME -- Starting mission:' in f.read()
    except OSError:
        return False

GAME_WINDOW_CLASS = "Plat::Window {DB3DC0D7-BBA3-4d06-BCD8-40CD448B4AE3}"
def select_game_window(windows):
    """Unique known game class with a usable client area; unknown fails closed."""
    candidates = [w['hwnd'] for w in windows
                  if w.get('window_class') == GAME_WINDOW_CLASS
                  and w.get('width', 0) >= 64 and w.get('height', 0) >= 64]
    return candidates[0] if len(candidates) == 1 else None
