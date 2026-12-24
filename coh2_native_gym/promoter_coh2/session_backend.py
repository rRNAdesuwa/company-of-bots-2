"""Strict, non-UI session bootstrap through the pinned native bridge.

No PostMessage, SendInput, pixel matching, or menu navigation is used.  The
bridge requests the engine's existing scripted-front-end loader only after the
native Steam authorization path passes the integrity guard.
"""

from __future__ import annotations

import json
import errno
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .authorization import (
    AuthorizationStatus,
    NativeAuthorizationPolicy,
    inspect_native_authorization,
)


@dataclass(frozen=True)
class SupportedBuild:
    executable_sha256: str
    pe_timestamp: int
    image_size: int
    scripted_frontend_loader_rva: int


SUPPORTED_BUILDS = {
    "568d7c64f90bb878b397f4bd7b655efa1a1a139e230c386f4c26ab378c0e8e32": SupportedBuild(
        executable_sha256="568d7c64f90bb878b397f4bd7b655efa1a1a139e230c386f4c26ab378c0e8e32",
        pe_timestamp=0x62A8E808,
        image_size=0x03537000,
        scripted_frontend_loader_rva=0x006FCFD0,
    )
}


@dataclass
class BootstrapResult:
    pid: int
    requested: bool = False
    script_loaded: bool = False
    start_called: bool = False
    render_suppressed: bool = False
    authorization: dict = field(default_factory=dict)
    failure: str = ""

    @property
    def ok(self) -> bool:
        return self.requested and self.script_loaded and self.start_called and not self.failure

    def to_dict(self) -> dict:
        return {
            "pid": self.pid,
            "requested": self.requested,
            "script_loaded": self.script_loaded,
            "start_called": self.start_called,
            "render_suppressed": self.render_suppressed,
            "authorization": self.authorization,
            "failure": self.failure,
            "ok": self.ok,
        }


def control_pipe_name(pid: int, *, pipe_prefix: str = "COH2AILAB_CTL_") -> str:
    if not pipe_prefix or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in pipe_prefix):
        raise ValueError("pipe_prefix must contain only ASCII letters, digits, '_' or '-'")
    return rf"\\.\pipe\{pipe_prefix}{int(pid)}"


_TRANSIENT_PIPE_ERRNOS = {errno.ENOENT, errno.EBUSY, errno.EAGAIN, errno.EINVAL, errno.EPIPE}
_TRANSIENT_PIPE_WINERRORS = {2, 109, 231, 232, 233}


def send_bridge_command(
    pid: int,
    command: dict,
    *,
    attempts: int = 30,
    retry_delay: float = 0.05,
    pipe_prefix: str = "COH2AILAB_CTL_",
) -> None:
    """Keep the connection until this exact native command has been applied."""
    import ctypes
    import msvcrt
    import uuid
    token=uuid.uuid4().hex
    if "control_receipt_token" in command:
        raise ValueError("receipt token is owned by the transport")
    operation=command.get("cmd")
    allowed={"capture","suppress_present","disable_rendering","speed","session_bootstrap","restart_match","prevent_quit","shutdown"}
    if operation not in allowed:
        raise ValueError("unsupported acknowledged native operation")
    payload=(json.dumps(dict(command,control_receipt_token=token),separators=(",",":"))+"\n").encode("utf-8")
    if len(payload)>4095:
        raise ValueError("native command exceeds one message")
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    peek=kernel.PeekNamedPipe
    peek.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong),ctypes.c_void_p]
    peek.restype=ctypes.c_int
    deadline=time.monotonic()+max(1.0,min(30.0,max(1,int(attempts))*max(.01,float(retry_delay))+3.0))
    last_error=None
    for attempt in range(max(1,int(attempts))):
        if time.monotonic()>=deadline:break
        try:
            fd=os.open(control_pipe_name(pid,pipe_prefix=pipe_prefix),os.O_RDWR|os.O_BINARY)
            try:
                view=memoryview(payload)
                while view:
                    written=os.write(fd,view)
                    if written<=0:raise OSError(errno.EPIPE,"native write made no progress")
                    view=view[written:]
                reply=bytearray()
                while time.monotonic()<deadline:
                    available=ctypes.c_ulong()
                    if not peek(msvcrt.get_osfhandle(fd),None,0,None,ctypes.byref(available),None):
                        raise ctypes.WinError(ctypes.get_last_error())
                    if available.value:
                        reply.extend(os.read(fd,min(available.value,4096-len(reply))))
                        if len(reply)>=4096:raise RuntimeError("native receipt exceeds budget")
                        if b"\n" in reply:break
                    time.sleep(.005)
                if b"\n" not in reply:raise TimeoutError("native command receipt deadline")
                ack=json.loads(reply.decode("utf-8"))
                if (ack.get("protocol")!="native-control-receipt-v2" or ack.get("pid")!=int(pid) or
                    ack.get("token")!=token or ack.get("cmd")!=operation or ack.get("applied") is not True):
                    raise RuntimeError("native command receipt identity mismatch")
                for key in ["suppress_present","disable_rendering","capture_enabled"]:
                    if type(ack.get(key)) is not bool:raise RuntimeError("native state receipt missing")
                state_key={"capture":"capture_enabled","suppress_present":"suppress_present","disable_rendering":"disable_rendering"}.get(operation)
                if state_key and ack[state_key] is not bool(command.get("enabled",False)):
                    raise RuntimeError("native command state differs from requested state")
                receipt_log=os.environ.get("COH2_NATIVE_CONTROL_RECEIPTS")
                if receipt_log:
                    record=json.dumps(dict(at=time.time(),monotonic=time.monotonic(),request=dict(command,control_receipt_token=token),ack=ack),separators=(",",":"))+"\n"
                    log_fd=os.open(receipt_log,os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_BINARY,0o600)
                    try:
                        if os.write(log_fd,record.encode("utf-8"))!=len(record.encode("utf-8")):
                            raise RuntimeError("native receipt persistence incomplete")
                    finally:os.close(log_fd)
                return
            finally:
                os.close(fd)
        except OSError as exc:
            last_error=exc
            if isinstance(exc,TimeoutError) or (exc.errno not in _TRANSIENT_PIPE_ERRNOS and getattr(exc,"winerror",None) not in _TRANSIENT_PIPE_WINERRORS):
                raise
            if attempt+1>=max(1,int(attempts)):raise
            time.sleep(max(0.0,float(retry_delay)))
    if last_error is not None:raise last_error
    raise TimeoutError("native control receipt budget exhausted")


def request_scripted_session(
    pid: int,
    policy: NativeAuthorizationPolicy,
    *,
    game_root: Path,
    timeout: float = 20.0,
    marker_name: str = "promoter_session_bootstrap.log",
    execution_thread_id: int | None = None,
    bridge_log: Path | None = None,
    send_command: Callable[[int, dict], None] = send_bridge_command,
    inspect_authorization: Callable[[int, NativeAuthorizationPolicy], AuthorizationStatus] = inspect_native_authorization,
) -> BootstrapResult:
    result = BootstrapResult(pid=int(pid))
    build = SUPPORTED_BUILDS.get(policy.game_sha256.casefold())
    if build is None:
        result.failure = "executable hash is not in the reviewed session-bootstrap build table"
        return result

    authorization = inspect_authorization(int(pid), policy)
    result.authorization = authorization.to_dict()
    if not authorization.native_path_intact:
        result.failure = "native Steam authorization path failed: " + "; ".join(authorization.failures)
        return result

    marker = game_root.resolve() / marker_name
    bridge_log = bridge_log.resolve() if bridge_log is not None else None
    bridge_log_offset = bridge_log.stat().st_size if bridge_log is not None and bridge_log.is_file() else 0
    try:
        if marker.exists():
            marker.unlink()
        send_command(
            int(pid),
            {
                "cmd": "session_bootstrap",
                "build_sha256": build.executable_sha256,
                "loader_rva": build.scripted_frontend_loader_rva,
                "execution_thread_id": int(execution_thread_id or 0),
            },
        )
        result.requested = True
        send_command(int(pid), {"cmd": "capture", "enabled": False})
        send_command(int(pid), {"cmd": "suppress_present", "enabled": True})
        result.render_suppressed = True
    except OSError as exc:
        result.failure = f"bridge command failed: {exc}"
        return result

    deadline = time.monotonic() + max(0.1, float(timeout))
    next_authorization_check = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_authorization_check:
            status = inspect_authorization(int(pid), policy)
            next_authorization_check = now + 2.0
            if not status.native_path_intact:
                result.authorization = status.to_dict()
                result.failure = "native Steam authorization path changed during bootstrap: " + "; ".join(status.failures)
                return result
        try:
            text = marker.read_text(encoding="utf-8", errors="replace") if marker.is_file() else ""
        except OSError:
            text = ""
        result.script_loaded = "script_loaded" in text
        result.start_called = "start_skirmish_called" in text
        try:
            native_text = (
                bridge_log.read_text(encoding="utf-8", errors="replace")[bridge_log_offset:]
                if bridge_log is not None and bridge_log.is_file()
                else ""
            )
        except OSError:
            native_text = ""
        if "session bootstrap loader returned successfully" in native_text:
            result.script_loaded = True
            result.start_called = True
        if "session bootstrap faulted after structured exception" in native_text:
            result.failure = "native scripted front-end reported a fatal script error"
            return result
        if "session bootstrap timed out waiting" in native_text:
            result.failure = next(
                (
                    line
                    for line in native_text.splitlines()
                    if "session bootstrap timed out waiting" in line
                ),
                "native session bootstrap timed out",
            )
            return result
        if "session bootstrap rejected" in native_text:
            result.failure = next(
                (
                    line
                    for line in native_text.splitlines()
                    if "session bootstrap rejected" in line
                ),
                "native session bootstrap rejected",
            )
            return result
        if "start_skirmish_error=" in text:
            result.failure = next(
                (line for line in text.splitlines() if line.startswith("start_skirmish_error=")),
                "scripted front-end reported an unknown start error",
            )
            return result
        if result.script_loaded and result.start_called:
            return result
        time.sleep(0.1)
    result.failure = f"script/native bridge did not confirm start within {timeout:.1f}s"
    return result
