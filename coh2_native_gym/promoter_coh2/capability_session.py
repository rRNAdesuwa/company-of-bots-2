"""Isolated no-UI bootstrap for the full capability traversal.

The default bridge namespace belongs to the general session controller.  This
module always targets the capability-only pipe compiled into
``coh2_capability_bridge.dll`` and waits on a capability-only marker file.
Consequently it cannot send a command to a default/parallel bridge by mistake.
"""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path

from .authorization import NativeAuthorizationPolicy
from .lobby import TrainingRequest, render_session_lua
from .session_backend import BootstrapResult, request_scripted_session, send_bridge_command


CAPABILITY_PIPE_PREFIX = "COH2AILAB_CAPWALK_CTL_"
CAPABILITY_MARKER_NAME = "promoter_capability_walk.log"
CAPABILITY_PROTOCOL_VERSION = 1


def render_capability_session_lua(
    request: TrainingRequest,
    *,
    scar_bridge_path: str | Path,
) -> str:
    """Render the no-UI start script for the isolated capability bridge.

    The native bridge now injects the pinned SCAR only after the in-match SCAR
    owner exists.  The frontend script starts the reviewed scenario and writes
    capability-only marker evidence; it must not submit a second SCAR copy.
    """

    bridge = Path(scar_bridge_path).resolve().as_posix()
    base = render_session_lua(request, marker_name=CAPABILITY_MARKER_NAME)
    frontend_logger = (
        f"-- Native-staged capability SCAR: {bridge}\n"
        f'local promoter_capability_log_file = io.open({json.dumps(CAPABILITY_MARKER_NAME)}, "w")\n'
        "local function PromoterCapability_FrontendLog(message)\n"
        "    if promoter_capability_log_file ~= nil then\n"
        '        promoter_capability_log_file:write(tostring(message) .. "\\n")\n'
        "        promoter_capability_log_file:flush()\n"
        "    end\n"
        '    print("[PROMOTER] " .. tostring(message))\n'
        "end\n"
    )
    base = frontend_logger + base
    callback_line = '    print("[PROMOTER] match_start_callback")\n'
    if callback_line not in base:
        raise RuntimeError("session renderer no longer exposes the reviewed match-start callback")
    injection = callback_line + '    PromoterCapability_FrontendLog("match_start_callback")\n'
    base = base.replace(callback_line, injection, 1)
    script_loaded = 'print("[PROMOTER] script_loaded")'
    base = base.replace(
        script_loaded,
        'PromoterCapability_FrontendLog("script_loaded")\n' + script_loaded,
        1,
    )
    start_line = next(
        (line for line in base.splitlines() if line.startswith("Game_StartSkirmish(")),
        "",
    )
    if not start_line:
        raise RuntimeError("session renderer no longer emits Game_StartSkirmish")
    guarded_start = (
        "local promoter_start_ok, promoter_start_error = pcall(function()\n"
        f"    {start_line}\n"
        "end)\n"
        "if promoter_start_ok then\n"
        '    PromoterCapability_FrontendLog("start_skirmish_called")\n'
        "else\n"
        '    PromoterCapability_FrontendLog("start_skirmish_error=" .. tostring(promoter_start_error))\n'
        "end"
    )
    return base.replace(start_line, guarded_start, 1)


def request_capability_session(
    pid: int,
    policy: NativeAuthorizationPolicy,
    *,
    game_root: Path,
    timeout: float = 20.0,
) -> BootstrapResult:
    """Request the isolated capability session for exactly ``pid``."""

    return request_scripted_session(
        pid,
        policy,
        game_root=game_root,
        timeout=timeout,
        marker_name=CAPABILITY_MARKER_NAME,
        send_command=partial(send_bridge_command, pipe_prefix=CAPABILITY_PIPE_PREFIX),
    )
