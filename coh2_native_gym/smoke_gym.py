"""Private 1v1 lobby and observer template shared by training and the demo."""
from __future__ import annotations
import json
import os
from pathlib import Path

from promoter_coh2.settings import GYM
from promoter_coh2.capability_session import CAPABILITY_MARKER_NAME
from promoter_coh2.battle_runtime import register_battle_build
from promoter_coh2.lobby import LobbyConfiguration, RuntimeConfiguration, SlotConfiguration, TrainingRequest
from promoter_coh2.native_adapter import NativeAdapterConfiguration, PinnedNativeRuntimeAdapter

def _render_hosted_match_lua(request: TrainingRequest) -> str:
    """Emit the hosted-lobby marker script consumed by the native backend.

    ``PROMOTER_CUSTOM_LOBBY_SCENARIO`` and ``PROMOTER_CUSTOM_LOBBY_TEAM_SIZE``
    are the only front-end inputs the custom-lobby path needs.  The local
    player remains a normal, non-AI slot and is never given scripted input.
    """

    lobby = request.lobby
    scenario = lobby.map.scenario if lobby.map else ""
    map_slots = lobby.map.slots if lobby.map else 2
    team_size = max(1, min(4, int(map_slots // 2)))
    request_json = json.dumps(
        request.public_dict(), ensure_ascii=True, separators=(",", ":")
    )
    return (
        "-- Promoter hosted local-player match; no local command injection.\n"
        f"PROMOTER_CUSTOM_LOBBY_SCENARIO = {json.dumps(scenario, ensure_ascii=True)}\n"
        f"PROMOTER_CUSTOM_LOBBY_TEAM_SIZE = {team_size}\n"
        f"PROMOTER_REQUEST_JSON = {json.dumps(request_json, ensure_ascii=True)}\n"
        'print("[PROMOTER] script_loaded")\n'
        'print("[PROMOTER] custom_lobby_request")\n'
    )

DIFF_NAMES = {0: "easy", 1: "standard", 2: "hard", 3: "expert"}


def build_1v1_request(map_id: str, own_faction: str = "soviet", diff: int = 1,
                      tickets: int = 500, episode_timeout: float = 600.0) -> TrainingRequest:
    """Pure 2-slot 1v1 request (human_vs_ai=True):
    Slot 1 = own_faction (Team 1, model controlled), Slot 2 = opp_faction (Team 2, real engine AI at `diff`).
    Also requires a matching private faction preference and, for Germany, Allied AI setup.
    """
    opp_faction = "german" if own_faction == "soviet" else "soviet"
    diff_str = DIFF_NAMES.get(int(diff), "standard")
    slots = [
        SlotConfiguration(1, "training_agent", 1, own_faction, "standard"),
        SlotConfiguration(2, "computer", 2, opp_faction, diff_str),
        *[SlotConfiguration(index) for index in range(3, 9)],
    ]
    lobby = LobbyConfiguration(
        map_id=map_id,
        mode="victory_point",
        victory_condition="tickets",
        ticket_count=tickets,
        starting_resources="standard",
        starting_positions="fixed",
        fog_of_war="standard",
        population_cap=100,
        local_role="training_agent",
        slots=slots,
    )
    runtime = RuntimeConfiguration(
        episodes=1,
        speed=200.0,
        suppress_present=False,
        capture_frames=False,
        disable_rendering=True,
        save_replays=False,
        export_replays_to_playback=False,
        restart_between_episodes=True,
        show_status_console=False,
        episode_timeout=episode_timeout,
    )
    return TrainingRequest(lobby=lobby, runtime=runtime)

BASE_SCAR = GYM / "session.scar"
GYM_EXT_SCAR = GYM / "rl_gym_ext.scar"

# Verified 100%-AI-parity headless flags: keep multithreaded AI & physics ON!
PRUNE_FLAGS = (
    "-norender", "-nosound", "-nospeech", "-nospeechcache",
    "-nofx", "-noshadows", "-noreflections", "-nodisplacement",
    "-nodebugrender", "-noprecache", "-fastload",
)


def gym_scar(own_faction: str, opp_diff: int, *, german_1v1=False):
    if opp_diff != 3 or own_faction != ("german" if german_1v1 else "soviet"):
        raise ValueError("V2 requires a two-slot Expert roster")
    base = BASE_SCAR.read_text(encoding="utf-8")
    old_poll = "Rule_AddInterval(PromoterCapability_CommandBridge_Poll, 0.1, 1000)"
    old_stat = "Rule_AddInterval(PromoterCapability_WriteSessionStatus, 0.1, 1000)"
    assert old_poll in base and old_stat in base
    base = base.replace(old_poll, "Rule_AddInterval(PromoterCapability_CommandBridge_Poll, 5.0, 1000)", 1)
    base = base.replace(
        old_stat,
        "PromoterCapability_WriteSessionStatus_Lean = function()\n"
        "        PromoterCapability_WriteSessionStatus()\n"
        "        if (PROMOTER_CAPABILITY_SESSION_SEQUENCE or 0) >= 6 then\n"
        "            Rule_RemoveMe()\n"
        "            Rule_AddInterval(PromoterCapability_WriteSessionStatus, 10.0, 1000)\n"
        "            local ok, err = pcall(Gym_Init)\n"
        "            if not ok and Gym_Log ~= nil then pcall(Gym_Log, 'Gym_Init ERR: ' .. tostring(err)) end\n"
        "        end\n"
        "    end\n"
        "    Rule_AddInterval(PromoterCapability_WriteSessionStatus_Lean, 0.25, 1000)",
        1,
    )
    if own_faction == "soviet" or german_1v1:
        # The local player owns the first combat slot. No observer or asset transfer.
        ro_line = "PROMOTER_CAPABILITY_SESSION_READ_ONLY = config.read_only_observer == true"
        assert ro_line in base, "ro_line not found in BASE_SCAR"
        base = base.replace(ro_line, "PROMOTER_CAPABILITY_SESSION_READ_ONLY = false", 1)
    # Hook synchronous GameOver -> Gym_CheckAndNotifyEnd inside PromoterCapability_WriteSessionStatus!
    end_marker = "    elseif CCM_GLOBAL ~= nil and CCM_GLOBAL.WinningTeam ~= nil then\n        winner = tostring(CCM_GLOBAL.WinningTeam)\n    end"
    assert end_marker in base, "end_marker not found in BASE_SCAR"
    base = base.replace(
        end_marker,
        end_marker + "\n    if winner ~= '-' and Gym_CheckAndNotifyEnd ~= nil then\n        pcall(Gym_CheckAndNotifyEnd)\n    end",
        1,
    )
    header = f'GYM_OWN_FACTION = "{own_faction}"\nGYM_OPP_DIFF = {int(opp_diff)}\n'
    if own_faction == "soviet" or german_1v1:
        header += "GYM_TWO_SLOT = true\n"
    if os.getenv("COH2_GYM_TRACE_DIR"):
        header += "GYM_AUDIT = true\n"
    ext = GYM_EXT_SCAR.read_text(encoding="utf-8")
    return header + base + "\n" + ext
