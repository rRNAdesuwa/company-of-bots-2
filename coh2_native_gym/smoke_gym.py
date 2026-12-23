"""Smoke & verification runner for In-Process CoH2 Native Gym (Soviet & Ostheer vs Real AI)."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

REPO = Path(r"E:\work\Programming\Promoter_Game_training")
RETAIL = REPO / "game"
TOOLCHAIN = Path(r"F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261004\toolchain")
for p in (str(REPO), str(TOOLCHAIN / "src"), str(TOOLCHAIN / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from promoter_coh2.battle_runtime import register_battle_build
from promoter_coh2.lobby import LobbyConfiguration, RuntimeConfiguration, SlotConfiguration, TrainingRequest
from promoter_coh2.native_adapter import NativeAdapterConfiguration, PinnedNativeRuntimeAdapter
from spectator_probe import build_request as build_3slot_request, _render_hosted_match_lua, CAPABILITY_MARKER_NAME


DIFF_NAMES = {0: "easy", 1: "standard", 2: "hard", 3: "expert"}


def german_slots(slots, diff, legacy_eval=False):
    """An AI-origin slot keeps its resource multiplier after AI_Enable(false)."""
    return [replace(s, difficulty=DIFF_NAMES[diff] if s.faction == "soviet" or legacy_eval else "standard")
            if s.controller == "computer" else s for s in slots]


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

BASE_SCAR = TOOLCHAIN / "game_overlay" / "CoH2" / "Data" / "scar" / "promoter_capability_command_bridge.scar"
GYM_EXT_SCAR = Path(os.getenv("COH2_GYM_EXT_SCAR", REPO / "coh2_native_gym" / "rl_gym_ext.scar"))
BRIDGE_DLL = REPO / "coh2_native_gym" / "hook" / "build" / "bin" / "Release" / "coh2_fastsim_bridge.dll"

TEMPLATE_GFX_CFG = REPO / "coh2_native_gym" / "template_configuration_system.lua"

# Verified 100%-AI-parity headless flags: keep multithreaded AI & physics ON!
PRUNE_FLAGS = (
    "-norender", "-nosound", "-nospeech", "-nospeechcache",
    "-nofx", "-noshadows", "-noreflections", "-nodisplacement",
    "-nodebugrender", "-noprecache", "-fastload",
)


def stage_worker_safe(worker_root: Path, scar_file: Path, *, engine_threads: int = 2, human_vs_ai: bool = True) -> dict:
    if os.getenv("COH2_GYM_ARCHIVES"):
        from isolated_stage import stage_private
        return stage_private(worker_root, scar_file, human_vs_ai)
    from combat_rebuild.shared_archive_staging_v3 import stage_battle_instance
    if worker_root.exists():
        shutil.rmtree(worker_root, ignore_errors=True)
    if TEMPLATE_GFX_CFG.exists():
        (worker_root / "user").mkdir(parents=True, exist_ok=True)
        shutil.copy2(TEMPLATE_GFX_CFG, worker_root / "user" / "configuration_system.lua")
    return stage_battle_instance(RETAIL, worker_root, scar_file, engine_threads=engine_threads, human_vs_ai=human_vs_ai)

MAP_SCENARIOS = {
    "across_the_rhine_2v2": "4p_across_the_rhine",
    "arnhem_checkpoint": "2p_arnhem_checkpoint",
    "crossing_in_the_woods": "2p_crossing_in_the_woods",
    "crossroads": "crossroads",
    "angoville": "2p_angoville_farms",
}


def build_gym_scar(out_path: Path, own_faction: str, opp_diff: int, *, german_1v1: bool = False,
                   selfplay: bool = False, tactical_branch: bool = False, tactical_r3: bool = False) -> Path:
    if tactical_r3 and not tactical_branch:
        raise ValueError("R3 requires --tactical-branch")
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
    else:
        # 3-slot mode (human_vs_ai=False) for Ostheer vs REAL Soviet AI:
        # Transfer starting_territory_team & map_entry_point to Soviet AI instead of destroying them!
        dest_line = "    if EGroup_CountSpawned(entities) > 0 then EGroup_DestroyAllEntities(entities) end"
        assert dest_line in base, "dest_line not found in BASE_SCAR"
        safe_dest = (
            "    if EGroup_CountSpawned(entities) > 0 then\n"
            "        local sovAi = nil\n"
            "        for _pi = 1, World_GetPlayerCount() do\n"
            "            local _p = World_GetPlayerAt(_pi)\n"
            "            if Player_GetID(_p) ~= playerID and Player_GetTeam(_p) == Player_GetTeam(player) then sovAi = _p; break end\n"
            "        end\n"
            "        local toDestroy = EGroup_CreateIfNotFound('__gym_obs_destroy')\n"
            "        EGroup_Clear(toDestroy)\n"
            "        for _ei = 1, EGroup_CountSpawned(entities) do\n"
            "            local _e = EGroup_GetSpawnedEntityAt(entities, _ei)\n"
            "            local _bp = string.lower(tostring(BP_GetName(Entity_GetBlueprint(_e)) or ''))\n"
            "            if sovAi ~= nil and (string.find(_bp, 'starting_territory', 1, true) or string.find(_bp, 'map_entry_point', 1, true)) then\n"
            "                pcall(Entity_SetPlayerOwner, _e, sovAi)\n"
            "            else\n"
            "                EGroup_Add(toDestroy, _e)\n"
            "            end\n"
            "        end\n"
            "        if EGroup_CountSpawned(toDestroy) > 0 then EGroup_DestroyAllEntities(toDestroy) end\n"
            "    end"
        )
        base = base.replace(dest_line, safe_dest, 1)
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
    if selfplay:
        if own_faction != "soviet" or german_1v1 or opp_diff != 3:
            raise ValueError("selfplay requires a Soviet host and both d3 policies")
        # Disable both controllers at SCAR startup, before the delayed Gym_Init.
        # Keep the real slot origin and difficulty visible in observer telemetry.
        enable = 'local enabled = requested.controller == "computer"'
        poll = "Rule_AddInterval(PromoterCapability_CommandBridge_Poll, 5.0, 1000)"
        if base.count(enable) != 1 or base.count(poll) != 1:
            raise ValueError("unknown session initializer")
        startup = "pcall(AI_Enable, player, enabled)"
        if base.count(startup) != 1:
            raise ValueError("unknown AI startup")
        base = base.replace(enable, "local enabled = false").replace(poll, "")
        base = base.replace(startup, """AI_Enable(player, false)
                if AI_IsEnabled(player) ~= false then error("FATAL_SELFPLAY_START") end
                GYM_DISABLED_AT_START = GYM_DISABLED_AT_START or {}
                GYM_DISABLED_AT_START[Player_GetID(player)] = true""")
        header += "GYM_SELFPLAY = true\n"
    if os.getenv("COH2_GYM_TRACE_DIR"):
        header += "GYM_AUDIT = true\n"
    ext = GYM_EXT_SCAR.read_text(encoding="utf-8")
    reverse = os.getenv("COH2_GYM_SAFE_REVERSE") == "1"
    audit = os.getenv("COH2_GYM_AT_AUDIT") == "1"
    protect = os.getenv("COH2_GYM_SAFE_ANTI_ARMOR") == "1"
    if tactical_branch:
        if reverse or audit or protect or os.getenv("COH2_GYM_EXT_SCAR"):
            raise ValueError("tactical rollouts cannot mix custom SCAR or rule overrides")
        from tactical_branch import instrument
        ext = instrument(ext, r3=tactical_r3)
    elif reverse or audit or protect:
        from tactical_exec import instrument
        ext = instrument(ext, reverse, audit, protect)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + base + "\n" + ext, encoding="utf-8")
    return out_path


def run_gym_smoke(worker_id: int, faction: str, diff: int, model_path: Path, batch_root: Path,
                  traj_dir: Path, count: int = 1, tickets: int = 500, burst: int = 8,
                  explore: bool = False, map_id: str = "across_the_rhine_2v2",
                  realtime: bool = False, export_playback: bool = False) -> dict:
    if export_playback and (not realtime or explore):
        raise ValueError("Use --realtime for deterministic playback export")
    if realtime and not explore:
        # Match the external launcher. A fresh private stage per game keeps
        # the two human seats and replay writer independent across games.
        from realtime_duel import run_one_realtime
        episodes, gym_logs = [], []
        for ep in range(1, count + 1):
            result = run_one_realtime(faction, model_path, batch_root, map_id, diff, tickets,
                                      worker_id=worker_id, episode=ep, export_playback=export_playback,
                                      traj_dir=traj_dir, tactical_branch=False)
            episodes.append(result)
            for line in Path(result["log"]).read_text("utf-8", errors="replace").splitlines():
                if any(key in line for key in ("gym_engine:", "GYM_EP_END", "GYM_STEP", "GYM_LUA:")):
                    gym_logs.append(line)
        return {"faction": faction, "diff": diff, "episodes": episodes, "gym_logs": gym_logs,
                "traj_files": [str(p) for p in sorted(traj_dir.glob("*.traj"))]}
    scar_file = batch_root / f"rl_gym_{faction}_d{diff}.scar"
    build_gym_scar(scar_file, own_faction=faction, opp_diff=diff)

    worker_root = Path(r"F:\Programs\Promoter_Game_training\coh2training\native_gym_workers") / f"gym_w{worker_id:02d}"
    use_human_vs_ai = (faction == "soviet")
    manifest = stage_worker_safe(worker_root, scar_file, engine_threads=2, human_vs_ai=use_human_vs_ai)
    register_battle_build(manifest)

    batch_root.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)
    perf_log = batch_root / f"perf_{faction}_w{worker_id:02d}.log"

    os.environ["COH2_LOOP_LOCAL_PARTY"] = "1"
    os.environ["COH2_LOOP_LOCAL_ONLY"] = "1"
    os.environ["COH2_LOOP_OFFLINE"] = "1"
    os.environ["PROMOTER_FOW_PROBE"] = "0"
    os.environ["COH2_FASTSIM_BURST"] = "1" if realtime else str(burst)
    os.environ["COH2_FASTSIM_NOSLEEP"] = "0" if realtime else "1"
    os.environ["COH2_FASTSIM_LOG"] = str(perf_log.resolve())
    os.environ["COH2_GYM_MODEL_PATH"] = str(model_path.resolve())
    os.environ["COH2_GYM_TRAJ_DIR"] = str(traj_dir.resolve())
    os.environ["COH2_GYM_FACTION"] = faction
    os.environ["COH2_GYM_DIFF"] = str(diff)
    os.environ["COH2_GYM_WORKER_ID"] = str(worker_id)
    os.environ["COH2_GYM_EXPLORE"] = "1" if explore else "0"

    user = Path(manifest["user_data"])
    bridge = BRIDGE_DLL.resolve()
    launch_args = ("-multiple_instances", "-userdir", str(user), "-window", "-nomovies", "-refresh", "60")
    if not realtime:
        launch_args = launch_args + PRUNE_FLAGS
    cfg = NativeAdapterConfiguration(
        policy_path=Path(manifest["authorization"]),
        arguments=launch_args,
        required_steam_launch_options=("-window", "-nomovies"),
        launch_via_steam=False,
        hook_dll=bridge,
        expected_hook_sha256=hashlib.sha256(bridge.read_bytes()).hexdigest(),
        control_pipe_prefix="COH2AILAB_LOOP_CTL_",
        bootstrap_marker_name=CAPABILITY_MARKER_NAME,
        session_scar_path=Path(manifest["scar"]),
        expected_session_scar_sha256=manifest["scar_sha256"],
        capability_session_observer=True,
        session_loop=True,
        hide_game_window=False,
        isolate_game_desktop=not realtime,
        visibility_probe_enabled=False,
        bootstrap_timeout=180.0,
        bridge_time_scale=1.0,
        user_data_root=user,
        replay_root=user / "playback",
        game_module_name="Coh2Battle.exe",
    )
    adapter = PinnedNativeRuntimeAdapter(cfg)
    if use_human_vs_ai:
        request = build_1v1_request(
            map_id=map_id, own_faction=faction, diff=diff, tickets=tickets,
            episode_timeout=3600.0 if realtime else 600.0,
        )
        if realtime:
            request = replace(
                request,
                runtime=replace(request.runtime, speed=1.0, disable_rendering=False, suppress_present=False),
            )
    else:
        req_opts = argparse.Namespace(
            map=map_id, tickets=tickets, speed=1.0 if realtime else 200.0, episodes=count,
            export_replay=False, episode_timeout=3600.0 if realtime else 600.0,
        )
        request = build_3slot_request(req_opts)
        new_slots = german_slots(request.lobby.slots, diff)
        request = replace(
            request,
            lobby=replace(request.lobby, slots=new_slots),
            runtime=replace(request.runtime, disable_rendering=not realtime, suppress_present=False),
        )
    job_dir = batch_root / f"job_{faction}_w{worker_id:02d}"
    job_dir.mkdir(parents=True, exist_ok=True)
    script_path = job_dir / "promoter_session.lua"
    script_path.write_text(_render_hosted_match_lua(request), encoding="utf-8", newline="\n")

    session = adapter.launch(request, job_dir)
    auth = adapter.authorize(session)
    assert auth.native_path_intact, f"auth failed: {auth}"
    out_eps = []
    last_seq = None
    floor_mtime = None
    try:
        for ep in range(1, count + 1):
            t0 = time.perf_counter()
            if ep > 1:
                floor_mtime = time.time()
                adapter.restart_to_frontend(session, scenario=request.lobby.map.scenario, settle_seconds=1.0)
            boot = adapter.bootstrap(
                session, request, script_path, ep,
                minimum_mtime=floor_mtime,
                maximum_status_sequence=last_seq if ep > 1 else None,
            )
            assert not boot.failure and boot.start_called, f"ep {ep} boot failed: {boot}"
            t_boot = time.perf_counter() - t0
            winner = None
            last_st = None
            tp0 = time.perf_counter()
            last_hb = tp0
            match_limit = 3600.0 if realtime else 240.0
            while time.perf_counter() - tp0 < match_limit:
                st = adapter.observer_status(session)
                if st is not None:
                    last_st = st
                    last_seq = st.sequence
                    wv, _ = st.winner()
                    if wv is not None:
                        winner = wv
                        break
                    if realtime and (time.perf_counter() - last_hb) >= 30.0:
                        last_hb = time.perf_counter()
                        print(f"[LIVE 1x wall={last_hb-tp0:.0f}s] seq={st.sequence} vp={list(st.tickers[:2])}", flush=True)
                time.sleep(0.25)
            # Wait briefly for Gym_End flush
            time.sleep(0.5)
            t_tot = time.perf_counter() - t0
            out_eps.append({
                "ep": ep, "winner_team": winner,
                "tickers": list(last_st.tickers) if last_st else None,
                "boot_s": round(t_boot, 2), "match_s": round(t_tot - t_boot, 2),
            })
            print(f"[GYM {faction} d={diff} ep={ep}] winner_team={winner} tickers={out_eps[-1]['tickers']} boot={t_boot:.1f}s match={t_tot-t_boot:.1f}s", flush=True)
    finally:
        adapter.shutdown(session)

    # Read GYM_EP_END lines from native bridge log!
    gym_logs = []
    for lf in (job_dir / "native_logs").glob("coh2_frame_bridge_*.log"):
        for ln in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "gym_engine:" in ln or "GYM_EP_END" in ln or "GYM_STEP" in ln or "GYM_LUA:" in ln:
                gym_logs.append(ln)
    return {"faction": faction, "diff": diff, "episodes": out_eps, "gym_logs": gym_logs,
            "traj_files": [str(p) for p in sorted(traj_dir.glob("*.traj"))]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--faction", choices=["soviet", "german"], required=True)
    p.add_argument("--diff", type=int, default=2)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--batch-root", type=Path, required=True)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--tickets", type=int, default=500)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--map", type=str, default="across_the_rhine_2v2")
    p.add_argument("--realtime", action="store_true", help="Run unaccelerated 1x visible real-time match (no burst, no prune)")
    p.add_argument("--export-playback", action="store_true", help="Also copy completed realtime replays to Documents")
    args = p.parse_args()
    res = run_gym_smoke(
        args.worker_id, args.faction, args.diff, args.model, args.batch_root,
        args.batch_root / "trajs", count=args.count, tickets=args.tickets,
        map_id=args.map, realtime=args.realtime, export_playback=args.export_playback,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
