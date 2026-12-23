"""Short private engine experiment. Scripted actors only, no policy or replay export."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import realtime_duel as rt
import isolated_stage
import smoke_gym as gym


def run(folder, *, faction="soviet", observe=None, prepare_profile=None, scripted_probe=None, probe_bridge=None):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    job = folder / "job"
    job.mkdir()
    request = gym.build_1v1_request("across_the_rhine_2v2", own_faction=faction, diff=1)
    request = replace(request, runtime=replace(request.runtime, speed=1.0, disable_rendering=False,
                                               episode_timeout=180.0))
    if errors := request.validate():
        raise ValueError(errors)
    script = job / "promoter_session.lua"
    script.write_text(rt._render_hosted_match_lua(request), encoding="utf8", newline="\n")
    with isolated_stage.private_archive_pool(human=True):
        stage = Path(os.environ["COH2_GYM_ARCHIVES"]).parent / f"stage_{os.getpid()}"
        with rt.duel_environment(stage, folder, faction, 1, "", 0, folder) as logs, patch.dict(
                os.environ, COH2_FASTSIM_BURST="8", COH2_FASTSIM_NOSLEEP="1",
                COH2_GYM_AT_AUDIT="0", COH2_GYM_SAFE_REVERSE="0"):
            scar = folder / "probe.scar"
            gym.build_gym_scar(scar, faction, 1, german_1v1=faction=="german")
            base = scar.read_text("utf8").removesuffix(gym.GYM_EXT_SCAR.read_text("utf8"))
            if "function Gym_Init(" in base:
                raise ValueError("Unexpected probe entry")
            probe = ((rt.GYM / "tactical_exec.scar").read_text("utf8") + "\n" +
                     (rt.GYM / "reverse_probe.scar").read_text("utf8") if observe is None else
                     'function Gym_Init() Gym_Log("PROBE_DONE read-only") end\n')
            if scripted_probe is not None:
                base, probe = scripted_probe(base)
            bridge = (probe_bridge or gym.BRIDGE_DLL).resolve(strict=True)
            scar.write_text(base + probe, encoding="utf8")
            manifest = isolated_stage.stage_private(stage, scar, True)
            isolated_stage.select_duel_faction(stage, faction)
            gym.register_battle_build(manifest)
            user = Path(manifest["user_data"])
            if scripted_probe is not None:
                blocker = user/"playback"/"temp.rec"/"no_recording"
                blocker.parent.mkdir(parents=True,exist_ok=False)
                blocker.touch()
            if observe and prepare_profile:
                prepare_profile(user)
            cfg = rt.NativeAdapterConfiguration(
                policy_path=Path(manifest["authorization"]),
                arguments=("-multiple_instances", "-userdir", str(user), "-window", "-nomovies",
                           "-refresh", "60", *gym.PRUNE_FLAGS),
                required_steam_launch_options=("-window", "-nomovies", "-nosound"), launch_via_steam=False,
                hook_dll=bridge, expected_hook_sha256=hashlib.sha256(bridge.read_bytes()).hexdigest(),
                control_pipe_prefix="COH2AILAB_LOOP_CTL_", bootstrap_marker_name=rt.CAPABILITY_MARKER_NAME,
                session_scar_path=Path(manifest["scar"]), expected_session_scar_sha256=manifest["scar_sha256"],
                capability_session_observer=True, session_loop=True, hide_game_window=False,
                isolate_game_desktop=True, visibility_probe_enabled=False, bootstrap_timeout=120.0,
                restart_timeout=25.0, bridge_time_scale=1.0, user_data_root=user,
                replay_root=user / "playback", game_module_name="Coh2Battle.exe")
            adapter = rt.PinnedNativeRuntimeAdapter(cfg)
            session = adapter.launch(request, job)
            print(f"scripted PID {session.pid}", flush=True)
            try:
                if not adapter.authorize(session).native_path_intact:
                    raise RuntimeError("Session authorization failed")
                boot = adapter.bootstrap(session, request, script, 1)
                if boot.failure or not boot.start_called:
                    raise RuntimeError(f"Bootstrap failed: {boot}")
                log = logs / f"coh2_frame_bridge_{session.pid}.log"
                deadline = time.monotonic()+55
                while time.monotonic() < deadline:
                    data = log.read_text("utf8", errors="replace")
                    for line in data.splitlines():
                        if any(key in line for key in ("PROBE_ERROR","Gym_Init ERR","GYM_STEP #","AT_AUDIT error")):
                            raise RuntimeError(line)
                    if "PROBE_DONE" in data:
                        print("samples", data.count("REV|"))
                        break
                    time.sleep(.2)
                else:
                    raise TimeoutError("Missing probe completion")
                if observe:
                    observe(session, cfg, stage, folder)
                # One disposable private process, no next episode or replay writer to archive.
            finally:
                closed = adapter.shutdown(session)
                if (user/"warnings.log").exists():
                    shutil.copy2(user/"warnings.log", job)
                if not closed.process_exited or not closed.loose_files_restored or closed.details.get("failures"):
                    raise RuntimeError(f"Incomplete shutdown: {closed}")
                if scripted_probe is not None and (not blocker.is_file() or any(p.is_file() for p in user.rglob("*.rec"))):
                    raise RuntimeError("Probe replay guard failed")
                print("owned process exited, files restored", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
