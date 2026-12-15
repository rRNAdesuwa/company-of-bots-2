"""Zero-copy lean-SCAR single-worker & multi-worker benchmark for pruned RelicCoH2.exe."""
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

from combat_rebuild.shared_archive_staging_v3 import stage_battle_instance
from promoter_coh2.battle_runtime import register_battle_build
from promoter_coh2.native_adapter import NativeAdapterConfiguration, PinnedNativeRuntimeAdapter
from spectator_probe import build_request, _render_hosted_match_lua, CAPABILITY_MARKER_NAME

BASE_SCAR = TOOLCHAIN / "game_overlay" / "CoH2" / "Data" / "scar" / "promoter_capability_command_bridge.scar"
BRIDGE_DLL = REPO / "coh2_native_gym" / "hook" / "build" / "bin" / "Release" / "coh2_fastsim_bridge.dll"

PRUNE_FLAGS = (
    "-norender", "-nosound", "-nospeech", "-nospeechcache",
    "-nofx", "-noshadows", "-noreflections", "-nodisplacement",
    "-nodebugrender", "-noprecache", "-fastload",
    "-no_multithreaded_ai", "-nophysicsthreads",
)


def build_lean_scar(out_path: Path, poll_interval: float = 1.0, status_interval: float = 10.0) -> Path:
    text = BASE_SCAR.read_text(encoding="utf-8")
    old_poll = "Rule_AddInterval(PromoterCapability_CommandBridge_Poll, 0.1, 1000)"
    old_stat = "Rule_AddInterval(PromoterCapability_WriteSessionStatus, 0.1, 1000)"
    assert old_poll in text, "Poll Rule_AddInterval anchor not found"
    assert old_stat in text, "Status Rule_AddInterval anchor not found"
    text = text.replace(
        old_poll,
        f"Rule_AddInterval(PromoterCapability_CommandBridge_Poll, {poll_interval:.2f}, 1000)",
        1,
    )
    text = text.replace(
        old_stat,
        "PromoterCapability_WriteSessionStatus_Lean = function()\n"
        "        PromoterCapability_WriteSessionStatus()\n"
        "        if (PROMOTER_CAPABILITY_SESSION_SEQUENCE or 0) >= 6 then\n"
        "            Rule_RemoveMe()\n"
        f"            Rule_AddInterval(PromoterCapability_WriteSessionStatus, {status_interval:.2f}, 1000)\n"
        "        end\n"
        "    end\n"
        "    Rule_AddInterval(PromoterCapability_WriteSessionStatus_Lean, 0.25, 1000)",
        1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def stage_worker(worker_id: int, scar_source: Path, engine_threads: int = 2, human_vs_ai: bool = False) -> dict:
    worker_root = Path(r"F:\Programs\Promoter_Game_training\coh2training\native_gym_workers") / f"w{worker_id:02d}"
    if (worker_root / "manifest.json").exists():
        # Update only scar & manifest cleanly if already staged, else rebuild
        shutil.rmtree(worker_root, ignore_errors=True)
    manifest = stage_battle_instance(RETAIL, worker_root, scar_source,
                                     engine_threads=engine_threads, human_vs_ai=human_vs_ai)
    register_battle_build(manifest)
    return manifest


def run_worker(worker_id: int, batch_root: Path, count: int = 2, tickets: int = 500,
               burst: int = 128, engine_threads: int = 2,
               poll_interval: float = 1.0, status_interval: float = 10.0,
               map_id: str = "across_the_rhine_2v2", human_vs_ai: bool = False) -> dict:
    lean_scar = REPO / "coh2_native_gym" / "lean_bench.scar"
    build_lean_scar(lean_scar, poll_interval=poll_interval, status_interval=status_interval)
    manifest = stage_worker(worker_id, lean_scar, engine_threads=engine_threads, human_vs_ai=human_vs_ai)

    batch_root.mkdir(parents=True, exist_ok=True)
    perf_log = batch_root / f"fastsim_perf_w{worker_id:02d}.log"
    if perf_log.exists():
        perf_log.unlink()

    os.environ["COH2_LOOP_LOCAL_PARTY"] = "1"
    os.environ["COH2_LOOP_LOCAL_ONLY"] = "1"
    os.environ["COH2_LOOP_OFFLINE"] = "1"
    os.environ["PROMOTER_FOW_PROBE"] = "0"
    os.environ["COH2_FASTSIM_BURST"] = str(burst)
    os.environ["COH2_FASTSIM_NOSLEEP"] = "1"
    os.environ["COH2_FASTSIM_LOG"] = str(perf_log.resolve())

    user = Path(manifest["user_data"])
    scar_path = Path(manifest["scar"])
    bridge = BRIDGE_DLL.resolve()
    cfg = NativeAdapterConfiguration(
        policy_path=Path(manifest["authorization"]),
        arguments=("-multiple_instances", "-userdir", str(user), "-window", "-nomovies", "-refresh", "60") + PRUNE_FLAGS,
        required_steam_launch_options=("-window", "-nomovies"),
        launch_via_steam=False,
        hook_dll=bridge,
        expected_hook_sha256=hashlib.sha256(bridge.read_bytes()).hexdigest(),
        control_pipe_prefix="COH2AILAB_LOOP_CTL_",
        bootstrap_marker_name=CAPABILITY_MARKER_NAME,
        session_scar_path=scar_path,
        expected_session_scar_sha256=manifest["scar_sha256"],
        capability_session_observer=True,
        session_loop=True,
        hide_game_window=False,
        isolate_game_desktop=True,
        visibility_probe_enabled=False,
        bootstrap_timeout=180.0,
        bridge_time_scale=1.0,
        user_data_root=user,
        replay_root=user / "playback",
        game_module_name="Coh2Battle.exe",
    )
    adapter = PinnedNativeRuntimeAdapter(cfg)

    req_opts = argparse.Namespace(
        map=map_id, tickets=tickets, speed=200.0, episodes=count,
        export_replay=False, episode_timeout=600.0,
    )
    request = build_request(req_opts)
    request = replace(request, runtime=replace(request.runtime, disable_rendering=True))
    job_dir = batch_root / f"job_w{worker_id:02d}"
    job_dir.mkdir(parents=True, exist_ok=True)
    script_path = job_dir / "promoter_session.lua"
    script_path.write_text(_render_hosted_match_lua(request), encoding="utf-8", newline="\n")

    t_start = time.perf_counter()
    session = adapter.launch(request, job_dir)
    auth = adapter.authorize(session)
    assert auth.native_path_intact, f"auth failed: {auth}"

    episodes = []
    last_seq = None
    floor_mtime = None
    try:
        for ep in range(1, count + 1):
            t_ep0 = time.perf_counter()
            if ep > 1:
                floor_mtime = time.time()
                t_rel0 = time.perf_counter()
                adapter.restart_to_frontend(session, scenario=request.lobby.map.scenario, settle_seconds=1.0)
                t_rel = time.perf_counter() - t_rel0
            else:
                t_rel = 0.0

            boot = adapter.bootstrap(
                session, request, script_path, ep,
                minimum_mtime=floor_mtime,
                maximum_status_sequence=last_seq if ep > 1 else None,
            )
            assert not boot.failure and boot.start_called, f"ep {ep} boot failed: {boot}"
            t_boot = time.perf_counter() - t_ep0

            # Poll observer status until winner_team appears!
            winner = None
            last_status = None
            t_poll0 = time.perf_counter()
            while time.perf_counter() - t_poll0 < 300.0:
                st = adapter.observer_status(session)
                if st is not None:
                    last_status = st
                    last_seq = st.sequence
                    w_val, _ = st.winner()
                    if w_val is not None:
                        winner = w_val
                        break
                time.sleep(0.25)

            t_ep = time.perf_counter() - t_ep0
            tickers = list(last_status.tickers) if last_status is not None else None
            episodes.append({
                "ep": ep,
                "winner": winner,
                "reload_s": round(t_rel, 2),
                "boot_s": round(t_boot, 2),
                "match_s": round(t_ep - t_boot, 2),
                "total_ep_s": round(t_ep, 2),
                "tickers": tickers,
            })
            print(f"[w{worker_id:02d} ep={ep}] winner={winner} reload={t_rel:.2f}s boot={t_boot:.2f}s match={t_ep-t_boot:.2f}s total={t_ep:.2f}s tickers={tickers}", flush=True)
    finally:
        adapter.shutdown(session)

    total_wall = time.perf_counter() - t_start
    out = {"worker_id": worker_id, "total_wall_s": round(total_wall, 2), "episodes": episodes}
    if perf_log.exists():
        lines = perf_log.read_text(encoding="utf-8", errors="ignore").splitlines()
        out["perf_head"] = lines[:3]
        out["perf_tail"] = [ln for ln in lines if "FASTSIM_END" in ln] or lines[-3:]
        print(f"[w{worker_id:02d}] perf summary:", flush=True)
        for ln in lines[:3] + [ln for ln in lines if "FASTSIM_END" in ln]:
            print(" ", ln, flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--batch-root", type=Path, required=True)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--tickets", type=int, default=500)
    p.add_argument("--burst", type=int, default=128)
    p.add_argument("--engine-threads", type=int, default=2)
    p.add_argument("--poll-interval", type=float, default=1.0)
    p.add_argument("--status-interval", type=float, default=10.0)
    args = p.parse_args()
    res = run_worker(
        args.worker_id, args.batch_root, args.count, args.tickets, args.burst,
        args.engine_threads, args.poll_interval, args.status_interval,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
