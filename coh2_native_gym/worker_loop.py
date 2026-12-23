"""Single persistent real-CoH2 Native Gym worker process.

Stages a zero-copy worker directory on F: (hardlinked .sga archives from the
immutable pool -> 0 extra GB disk), boots one pruned Coh2Battle.exe process
with coh2_fastsim_bridge.dll (in-process 97,961-param LNN-MoE, burst=8),
and loops episodes via same-process restart_to_frontend,
hot-reloading the latest model checkpoint before every episode.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import sys
import tempfile
import time

REPO = Path(r"E:\work\Programming\Promoter_Game_training")
RETAIL = REPO / "game"
TOOLCHAIN = Path(r"F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261004\toolchain")
for p in (str(REPO), str(TOOLCHAIN / "src"), str(TOOLCHAIN / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from promoter_coh2.battle_runtime import register_battle_build
from promoter_coh2.native_adapter import NativeAdapterConfiguration, PinnedNativeRuntimeAdapter
from spectator_probe import _render_hosted_match_lua, CAPABILITY_MARKER_NAME

from smoke_gym import build_gym_scar, build_1v1_request, build_3slot_request, stage_worker_safe, german_slots, BRIDGE_DLL, PRUNE_FLAGS

WORKER_POOL_ROOT = Path(r"F:\Programs\Promoter_Game_training\coh2training\native_gym_workers")

_STOP = False


def _on_signal(signum, frame):
    global _STOP
    _STOP = True


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    ap = argparse.ArgumentParser()
    ap.add_argument("--german-1v1", action="store_true")
    ap.add_argument("--selfplay-german", type=Path)
    ap.add_argument("--tactical-branch", action="store_true")
    ap.add_argument("--tactical-v2", action="store_true")
    ap.add_argument("--tactical-r3", action="store_true")
    ap.add_argument("--tactical-soviet", type=Path)
    ap.add_argument("--tactical-german", type=Path)
    ap.add_argument("--tactical-temp", type=float, default=1.)
    ap.add_argument("--tactical-sample", action="store_true")
    ap.add_argument("--tactical-seed", type=int, default=42)
    ap.add_argument("--worker-id", type=int, required=True)
    ap.add_argument("--worker-tag", type=str, default="train")
    ap.add_argument("--faction", choices=["soviet", "german"], required=True)
    ap.add_argument("--diff", type=int, choices=range(4), default=2)
    ap.add_argument("--map", type=str, default="across_the_rhine_2v2")
    ap.add_argument("--map-idx", type=int, default=0)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--traj-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--stop-file", type=Path, required=True)
    ap.add_argument("--max-episodes", type=int, default=0, help="0 = run until stop-file")
    ap.add_argument("--tickets", type=int, default=500)
    ap.add_argument("--burst", type=int, choices=[8], default=8)
    ap.add_argument("--explore", type=int, default=1)
    ap.add_argument("--temp-mac", type=float, default=0.65)
    ap.add_argument("--temp-mic", type=float, default=0.50)
    ap.add_argument("--temp-pt", type=float, default=0.60)
    ap.add_argument("--temp-gate", type=float, default=0.35)
    ap.add_argument("--ep-timeout", type=float, default=300.0)
    ap.add_argument("--recycle-every", type=int, default=3, help="Cleanly exit after N eps in train mode to avoid CoH2 RAM leak")
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--archive-replays", action="store_true")
    ap.add_argument("--export-playback", action="store_true")
    args = ap.parse_args()
    args.archive_replays |= args.export_playback
    if args.tactical_v2:
        if args.tactical_branch or args.tactical_r3 or args.selfplay_german:
            ap.error("TTC2 is an independent 1v1 mode")
        import tactical_v2_ppo as tactical_branch
        tactical_branch.worker_config(args)
        args.tactical_branch = True  # share the private desktop, replay guard and fail-closed shutdown
    elif args.tactical_branch:
        import tactical_branch
        tactical_branch.worker_config(args)
    elif args.tactical_soviet or args.tactical_german or args.tactical_sample or args.tactical_r3:
        ap.error("sidecars require --tactical-branch")
    if args.archive_replays and (not args.summary_out or args.selfplay_german):
        ap.error("Only model vs AI evaluation supports replay export")
    os.environ.pop("COH2_GYM_GERMAN_1V1", None)
    if args.german_1v1:
        if (args.faction != "german" or not os.getenv("COH2_GYM_ARCHIVES")
                or os.getenv("COH2_GYM_LEGACY_EVAL") == "1"):
            ap.error("German 1v1 requires a private two-slot stage with standard resources")
        os.environ["COH2_GYM_GERMAN_1V1"] = "1"
    os.environ.pop("COH2_GYM_SELFPLAY", None)
    if args.selfplay_german:
        if (args.faction != "soviet" or args.diff != 3 or args.tickets != 500
                or not os.getenv("COH2_GYM_ARCHIVES") or os.getenv("COH2_GYM_LEGACY_EVAL")):
            ap.error("selfplay requires isolated two-slot standard resources")
        os.environ["COH2_GYM_SELFPLAY"] = "1"
        os.environ["COH2_GYM_MODEL_GERMAN"] = str(args.selfplay_german.resolve(strict=True))
        for side in ("soviet", "german"):
            (args.traj_dir / side).mkdir(parents=True, exist_ok=True)
    with args.model.open("rb") as f:
        magic, fac, gen, _, n = struct.unpack("<16s4i", f.read(32))
    if (not magic.startswith(b"COH2LNNMOE_V1") or fac != int(args.faction == "german")
            or n not in (96472, 97961) or args.model.stat().st_size != 48 + n * 4):
        ap.error("invalid model file or wrong faction")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    # Keep the adapter and bridge on the same fresh binary log, including
    # when Windows recycles a PID or a parent configured its own log path.
    log_dir = (args.run_dir / f"bridge_w{args.worker_id:02d}_{os.getpid()}").resolve()
    log_dir.mkdir(exist_ok=True)
    tempfile.tempdir = str(log_dir)
    os.environ["COH2AILAB_LOG_DIR"] = str(log_dir)
    args.traj_dir.mkdir(parents=True, exist_ok=True)

    scar_file = args.run_dir / f"scar_w{args.worker_id:02d}_{args.faction}_d{args.diff}.scar"
    if args.tactical_v2:
        import tactical_v2_scar
        tactical_v2_scar.build_gym_scar(scar_file, args.faction, args.diff, german_1v1=args.german_1v1)
    else:
        build_gym_scar(scar_file, own_faction=args.faction, opp_diff=args.diff, german_1v1=args.german_1v1,
                       selfplay=bool(args.selfplay_german), tactical_branch=args.tactical_branch,
                       tactical_r3=args.tactical_r3)

    worker_root = WORKER_POOL_ROOT / f"{args.worker_tag}_w{args.worker_id:02d}"
    if os.getenv("COH2_GYM_ARCHIVES"):
        worker_root = Path(os.environ["COH2_GYM_ARCHIVES"]).parent / f"stage_{os.getpid()}"
    use_human_vs_ai = args.faction == "soviet" or args.german_1v1
    manifest = stage_worker_safe(worker_root, scar_file, engine_threads=2, human_vs_ai=use_human_vs_ai)
    if use_human_vs_ai and os.getenv("COH2_GYM_ARCHIVES"):
        from isolated_stage import select_duel_faction
        select_duel_faction(worker_root, args.faction)
    register_battle_build(manifest)

    perf_log = args.run_dir / f"perf_w{args.worker_id:02d}.log"
    os.environ["COH2_LOOP_LOCAL_PARTY"] = "1"
    os.environ["COH2_LOOP_LOCAL_ONLY"] = "1"
    os.environ["COH2_LOOP_OFFLINE"] = "1"
    os.environ["PROMOTER_FOW_PROBE"] = "0"
    os.environ["COH2_FASTSIM_BURST"] = str(args.burst)
    os.environ["COH2_FASTSIM_NOSLEEP"] = "1"
    os.environ["COH2_FASTSIM_LOG"] = str(perf_log.resolve())
    os.environ["COH2_GYM_MODEL_PATH"] = str(args.model.resolve())
    os.environ["COH2_GYM_TRAJ_DIR"] = str(args.traj_dir.resolve())
    os.environ["COH2_GYM_FACTION"] = args.faction
    os.environ["COH2_GYM_DIFF"] = str(args.diff)
    os.environ["COH2_GYM_MAP_IDX"] = str(args.map_idx)
    os.environ["COH2_GYM_WORKER_ID"] = str(args.worker_id)
    os.environ["COH2_GYM_EXPLORE"] = str(args.explore)
    os.environ["COH2_GYM_TEMP_MAC"] = str(args.temp_mac)
    os.environ["COH2_GYM_TEMP_MIC"] = str(args.temp_mic)
    os.environ["COH2_GYM_TEMP_PT"] = str(args.temp_pt)
    os.environ["COH2_GYM_TEMP_GATE"] = str(args.temp_gate)

    user = Path(manifest["user_data"])
    bridge = Path(os.getenv("COH2_GYM_BRIDGE", BRIDGE_DLL)).resolve()
    if not args.tactical_branch and bridge.parent.parent.parent.name=="tactical":
        raise ValueError("tactical DLL requires --tactical-branch")
    if args.tactical_branch:
        bridge = tactical_branch.BRIDGE.resolve(strict=True)
        blocker = user/"playback"/"temp.rec"/"no_recording"
        blocker.parent.mkdir(parents=True,exist_ok=False)
        blocker.touch()
    cfg = NativeAdapterConfiguration(
        policy_path=Path(manifest["authorization"]),
        arguments=("-multiple_instances", "-userdir", str(user), "-window", "-nomovies", "-refresh", "60") + PRUNE_FLAGS,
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
        isolate_game_desktop=True,
        visibility_probe_enabled=False,
        bootstrap_timeout=180.0,
        bridge_time_scale=1.0,
        user_data_root=user,
        replay_root=user / "playback",
        game_module_name="Coh2Battle.exe",
    )
    adapter = PinnedNativeRuntimeAdapter(cfg)
    if args.tactical_v2:
        request = tactical_branch.training_request(args.map, args.faction)
    elif use_human_vs_ai:
        request = build_1v1_request(map_id=args.map, own_faction=args.faction, diff=1 if args.selfplay_german else args.diff, tickets=args.tickets, episode_timeout=600.0)
    else:
        req_opts = argparse.Namespace(
            map=args.map, tickets=args.tickets, speed=200.0, episodes=1,
            export_replay=False, episode_timeout=600.0,
        )
        request = build_3slot_request(req_opts)
        legacy = args.summary_out is not None and not args.explore and os.getenv("COH2_GYM_LEGACY_EVAL") == "1"
        new_slots = german_slots(request.lobby.slots, args.diff, legacy)
        request = replace(
            request,
            lobby=replace(request.lobby, slots=new_slots),
            runtime=replace(request.runtime, disable_rendering=True),
        )
    if args.archive_replays:
        request = replace(request, runtime=replace(request.runtime, save_replays=True))
    if args.tactical_branch and (request.runtime.save_replays or request.runtime.export_replays_to_playback
                                 or not cfg.isolate_game_desktop or "-nosound" not in cfg.arguments):
        raise RuntimeError("unsafe tactical session")
    job_dir = args.run_dir / f"job_w{args.worker_id:02d}"
    job_dir.mkdir(parents=True, exist_ok=True)
    script_path = job_dir / "promoter_session.lua"
    script_path.write_text(_render_hosted_match_lua(request), encoding="utf-8", newline="\n")

    shadow = None
    os.environ.pop("COH2_GYM_SHADOW_QUEUE", None)
    if args.faction == "soviet" and os.getenv("COH2_GYM_DUPLEX_MJA"):
        from duplex_live import Shadow
        inbox = os.getenv("COH2_GYM_DUPLEX_INPUT")
        output = args.run_dir if os.getenv("COH2_GYM_DUPLEX_SINGLE") else job_dir
        shadow = Shadow(os.environ["COH2_GYM_DUPLEX_MJA"], output/"duplex_live.jsonl",
                        Path(inbox) if inbox else None)
    try:
        session = adapter.launch(request, job_dir)
    except BaseException:
        if shadow:
            shadow.close()
        raise
    results = []
    last_seq = None
    floor_mtime = None
    ep = 0
    saving_replay = False
    try:
        auth = adapter.authorize(session)
        if not auth.native_path_intact:
            print(f"[W{args.worker_id:02d} ERR] auth failed: {auth}", flush=True)
            return 2
        bridge_log = Path(tempfile.gettempdir()) / f"coh2_frame_bridge_{session.pid}.log"
        print(f"[W{args.worker_id:02d}] pid={session.pid} burst={args.burst} "
              f"threads=2 initial_gen={gen} diff={args.diff}", flush=True)
        while not _STOP and not args.stop_file.exists():
            if args.max_episodes > 0 and ep >= args.max_episodes:
                break
            if args.max_episodes == 0 and args.recycle_every > 0 and ep >= args.recycle_every:
                print(f"[W{args.worker_id:02d}] recycling cleanly after {ep} episodes (RAM hygiene)", flush=True)
                break
            ep += 1
            t0 = time.perf_counter()
            if ep > 1:
                if not args.archive_replays:
                    adapter.restart_to_frontend(session, scenario=request.lobby.map.scenario, settle_seconds=1.0)
                floor_mtime = time.time()
            started = time.time()
            offset = bridge_log.stat().st_size if bridge_log.exists() else 0
            boot = adapter.bootstrap(
                session, request, script_path, ep,
                minimum_mtime=floor_mtime,
                maximum_status_sequence=last_seq if ep > 1 else None,
            )
            if boot.failure or not boot.start_called:
                print(f"[W{args.worker_id:02d} ERR] ep={ep} boot failed: {boot.failure}", flush=True)
                return 3
            t_boot = time.perf_counter() - t0
            winner = None
            last_st = None
            tp0 = time.perf_counter()
            checked = offset
            while time.perf_counter() - tp0 < args.ep_timeout:
                if shadow and shadow.error:
                    raise RuntimeError("shadow stream failed") from shadow.error
                if (args.selfplay_german or args.tactical_branch) and bridge_log.exists():
                    with bridge_log.open("rb") as log:
                        log.seek(checked)
                        chunk = log.read()
                        if b"FATAL_" in chunk or b" ERR:" in chunk:
                            print(f"selfplay verification failed ep={ep}", flush=True)
                            return 6
                        checked = max(offset, log.tell() - 16)
                if _STOP or args.stop_file.exists():
                    break
                st = adapter.observer_status(session)
                if st is not None:
                    last_st = st
                    last_seq = st.sequence
                    wv, _ = st.winner()
                    if wv is not None:
                        winner = wv
                        break
                time.sleep(0.25)
            if winner is None:
                if _STOP or args.stop_file.exists():
                    break
                print(f"[W{args.worker_id:02d} WARN] ep={ep} timeout after {args.ep_timeout:.0f}s; recycling worker", flush=True)
                return 4
            # Verify this PID's atomic trajectory publication, even when the trainer
            # has already consumed the file. Never reuse a previous episode's proof.
            deadline = time.monotonic() + 5.0
            committed = f"GYM_TRAJ_COMMIT ep={ep} ".encode()
            commit_ok = True
            while time.monotonic() < deadline:
                with bridge_log.open("rb") as log:
                    log.seek(offset)
                    fresh = log.read()
                if args.selfplay_german:
                    if b"FATAL_" in fresh or b" ERR:" in fresh:
                        return 6
                    if (fresh.count(committed) == 2 and b"SELFPLAY_VERIFIED" in fresh
                            and b"SELFPLAY_COMMIT" in fresh and b"OPP_AI_VERIFIED" not in fresh):
                        break
                elif committed in fresh:
                    break
                time.sleep(0.05)
            else:
                print(f"[W{args.worker_id:02d} ERR] ep={ep} missing trajectory commit", flush=True)
                if not args.archive_replays:
                    return 5
                # A missing learning record invalidates the evaluation, but
                # the native replay of this finished world is independent.
                commit_ok = False
            t_match = time.perf_counter() - t0 - t_boot
            own_team_1b = 1 if use_human_vs_ai else 2
            won = (winner == own_team_1b)
            tickers = list(last_st.tickers[:2]) if last_st and last_st.tickers else [None, None]
            rec = {
                "worker": args.worker_id, "pid": session.pid, "ep": ep, "map": args.map,
                "faction": args.faction, "diff": args.diff,
                "won": won, "winner_team": winner, "own_team": own_team_1b, "tickers": tickers,
                "boot_s": round(t_boot, 2), "match_s": round(t_match, 2),
            }
            if args.selfplay_german:
                rec.update(matchup="selfplay", diff=4, policy_profile=3)
            if args.archive_replays:
                from replay_archive import archive_replay
                # Close the writer for *this* episode before another world can reuse temp.rec.
                saving_replay = True
                adapter.restart_to_frontend(session, scenario=request.lobby.map.scenario, settle_seconds=1.0)
                rec["replay"] = archive_replay(user, args.run_dir.parent, faction=args.faction,
                    started=started, winner=winner, tickers=tickers, own_team=own_team_1b,
                    export=args.export_playback)
                saving_replay = False
                if not commit_ok:
                    return 5
            results.append(rec)
            label = "SOV vs GER" if args.selfplay_german else f"{args.faction[:3].upper()} d={args.diff}"
            print(
                f"[W{args.worker_id:02d} {label} {args.map[:10]} ep={ep}] "
                f"{'WIN' if won else 'LOSS'} vp={tickers} boot={t_boot:.1f}s match={t_match:.1f}s",
                flush=True,
            )
    finally:
        try:
            closed = adapter.shutdown(session)
            if args.tactical_branch:
                if (not closed.process_exited or not closed.loose_files_restored or closed.details.get("failures")
                        or not blocker.is_file() or any(p.is_file() for p in user.rglob("*.rec"))):
                    raise RuntimeError("incomplete tactical shutdown or replay guard failure")
                print(f"[{'TTC2' if args.tactical_v2 else 'P4'}] pid={session.pid} private={cfg.isolate_game_desktop} exited=1 rec=0 "
                      f"bridge={cfg.expected_hook_sha256}",flush=True)
        except Exception as exc:
            if args.tactical_branch:
                raise
            print(f"[W{args.worker_id:02d} WARN] shutdown err: {exc}", flush=True)
        try:
            log_dir.rmdir()
        except OSError:
            pass
        if os.getenv("COH2_GYM_ARCHIVES") and not saving_replay:
            from isolated_stage import clean_private
            clean_private(worker_root)

        if shadow:
            shadow.close()

    if args.summary_out is not None:
        gym_ends = []
        for lf in (job_dir / "native_logs").glob(f"coh2_frame_bridge_{session.pid}.log"):
            for ln in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "GYM_EP_END" in ln:
                    gym_ends.append(ln)
        args.summary_out.write_text(
            json.dumps({"episodes": results, "gym_ep_ends": gym_ends}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
