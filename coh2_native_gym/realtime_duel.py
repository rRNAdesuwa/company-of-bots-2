"""One visible, optionally audible 1x duel per private process. No training or weight writes."""
from __future__ import annotations

import argparse
import ctypes
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import time

import isolated_stage
import smoke_gym
from promoter_coh2.native_adapter import NativeAdapterConfiguration, PinnedNativeRuntimeAdapter
from replay_archive import archive_replay
from spectator_probe import CAPABILITY_MARKER_NAME, _render_hosted_match_lua

GYM = Path(__file__).resolve().parent
VISIBLE_BRIDGE = GYM / "hook/build/realtime/bin/Release/coh2_fastsim_bridge.dll"
TACTICAL_BRIDGE = GYM / "hook/build/realtime_tactical/bin/Release/coh2_fastsim_bridge.dll"
TACTICAL_BEST = {
    "soviet": GYM / "checkpoints_p4_league_r3_20261217_020154_753/round_00006/soviet/tactical_branch_v1.bin",
    "german": GYM / "checkpoints_p4_league_r4_20261217_045414_991/round_00018/german/tactical_branch_v1.bin",
}
P4_SHA256 = {
    "soviet": "ffd4b1a739516fca3e76b3d0516b12aad1732e3cfd4ef2333ede267c468ca1ba",
    "german": "1c61ddfdcc1aa84d2ab0ace6d3d02e71fe6bc671f8083a519367be8e25e10c93",
}
V2_BRIDGE = GYM / "hook/build/realtime_tactical_v2/bin/Release/coh2_fastsim_bridge.dll"
DUPLEX = GYM.parent / "coh2_multimodal_jepa/verified/phase3/unified_duplex.mja"
CHAMPIONS = {
    "soviet": GYM / "checkpoints_sov_d3_unsat_20261215_120759/best_soviet_lnn_moe.bin",
    "german": GYM / "checkpoints_ost_d3_duel_r5_20261216_021816_400/ostheer_lnn_moe.bin",
}
CHAMPION_SHA256 = {
    "soviet": "4074c064684d4bbcad4fc2603cae350cdecfc92cb92d54810fea25ef4c91f76d",
    "german": "2899617fe87dd072378a8686488db18baa1fa94089d5493d8bd259e5445b00e5",
}


def map_index(map_id):
    from train_native import DEFAULT_MAPS
    from promoter_coh2.lobby import MAP_CATALOG
    return (DEFAULT_MAPS + sorted(set(MAP_CATALOG) - set(DEFAULT_MAPS))).index(map_id)


def tactical_weights(faction, path, v2=False):
    if v2:
        import tactical_v2_ppo as ppo
        default = ppo.latest(faction) if path is None else path
    else:
        import tactical_ppo_update as ppo
        default = TACTICAL_BEST[faction]
    path = (path or default).resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not v2 and path == default.resolve() and digest != P4_SHA256[faction]:
        raise ValueError("P4 champion fingerprint mismatch")
    try:
        generation, _ = ppo.load(path, int(faction == "german"))
    except (struct.error, ValueError) as exc:
        raise ValueError(f"Invalid {faction} tactical weights: {path}") from exc
    return dict(path=str(path), gen=generation, sha256=digest, format="TTC2" if v2 else "TTC1",
                sample=False, temperature=1.0)


class VisibleAdapter(PinnedNativeRuntimeAdapter):
    """The base adapter adds -window unconditionally, even for a presenting game."""
    def _background_arguments(self):
        args = super()._background_arguments()
        cfg = self.configuration
        if cfg.hide_game_window or cfg.isolate_game_desktop or cfg.launch_via_steam:
            raise ValueError("Visible direct launch only")
        if "-window" in cfg.arguments:
            return args
        # Keep the base argument filtering, preflight, Steam registration and authorization.
        return tuple(arg for arg in args if arg.casefold() != "-window")


def desktop_mode():
    # DEVMODEW, ENUM_CURRENT_SETTINGS. Physical pixels even with desktop DPI scaling.
    mode = ctypes.create_string_buffer(220)
    struct.pack_into("<H", mode, 68, len(mode))  # dmSize
    if not ctypes.windll.user32.EnumDisplaySettingsW(None, -1, mode):
        raise OSError("Cannot read primary display mode")
    width, height, _, hz = struct.unpack_from("<4I", mode, 172)
    if not width or not height or hz < 2:
        raise ValueError("Incomplete desktop mode")
    return width, height, hz


def demo_display(user, windowed):
    if windowed:
        return {"windowed": True}, ("-window", "-refresh", "60")
    width, height, hz = desktop_mode()
    path = user / "configuration_system.lua"
    if path.resolve() != path or path.stat().st_nlink != 1 or path.parent.name != "user":
        raise ValueError("Expected private display configuration")
    data = path.read_bytes()
    for key, value in dict(window=0, width=width, height=height,
                           refreshratenumerator=hz*100, refreshratedenominator=100).items():
        pattern = rb'(setting\s*=\s*"' + key.encode() + rb'"\s*,\s*value\s*=\s*)\d+'
        data, n = re.subn(pattern, lambda m: m[1] + str(value).encode(), data)
        if n != 1:
            raise ValueError(f"Expected one private display setting {key}")
    path.write_bytes(data)
    return dict(windowed=False, width=width, height=height, hz=hz), ()


@contextmanager
def duel_record(batch, result, duplex):
    """Open the reader before launch and drain only after the game writer has exited."""
    shadow = None
    try:
        if duplex:
            from duplex_live import Shadow
            output = batch / "duplex_live.jsonl"
            result["duplex"] = dict(path=str(output), weights=str(DUPLEX),
                                    sha256=hashlib.sha256(DUPLEX.read_bytes()).hexdigest())
            shadow = Shadow(DUPLEX, output, group_text=True)
        yield
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            if shadow is not None:
                try:
                    result["duplex"].update(shadow.close())
                except Exception as exc:
                    result["duplex"]["error"] = str(exc)
                    if not failed:
                        raise
        finally:
            log = Path(result.get("log", ""))
            if log.is_file():
                result["readback"] = action_summary(log.read_text("utf8", errors="replace"))
            (batch / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


@contextmanager
def duel_environment(stage, batch, faction, diff, model, worker_id, traj_dir, tactical=None, map_idx=0):
    logs = batch / "bridge"
    logs.mkdir()
    old_temp = tempfile.tempdir
    settings = {
        "COH2_LOOP_LOCAL_PARTY": "1", "COH2_LOOP_LOCAL_ONLY": "1", "COH2_LOOP_OFFLINE": "1",
        "PROMOTER_FOW_PROBE": "0", "COH2_FASTSIM_BURST": "1", "COH2_FASTSIM_NOSLEEP": "0",
        "COH2_FASTSIM_SKIP_UI": "0", "COH2_FASTSIM_LOG": str(batch / f"perf_{faction}_rt.log"),
        "COH2AILAB_LOG_DIR": str(logs), "COH2_GYM_MODEL_PATH": str(model),
        "COH2_GYM_TRACE_DIR": str(batch), "COH2_GYM_TRAJ_DIR": str(traj_dir),
        "COH2_GYM_FACTION": faction, "COH2_GYM_DIFF": str(diff), "COH2_GYM_EXPLORE": "0",
        "COH2_GYM_WORKER_ID": str(worker_id), "COH2_GYM_MAP_IDX": str(map_idx),
        "COH2_GYM_GERMAN_1V1": "1" if faction == "german" else None,
        "COH2_GYM_VISIBLE_DUEL_STAGE": str(stage) if faction == "german" else None,
        "COH2_LOOP_GERMAN_1V1": None, "COH2_GYM_LEGACY_EVAL": None,
        "COH2_GYM_SHADOW_QUEUE": None, "COH2_GYM_SELFPLAY": None, "COH2_GYM_HF_BIAS": None,
    }
    if tactical is not None:
        settings.update(COH2_TACTICAL_SOVIET=None, COH2_TACTICAL_GERMAN=None,
                        COH2_TACTICAL_TEMP="1", COH2_TACTICAL_SAMPLE="0", COH2_TACTICAL_SEED="42")
        settings["COH2_TACTICAL_" + faction.upper()] = tactical["path"]
    previous = {k: os.getenv(k) for k in settings}
    def apply(values):
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    try:
        tempfile.tempdir = str(logs)
        apply(settings)
        yield logs
    finally:
        apply(previous)
        tempfile.tempdir = old_temp


def verify_roster(status, faction, diff):
    players = sorted(status.players, key=lambda p: p["team_zero_based"])
    other = "soviet" if faction == "german" else "german"
    if (len(players) != 2 or status.starting_resources != "standard" or
            [(p["team_zero_based"], p["race"], p["human"], p["ai_enabled"], p["ai_is_ai_player"])
             for p in players] != [(0, faction, True, False, False), (1, other, False, True, True)] or
            players[1]["ai_difficulty"] != diff):
        raise RuntimeError(f"Unexpected live roster at seq={status.sequence}: {players}")
    return players


def verify_start(log, faction, diff, generation, tactical_gen=None):
    for line in log.splitlines():
        if any(x in line for x in ("Gym_Init FAILED", "Gym_Init ERR", "FATAL_", "Gym_Tick ERR", "Gym_Step ERR")):
            raise RuntimeError(line)
    if "GYM_STEP #1 " not in log:
        return False
    required = ["DUEL_ROSTER players=2 ownHuman=true oppHuman=false oppIsAI=true",
                f"isAI=true aiEnabled=true reqDiff={diff} actualDiff={diff}",
                f"team=0 race={faction} aiEnabled=false oppRace=",
                f"Gym_Init OK fac={faction} diff={diff} ownTeam=0",
                "GYM_POLICY explore=0"]
    if not re.search(rf"hot-loaded model=.* fac={int(faction == 'german')} gen={generation}\b", log):
        raise RuntimeError("The requested model was not loaded")
    if tactical_gen is not None:
        marker = (f"TACTICAL_LOAD ep=1 fac={int(faction == 'german')} base={generation} "
                  f"gen={tactical_gen} sample=0 temp=1.000000")
        if log.count("TACTICAL_LOAD ") != 1 or not any(line.endswith(marker) for line in log.splitlines()):
            raise RuntimeError(f"Missing or incorrect tactical opening: {marker}")
    if faction == "german":
        required += ["GERMAN_DUEL roster_default=allies", "GERMAN_DUEL roster_default=restored"]
    if diff == 3:
        required.append("SLOT_RATES ownDiff=0 ownFuel=4.00")
    missing = [x for x in required if x not in log]
    if missing:
        raise RuntimeError(f"Missing opening evidence: {missing}")
    return True


def _watch(adapter, session, log, result, faction, diff, generation, smoke_seconds):
    start = progress = time.monotonic()
    verified = roster_ok = False
    while True:
        now = time.monotonic()
        if not verified:
            opening = log.read_text("utf-8", errors="replace")
            verified = verify_start(opening, faction, diff, generation, result.get("tactical", {}).get("gen"))
            if verified:
                verify_assets(result, opening)
            result["opening_verified"] = verified
            if not verified and now - start > 30:
                raise TimeoutError("No verified Gym_Step in 30 seconds")
        st = adapter.observer_status(session)
        if st is not None and st.sequence > result["sequence"]:
            progress = now
            result.update(sequence=st.sequence, tickers=list(st.tickers[:2]))
            winner, source = st.winner()
            if st.sequence >= 6 and (winner is None or not roster_ok):
                players = verify_roster(st, faction, diff)
                roster_ok = True
                print(f"[LIVE {faction} +{now-start:.1f}s] seq={st.sequence} vp={result['tickers']} "
                      f"own_squads={players[0]['squad_count']}", flush=True)
            if winner is not None:
                if not verified or not roster_ok:
                    raise RuntimeError("Terminal observer without a verified opening")
                result.update(winner_team=winner, winner_source=source)
                return
        if now - progress > 35:
            raise TimeoutError(f"Observer stopped advancing at seq={result['sequence']}")
        if smoke_seconds and now - start >= smoke_seconds:
            if not verified or result["sequence"] < 7:
                raise RuntimeError("Smoke ended without verified observer progress")
            return
        if now - start > 3600:
            raise TimeoutError("No natural outcome in 3600 seconds")
        time.sleep(0.25)


def verify_assets(result, log):
    """Cross-check the native path where available. TTC1 logs its generation only."""
    paths = re.findall(r"hot-loaded model=(.+?) fac=\d+ gen=\d+", log)
    if paths != [result["model_path"]]:
        raise RuntimeError("Unexpected native base path or reload")
    info = result.get("tactical")
    if info:
        key = "COH2_TACTICAL_" + result["faction"].upper()
        if os.getenv(key) != info["path"]:
            raise RuntimeError("Tactical path changed after configuration")
        info["load_evidence"] = "private environment and native generation"
        if info["format"] == "TTC2":
            expected = f"TTC2_MODEL path={info['path']} dim=157 map={result['map_idx']}"
            if log.count("TTC2_MODEL ") != 1 or not any(line.endswith(expected) for line in log.splitlines()):
                raise RuntimeError("Unexpected TTC2 path or map")
            info["load_evidence"] = "native path, map and generation"
    result["load_evidence"] = "native base path and generation, adapter-pinned DLL"


def action_summary(log):
    """Count unique decisions, even on an interrupted demo without a commit."""
    events = {}
    for kind, ident, act, tail in re.findall(
            r"(?:P4|TTC2)_(PICK|READ) side=\w+ t=[\d.]+ id=(\d+) sid=\d+ act=(\d+) (.*)", log):
        key = (int(act), int(ident))
        seen = events.setdefault(key, set())
        if kind == "READ" and (match := re.match(r"status=(\d+)\b", tail)):
            seen.add(int(match[1]))
    counts = {}
    for (a, _), seen in events.items():
        row = counts.setdefault(a, dict(choices=0, dispatched=0, rejected=0, product=0,
                                        confirmed=0, unconfirmed=0))
        row["choices"] += 1
        for k, status in (("dispatched", 1), ("rejected", 3), ("product", 4), ("confirmed", 2)):
            row[k] += int(status in seen)
        row["unconfirmed"] += int(a != 0 and not seen.intersection({2, 3}))
    return dict(by_action=counts, source="native PICK/READ", confirmation="status=2 only")


def consume_tactical_demo(result, folder, worker_id):
    """Validate both commits from this private process. Only the summary survives."""
    import selfplay
    if result["tactical"]["format"] == "TTC2":
        import tactical_v2_ppo as ppo
    else:
        import tactical_ppo_update as ppo

    side = int(result["faction"] == "german")
    info = result["tactical"]
    path = Path(info["path"])
    if selfplay.digest(path) != info["sha256"]:
        raise RuntimeError("Tactical weights changed during the duel")
    log = Path(result["log"]).read_text("utf-8", errors="replace")
    if any(token in log for token in ("FATAL_", " ERR:", "fallback fresh init", "GYM_TRAJ_ERROR")):
        raise RuntimeError("Tactical duel reported a bridge error")
    if result["winner_team"] is None:
        return  # Short windowed smoke has no natural end or committed episode.
    pid = result["pid"]
    key = f"w{worker_id:02d}_p{pid}_e0001"
    file, = folder.glob(f"traj_{key}_*.traj")
    row, _ = selfplay.read_v4(file, side, result["gen"], diff=3)
    if ((row["worker"], row["ep"], row["map_idx"]) != (worker_id, 1, result["map_idx"])
            or (row["sign"] > 0) != (result["winner_team"] == 1)
            or list(row["vp"]) != result["tickers"]):
        raise RuntimeError("Demo outcome and V4 trajectory differ")
    ep = ppo.consume(folder / f"tac_{key}.ttraj", path, side, row, pid, False, 1.)
    if info["format"] == "TTC1":
        ppo.attach_windows(ep, ppo.read_windows(log, [side], [1])[1, side], row)
    summary = row["tactical"]
    commit = f"TACTICAL_COMMIT ep=1 fac={side} gen={info['gen']} decisions={summary['decisions']}"
    if log.count("TACTICAL_COMMIT ") != 1 or not any(line.endswith(commit) for line in log.splitlines()):
        raise RuntimeError(f"Missing or incorrect tactical commit: {commit}")
    info["trajectory_sha256"] = summary.pop("sha256")
    info.update(summary)
    print(f"[{info['format']}] gen={info['gen']} choices={info['choices']} effective={info['effective']}", flush=True)


def run_one_realtime(faction: str, model_path: Path, out_root: Path,
                     map_id: str = "across_the_rhine_2v2", diff: int = 3, tickets: int = 500,
                     *, export_playback=False, smoke_seconds=0, worker_id=0, episode=1, traj_dir=None,
                     windowed=False, duplex=True, tactical_branch=True, tactical_model: Path | None = None,
                     with_sound=False, tactical_v2=False, tactical_v2_model: Path | None = None):
    if faction not in CHAMPIONS or diff not in smoke_gym.DIFF_NAMES:
        raise ValueError("Invalid faction or difficulty")
    if smoke_seconds and not 30 <= smoke_seconds <= 60:
        raise ValueError("Smoke duration must be between 30 and 60 seconds")
    model = model_path.resolve(strict=True)
    data = model.read_bytes()
    magic, seat, gen, _, count = struct.unpack_from("<16s4i", data)
    if (not magic.startswith(b"COH2LNNMOE_V1") or seat != int(faction == "german") or
            count not in (96472, 97961) or len(data) != 48 + count * 4):
        raise ValueError(f"Invalid model or faction: {model}")
    map_idx = map_index(map_id)
    if (tactical_v2_model and not tactical_v2) or (tactical_v2 and tactical_model):
        raise ValueError("TTC1 and TTC2 overrides require their corresponding mode")
    tactical = None
    bridge = VISIBLE_BRIDGE if faction == "german" else smoke_gym.BRIDGE_DLL
    if tactical_branch or tactical_v2:
        if diff != 3 or tickets != 500 or hashlib.sha256(data).hexdigest() != CHAMPION_SHA256[faction]:
            raise ValueError("Tactical demos require the frozen faction champion, expert difficulty and 500 VP")
        tactical = tactical_weights(faction, tactical_v2_model if tactical_v2 else tactical_model, tactical_v2)
        bridge = V2_BRIDGE if tactical_v2 else TACTICAL_BRIDGE
    elif tactical_model is not None:
        raise ValueError("--tactical-model requires --tactical-branch")
    bridge = bridge.resolve(strict=True)
    output = out_root.resolve()
    batch = output / (f"rt_{faction}_d{diff}" + (f"_w{worker_id:02d}" if worker_id else "")
                      + (f"_e{episode:04d}" if episode > 1 else ""))
    batch.mkdir(parents=True, exist_ok=False)
    traj_dir = (traj_dir or batch / "trajs").resolve()
    traj_dir.mkdir(parents=True, exist_ok=True)
    job = batch / f"job_{faction}_rt"
    job.mkdir()
    scar = batch / f"rl_gym_{faction}_d{diff}.scar"
    request = smoke_gym.build_1v1_request(map_id, faction, diff, tickets, episode_timeout=3600.0)
    request = replace(request, runtime=replace(request.runtime, speed=1.0, disable_rendering=False,
                                              suppress_present=False, save_replays=True))
    if issues := request.validate():
        raise ValueError(issues)
    script = job / "promoter_session.lua"
    script.write_text(_render_hosted_match_lua(request), encoding="utf-8", newline="\n")
    # Never glob-delete files in a caller's shared trajectory directory.
    scratch = tempfile.TemporaryDirectory(dir=traj_dir) if tactical else nullcontext(traj_dir)
    with scratch as traces, isolated_stage.private_archive_pool(human=True, preserve_on_error=True):
        stage = Path(os.environ["COH2_GYM_ARCHIVES"]).parent / f"stage_{os.getpid()}"
        with duel_environment(stage, batch, faction, diff, model, worker_id, traces, tactical, map_idx) as logs:
            if tactical_v2:
                from tactical_v2_scar import build_gym_scar
                build_gym_scar(scar, faction, diff, german_1v1=faction == "german")
            else:
                smoke_gym.build_gym_scar(scar, faction, diff, german_1v1=faction == "german",
                                         tactical_branch=tactical_branch, tactical_r3=tactical_branch)
            manifest = isolated_stage.stage_private(stage, scar, True)
            isolated_stage.select_duel_faction(stage, faction)
            smoke_gym.register_battle_build(manifest)
            user = Path(manifest["user_data"])
            display, display_flags = demo_display(user, windowed)
            required = ("-nomovies",) if with_sound else ("-nomovies", "-nosound", "-nospeech", "-nospeechcache")
            cfg = NativeAdapterConfiguration(
                policy_path=Path(manifest["authorization"]),
                arguments=("-multiple_instances", "-userdir", str(user), *display_flags, *required),
                required_steam_launch_options=(("-window",) if windowed else ()) + required, launch_via_steam=False,
                hook_dll=bridge, expected_hook_sha256=hashlib.sha256(bridge.read_bytes()).hexdigest(),
                control_pipe_prefix="COH2AILAB_LOOP_CTL_", bootstrap_marker_name=CAPABILITY_MARKER_NAME,
                session_scar_path=Path(manifest["scar"]), expected_session_scar_sha256=manifest["scar_sha256"],
                capability_session_observer=True, session_loop=True, hide_game_window=False,
                isolate_game_desktop=False, visibility_probe_enabled=False, bootstrap_timeout=180.0,
                restart_timeout=12.0, bridge_time_scale=1.0, user_data_root=user,
                replay_root=user / "playback", game_module_name="Coh2Battle.exe")
            adapter = VisibleAdapter(cfg)
            started = time.time()
            result = dict(ep=episode, faction=faction, diff=diff, gen=gen, started=started,
                          map_id=map_id, map_idx=map_idx, scenario=request.lobby.map.scenario,
                          tactical_mode=tactical["format"] if tactical else "off", scar_sha256=manifest["scar_sha256"],
                          model_path=str(model), bridge_path=str(bridge), opening_verified=False,
                          commander=dict(offline=True, loadout_verified=False, selection_enabled=False,
                                         note="No verified offline commander handoff. Slots not inferred."),
                          model_sha256=hashlib.sha256(data).hexdigest(), bridge_sha256=cfg.expected_hook_sha256,
                          safe_reverse=os.getenv("COH2_GYM_SAFE_REVERSE")=="1",
                          at_audit=os.getenv("COH2_GYM_AT_AUDIT")=="1",
                          args=cfg.arguments, display=display, winner_team=None, tickers=None, sequence=-1)
            if tactical:
                result["tactical"] = tactical
            with duel_record(batch, result, duplex):
                _play(adapter, request, script, job, user, logs, output, result, smoke_seconds, export_playback)
                if (hashlib.sha256(model.read_bytes()).hexdigest() != result["model_sha256"] or
                        hashlib.sha256(bridge.read_bytes()).hexdigest() != result["bridge_sha256"]):
                    raise RuntimeError("Model or bridge changed during the duel")
                if tactical:
                    consume_tactical_demo(result, Path(traces), worker_id)
            return result


def _play(adapter, request, script, job, user, logs, output, result, smoke_seconds, export_playback):
    faction, diff, gen, started = (result[k] for k in ("faction", "diff", "gen", "started"))
    session = adapter.launch(request, job)
    result["pid"] = session.pid
    log = logs / f"coh2_frame_bridge_{session.pid}.log"
    archived = job / "native_logs" / log.name
    result["log"] = str(archived)
    status = user / "__promoter_session_observer.txt"
    try:
        if not adapter.authorize(session).native_path_intact:
            raise RuntimeError("Session authorization failed")
        boot = adapter.bootstrap(session, request, script, 1)
        if boot.failure or not boot.start_called:
            raise RuntimeError(f"Bootstrap failed: {boot}")
        result["boot_s"] = round(time.time() - started, 2)
        print(f"[1.00x] {faction} gen={gen} pid={session.pid} boot={result['boot_s']}s", flush=True)
        _watch(adapter, session, log, result, faction, diff, gen, smoke_seconds)
        result["match_s"] = round(time.time() - started - result["boot_s"], 2)
        if result["winner_team"] is not None:
            # Preserve a replay even on a missing training trace. Do not
            # count a success until the bridge has closed the episode.
            deadline = time.monotonic() + 5.0
            while True:
                tail = log.read_text("utf-8", errors="replace")
                result["trajectory_committed"] = (
                    "GYM_EP_END ep=1 " in tail and f"GYM_TRAJ_COMMIT ep=1 gen={gen}" in tail)
                if result["trajectory_committed"] or time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
        # Unload the world so the native writer closes the tick stream.
        # restart_to_frontend clears the observer file. Save it first.
        shutil.copy2(status, job)
        adapter.restart_to_frontend(session, scenario=request.lobby.map.scenario, settle_seconds=0.5)
    finally:
        try:
            closed = adapter.shutdown(session)
            result["exited"] = closed.process_exited
            if not closed.process_exited or not closed.loose_files_restored or closed.details.get("failures"):
                raise RuntimeError(f"Incomplete shutdown: {closed}")
        finally:
            for path in (status, user / "warnings.log"):
                if path.is_file():
                    shutil.copy2(path, job)
            if result["winner_team"] is not None or (user / "playback/temp.rec").exists():
                result["replay"] = archive_replay(
                    user, output, faction=faction, started=started, winner=result["winner_team"],
                    tickers=result["tickers"], export=export_playback)
    if "replay" not in result:
        raise RuntimeError("Missing native replay")
    if result.get("trajectory_committed") is False:
        raise RuntimeError("Replay saved, but missing GYM_EP_END or GYM_TRAJ_COMMIT")
    for line in archived.read_text("utf-8", errors="replace").splitlines():
        if any(k in line for k in ("OWN_CONTROL", "OPP_AI_VERIFIED", "GYM_EP_END", "GYM_TRAJ_COMMIT")):
            print(line, flush=True)
    print(f"[DONE] {faction} team={result['winner_team']} vp={result['tickers']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faction", choices=["both", *CHAMPIONS], default="both")
    parser.add_argument("--map", default="across_the_rhine_2v2", help="Map id for the duel")
    parser.add_argument("--export-playback", action="store_true", help="Also export natural finishes to Documents")
    parser.add_argument("--windowed", action="store_true", help="Use the small debug window")
    parser.add_argument("--with-sound", action="store_true", help="Keep game audio/speech enabled")
    parser.add_argument("--no-duplex", action="store_true", help="Disable read-only Phase 3 commentary")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tactical-branch", action=argparse.BooleanOptionalAction, default=True,
                      help="P4 by default (Soviet R3 round 6, German R4 round 18)")
    mode.add_argument("--tactical-v2", action="store_true", help="Use the independent TTC2 actor")
    parser.add_argument("--tactical-v2-model", type=Path, help="Single-faction TTC2 checkpoint")
    parser.add_argument("--tactical-model", type=Path,
                        help="Override the P4 .bin for one explicitly selected faction")
    parser.add_argument("--smoke-seconds", type=int, choices=range(30, 61), metavar="30..60", default=0)
    parser.add_argument("--out-root", type=Path)
    args = parser.parse_args()
    if args.smoke_seconds and args.faction == "both":
        parser.error("Select one faction for a short smoke")
    if args.tactical_v2:
        args.tactical_branch = False
    if args.tactical_v2_model and (not args.tactical_v2 or args.faction == "both"):
        parser.error("--tactical-v2-model requires --tactical-v2 and a single --faction")
    if args.tactical_model and (not args.tactical_branch or args.faction == "both"):
        parser.error("--tactical-model requires --tactical-branch and a single --faction")
    out = args.out_root or GYM / time.strftime("eval_realtime_d3_%Y%m%d_%H%M%S")
    for faction, model in CHAMPIONS.items():
        if args.faction in ("both", faction):
            run_one_realtime(faction, model, out, map_id=args.map, export_playback=args.export_playback,
                             smoke_seconds=args.smoke_seconds, windowed=args.windowed, duplex=not args.no_duplex,
                             tactical_branch=args.tactical_branch, tactical_model=args.tactical_model,
                             tactical_v2=args.tactical_v2, tactical_v2_model=args.tactical_v2_model,
                             with_sound=args.with_sound)


if __name__ == "__main__":
    main()
