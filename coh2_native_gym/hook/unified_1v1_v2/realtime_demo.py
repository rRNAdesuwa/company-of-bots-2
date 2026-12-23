"""One visible Unified 1v1 game. --dry-run never stages or launches the game."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import ctypes
from dataclasses import replace
from datetime import datetime
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import sys
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1]
BUILD = GYM / "hook/build/realtime_unified_1v1_v2"
BRIDGE = BUILD / "bin/Release/coh2_fastsim_bridge.dll"
BRIDGE_SHA = BRIDGE.with_suffix(".sha256").read_text().strip()
DUPLEX_SHA = "bd9129e79516c52d3c51e13df34a9ef4efbe6ff31c109b7e70ac39bb5496ba99"
OUTPUT = BUILD / "demos"
DEFAULTS = {h:(BUILD/(h+'.bin'),g) for h,g in [('soviet',1639),('german',1645)]}
from reporting import collect, FAIRNESS
LABELS = dict(reverse="倒车", green="绿盾", sandbag="沙包", merge="补员（苏军合并）",
              repair="战地维修", recrew="捡架设", evade="规避压制",
              guard="近卫步兵",heavy_mortar="一二〇毫米重迫击炮",mark="标记载具",t3485="八五型中型坦克",
              crew_repair="车组维修",command_panzer="四号指挥坦克",lefh="一〇五毫米榴弹炮",
              halftrack="二五〇半履带车",optics="双筒镜",emergency_repair="紧急维修",
              tm35="苏军地雷",demo="炸药包",teller="反坦克地雷",s_mine="反步兵雷场",
              barrage="榴弹炮弹幕",contact="接敌改令",finish="补刀与倒车")
FAULTS = ("FATAL_", " ERR:", "Gym_Init FAILED", "fallback fresh", "GYM_TRAJ_ERROR")
MATCH_TIMEOUT = 7200.


@contextmanager
def clean_environment():
    """Keep local profile selection, exclude inherited training and script overrides."""
    def managed(key):
        return (key.startswith(("COH2_", "COH2AILAB_", "PROMOTER_")) and
                key != "COH2_LOCAL_ITEMS_DIR") or key in ("TEMP", "TMP")

    old = {k: v for k, v in os.environ.items() if managed(k)}
    try:
        for k in old.keys() - {"TEMP", "TMP"}:
            del os.environ[k]
        yield
    finally:
        for k in list(os.environ):
            if managed(k) and k not in old:
                del os.environ[k]
        os.environ.update(old)


@contextmanager
def project_imports():
    # Generated siblings use absolute imports, including a lazy 'from scar import ...'.
    old, bytecode = sys.path[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(HERE), str(BUILD / "python"), str(GYM), str(GYM / "commander_audit")]
        sys.path.append(str(GYM / "hook/build/p5/pytest_deps"))  # project Lua 5.1 compiler
        yield
    finally:
        sys.path[:] = old
        sys.dont_write_bytecode = bytecode


with project_imports(), clean_environment():
    try:
        import psutil
    except ModuleNotFoundError:  # system Python can use the project's installed Windows wheel
        sys.path.append(str(Path.home() / ".conda/envs/Promoter_COH2/Lib/site-packages"))
        import psutil
        sys.path.pop()
    import realtime_duel as rt
    import isolated_stage as iso
    import duplex_live
    import u_roster as ro
    import u_scar
    import u_worker
    import u_reader
    import episodes
    from policy import N, HOSTS, require, sha, weights


def map_id(value):
    name = PureWindowsPath(value.strip()).stem.casefold().replace(" ", "_")
    for key in ro.OLD:
        scenario = ro.MAP_CATALOG[key].scenario
        if name in (key, scenario, re.sub(r"^\dp_", "", scenario)):
            return key
    raise argparse.ArgumentTypeError("请选择八张标准地图之一 " + ", ".join(ro.OLD))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--faction", choices=HOSTS, default="german")
    parser.add_argument("--opponent", choices=tuple(ro.CODES))
    parser.add_argument("--difficulty", type=int, choices=[3], default=3, help="实时 U1 仅支持专家 AI")
    parser.add_argument("--map", type=map_id, default=ro.OLD[0], help=", ".join(ro.OLD))
    parser.add_argument("--model", type=Path, help="同阵营的 U1V2 .bin")
    sound = parser.add_mutually_exclusive_group()
    sound.add_argument("--with-sound", action="store_true", default=True)
    sound.add_argument("--no-sound", dest="with_sound", action="store_false")
    parser.add_argument("--save-replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-duplex", dest="duplex", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    opponents = ro.OPPONENTS[args.faction]
    args.opponent = args.opponent or opponents[0]
    if args.opponent not in opponents:
        parser.error(f"{args.faction} 可用的对手为 {', '.join(opponents)}")
    return args


def require_idle():
    psutil.process_iter.cache_clear()
    for process in psutil.process_iter(["name"]):
        name = process.info["name"] or ""
        if name.casefold() in ("coh2battle.exe", "reliccoh2.exe"):
            raise RuntimeError(f"{name} 正在运行，PID {process.pid}。已取消演示，未操作该进程。")


def checkpoint(faction, override, copy):
    default, expected_gen = DEFAULTS[faction]
    path = (override or default).resolve(strict=True)
    require(path.suffix.lower() == ".bin" and path.stat().st_size == 16 + 4*N, "U1V2 .bin size")
    digest = sha(path)
    gen = weights(path, faction, digest)
    source = "source and private copy"
    meta = path.with_suffix(".json")
    if meta.is_file():
        record = episodes.load(meta)
        require((record["gen"], record["sha"]) == (gen, digest), "checkpoint metadata mismatch")
        source = "checkpoint metadata"
    if path == default:
        from policy import warm
        reference=copy.with_name("parent.bin")
        warm(faction,reference)
        require((gen,digest)==(expected_gen,sha(reference)), "U1V2 parent mismatch")
        source = "pinned evaluation"
    # Keep the native ANSI path short and stable, even for arbitrary Unicode overrides.
    shutil.copyfile(path, copy)
    require(weights(copy, faction, digest) == gen, "private checkpoint differs")
    return dict(path=str(path), magic="U1V2", parameters=N, gen=gen, sha256=digest, verified_by=source)


def make_request(args):
    roster = ro.make("demo", [args.faction, args.opponent], args.map, 42)
    request = ro.request(roster, MATCH_TIMEOUT)
    runtime = replace(request.runtime, speed=1., disable_rendering=False, suppress_present=False,
                      save_replays=args.save_replay, export_replays_to_playback=False)
    request = replace(request, runtime=runtime)
    if errors := request.validate():
        raise ValueError(errors)
    return roster, request


@contextmanager
def environment(pool, stage, roster, model, traj):
    host = roster["host"]
    with clean_environment(), rt.duel_environment(
            stage, pool, host, 3, model, 0, traj, map_idx=ro.MAPS.index(roster["map_id"])) as logs:
        # The visible U1 DLL requires RosterV1 on BOTH sides and rejects the old German flag.
        os.environ.pop("COH2_GYM_GERMAN_1V1", None)
        os.environ.pop("COH2_GYM_TRACE_DIR", None)
        os.environ.update(COH2_GYM_ARCHIVES=str(pool / "Archives"), COH2_GYM_VISIBLE_DUEL_STAGE=str(stage),
                          COH2_GYM_SEED=str(roster["policy_seed"]), COH2_P5_SCHEMA=roster["schema"],
                          COH2_P5_SCENARIO=roster["scenario"], COH2_P5_DIGEST=roster["digest"],
                          COH2_P5_SLOTS="".join(ro.CODES[r] for r in ro.validate(roster)),
                          TEMP=str(logs), TMP=str(logs))
        for k, v in zip(("MAC", "MIC", "PT", "GATE"), u_worker.TEMPS, strict=True):
            os.environ["COH2_GYM_TEMP_" + k] = str(v)
        yield logs


def scripts(pool, roster, request):
    scar, script = pool / "seat.scar", pool / "promoter_session.lua"
    with project_imports():
        from lupa.lua51 import LuaRuntime
        u_scar.build(scar, roster)
        script.write_text(rt._render_hosted_match_lua(request), encoding="utf8", newline="\n")
        # Syntax only. No execution of the hosted session or SCAR code.
        lua = LuaRuntime()
        lua.compile(script.read_text("utf8"))
        text = scar.read_text("utf8")
        lua.compile(text)
    require(all(marker in text for marker in (
        f'P5_DIGEST="{roster["digest"]}"', 'string.format("R1|', 'joint.observe(', 'joint.plan(',
        'joint.execute(', 'joint.dispatched(', 'joint.finish()', 'Gym_Tactical(')), "missing U1 overlay")
    return scar, script


def visible_adapter(stage, scar, sound):
    user = stage / "user"
    display, flags = rt.demo_display(user, False)
    require(not flags and not display["windowed"] and (display["width"], display["height"]) == (2560, 1440),
            f"需要 2560×1440 原生全屏，当前显示模式为 {display}")
    required = ("-nomovies",) if sound else ("-nomovies", "-nosound", "-nospeech", "-nospeechcache")
    cfg = rt.NativeAdapterConfiguration(
        policy_path=stage / "authorization.json",
        arguments=("-multiple_instances", "-userdir", str(user), *required),
        required_steam_launch_options=required, launch_via_steam=False,
        hook_dll=BRIDGE, expected_hook_sha256=BRIDGE_SHA,
        control_pipe_prefix="COH2AILAB_LOOP_CTL_", bootstrap_marker_name=rt.CAPABILITY_MARKER_NAME,
        session_scar_path=scar, expected_session_scar_sha256=sha(scar),
        capability_session_observer=True, session_loop=True, hide_game_window=False,
        isolate_game_desktop=False, visibility_probe_enabled=False, bootstrap_timeout=180.,
        restart_timeout=12., bridge_time_scale=1., user_data_root=user,
        replay_root=user / "playback", game_module_name="Coh2Battle.exe")
    adapter = rt.VisibleAdapter(cfg)
    require(adapter._background_arguments() == cfg.arguments, "visible launch arguments changed")
    return adapter, display


def probe_duplex():
    # Shadow.close requires a nonempty game stream. Exercise the actual loader and
    # stream initialization directly for an offline check with no fabricated events.
    lib = duplex_live.runtime()
    name = ("Local\\GymDuplex_" + uuid.uuid4().hex).encode("ascii")
    require(lib.live_open(str(rt.DUPLEX).encode("mbcs"), name), "MJA4 load failed")
    try:
        require(lib.live_init(ctypes.create_string_buffer(lib.live_size())), "MJA4 stream init failed")
    finally:
        lib.live_close()


def utterances(path):
    count = 0
    with path.open(encoding="utf8") as lines:
        for line in lines:
            row = json.loads(line)
            if row["event"] == "end_text" and (text := row.get("utterance")):
                require(duplex_live.CHINESE.fullmatch(text), "unexpected commentary text")
                count += 1
    return count


@contextmanager
def commentary(out, info):
    if not info["enabled"]:
        yield
        return
    path = out / "duplex_live.jsonl"
    shadow = duplex_live.Shadow(rt.DUPLEX, path, inbox=out / "duplex_inbox.txt", group_text=True)
    info["load_verified"] = True
    try:
        yield
    finally:
        # No feedback into the actor, even if the reader fails or drops observations.
        try:
            info.update(shadow.close())
        except Exception as exc:
            info["error"] = str(exc)
        if path.exists():
            try:
                info["utterances"] = utterances(path)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                info["error"] = str(exc)


def commander_slots(session, cfg, stage, binding, info):
    """Use the exact-build read-only audit after authorization. Persist no inventory."""
    try:
        with project_imports(), redirect_stdout(io.StringIO()):
            import observe_stage
            observe_stage.observe(session, cfg, stage, stage)
        doc = episodes.load(stage / "handoff.json")
        require(doc["pid"] == session.pid, "commander session mismatch")
        slots = {key: doc["setup_types"][str(binding[key][0])] for key in ("own", "enemy")}
        require(all(len(group) == 3 and all(len(pair) == 2 for pair in group)
                    for group in slots.values()), "incomplete slot observation")
        info.update(status="observed", setup_types=slots)
    except Exception as exc:
        # A wrapper type cannot prove an entitlement, a selected commander or an ability.
        info.update(status="unknown", error=type(exc).__name__)


def verify_opening(log, roster, binding, model, gen):
    require(not any(token in log for token in FAULTS), "native bridge fault")
    if "GYM_STEP #1 " not in log:
        return False
    host = roster["host"]
    markers = ("offline boundary sockets=1 http=1 extracted_entry=1",
               f'P5_BOUND own={binding["own"][0]} digest={roster["digest"]}',
               "P5 restore=1 chosen=2 accepted=2 sites=3",
               f'P5 native slot=1 candidate={roster["slots"][1]["race"]} found=1 accepted=1',
               f"Gym_Init OK fac={host} diff=3 ownTeam=0",
               "GYM_POLICY explore=0 ")
    loaded = re.findall(r"hot-loaded model=(.+?) fac=(\d+) gen=(\d+)\b", log)
    require(all(x in log for x in markers) and loaded == [(str(model), str(HOSTS.index(host)), str(gen))]
            and log.count("GYM_POLICY ") == 1, "unverified U1V2 opening")
    return True


def watch(adapter, session, stage, log, result, model):
    roster = result["roster"]
    first = adapter._state(session).observer_initial[1]
    binding = u_worker.verify_world(roster, first)
    result.update(binding=binding, players=first.players)
    commander_slots(session, adapter.configuration, stage, binding, result["commander"])
    print(json.dumps({"commander": result["commander"]}, ensure_ascii=False), flush=True)
    start = progress = auth = time.monotonic()
    sequence = -1
    offset = 0
    while True:
        now = time.monotonic()
        if now - auth >= 5:
            require(adapter.authorize(session).native_path_intact, "native authorization lost")
            auth = now
        if not result["opening_verified"]:
            result["opening_verified"] = verify_opening(u_worker.read(log), roster, binding, model,
                                                        result["model"]["gen"])
            if not result["opening_verified"] and now - start > 30:
                raise TimeoutError("no verified U1 opening within 30s")
        elif log.stat().st_size > offset:
            with log.open("rb") as stream:
                stream.seek(max(0, offset - 32))
                tail = stream.read()
                offset = stream.tell()
            require(not any(token.encode() in tail for token in FAULTS), "native bridge fault")
        status = adapter.observer_status(session)
        if status and status.sequence > sequence:
            sequence, progress = status.sequence, now
            require(u_worker.verify_world(roster, status) == binding, "world roster changed")
            result["vp"] = list(status.tickers[:2])
            winner, source = status.winner()
            if winner is not None:
                require(result["opening_verified"] and winner in (1, 2) and len(result["vp"]) == 2
                        and all(v is not None and 0 <= v <= 500 for v in result["vp"])
                        and result["vp"] != [0, 0], "ambiguous result")
                result.update(winner_team=winner, win=winner == 1, winner_source=source,
                              vp_by_faction=dict(zip(ro.validate(roster), result["vp"])),
                              winner_faction=roster["slots"][winner - 1]["race"])
                return
            if sequence >= 6:
                print(f'[1x] {roster["host"]} vs {result["opponent"]}  VP {result["vp"]}', flush=True)
        if now - progress > 35 or now - start > MATCH_TIMEOUT:
            raise TimeoutError(f"observer stalled or exceeded duration at seq={sequence}")
        time.sleep(.25)


def read_trajectory(data, proof, counts):
    """Validate demo evidence independently of the training-only no-replay contract."""
    require(len(data) >= u_reader.HEADER.size, "missing U1 trajectory header")
    h = u_reader.HEADER.unpack_from(data)
    u_reader._check_metadata(h, proof)
    m, i, p = h[7:10]
    require(0 < m <= 20000 and 0 <= i <= 100000 and 0 <= p <= 40000, "trajectory bounds")
    require(m == proof["P5_END"]["frames"] and h[18]+h[19] == proof["P5_END"]["checked"]
            and h[14] == proof["units_seen"], "trajectory and SCAR receipts differ")
    offset = u_reader.HEADER.size + 660*m + 444*i + 1556*p
    require(len(data) >= offset + episodes.SUFFIX.size, "missing U1 tactical suffix")
    magic, pid, explore, n = episodes.SUFFIX.unpack_from(data, offset)
    start = offset + episodes.SUFFIX.size + 4*p
    require((magic, pid, explore) == (0x32544A55, proof["pid"], 0)
            and 0 <= n <= 100000 and start + n*episodes.ROW.size == len(data), "U1 trajectory identity")
    actual = episodes.empty_actions()
    for row in episodes.ROW.iter_unpack(memoryview(data)[start:]):
        mask, action, status = row[2:5]
        require(mask in [1+(1<<i) for i in range(1,25)] and (not action or status in (2, 3, 5)),
                "invalid tactical record")
        episodes.record(actual, mask.bit_length()-1, action, status)
    require(actual == counts, "trajectory and tactical readback differ")
    tech = dict(t3=h[15], t4=h[16], t3_seconds=h[20] or None, t4_seconds=h[21] or None,
                medium=h[17], capture=proof["capture_events"], cmd_ok=h[18], cmd_fail=h[19])
    return dict(duration_seconds=h[6], tech=tech,
                action_metrics=dict(chosen="模型触发", dispatched="已下发", effective="仅计回读 status=2"),
                actions={k: dict(label=LABELS[k], **v) for k, v in counts.items()})


def finish_report(result, log, warnings, traj, model):
    roster = result["roster"]
    gen = result["model"]["gen"]
    require(verify_opening(log, roster, result["binding"], model, gen)
            and log.count("GYM_EP_END ep=1 ") == 1, "missing terminal event")
    require("SCAR ERROR" not in warnings and
            re.search(r"GAME -- Scenario: .*\\" + re.escape(roster["scenario"]) + r"\s*$", warnings, re.M)
            and re.findall(r"GAME -- AI Player: (\d+) CPU - Expert -1 ([01]) ([a-z_]+)\s*$",
                           warnings, re.M) == [("1", "1", result["opponent"])], "scenario or AI mismatch")
    proof = dict(roster=roster, binding=result["binding"], gen=gen, explore=False, pid=result["pid"],
                 winner=result["winner_team"]-1, vp=result["vp"])
    u_worker.proof(roster, proof, log, model)
    files = list(traj.glob("*.traj"))
    require(len(files) == 1 and f'_p{result["pid"]}_e0001_' in files[0].name, "missing private trajectory")
    result.update(collect(log))
    result.update(read_trajectory(files[0].read_bytes(), proof, episodes.log_counts(log)))


def save_logs(out, pool, stage, raw):
    log = u_worker.read(pool / "native_logs" / raw.name) or u_worker.read(raw)
    warnings = u_worker.read(stage / "user/warnings.log")
    # Keep only game evidence. Private adapter files, tokens and trajectories stay in scratch.
    (out / "native.log").write_text("\n".join(line for line in log.splitlines()
        if "token=" not in line and re.search(r"P5|U1_|TTC2_|CM |V2_|CMD_FAIL|GYM_|gym_engine|offline boundary|FATAL", line)), "utf8")
    (out / "warnings.txt").write_text("\n".join(line for line in warnings.splitlines()
        if re.search(r"GAME -- (AI Player|Scenario):|SCAR ERROR|temp\.rec|FATAL", line, re.I)), "utf8")
    return log, warnings


def play(adapter, request, pool, stage, logs, script, model, traj, out, result):
    user = stage / "user"
    playback = user / "playback"
    playback.mkdir(exist_ok=True)
    if not result["save_replay"]:
        # The engine can write temp.rec independently of RuntimeConfiguration.
        (playback / "temp.rec").mkdir()
        (playback / "temp.rec/no_recording").touch()
    require_idle()  # check again immediately before the one possible launch
    started = time.time()
    session = adapter.launch(request, pool)
    result.update(pid=session.pid, exited=False)
    raw = logs / f"coh2_frame_bridge_{session.pid}.log"
    try:
        require(adapter.authorize(session).native_path_intact, "native authorization failed")
        boot = adapter.bootstrap(session, request, script, 1)
        require(not boot.failure and boot.start_called, f"bootstrap failed: {boot.failure}")
        require(not boot.accepted["render_suppressed"] and not boot.accepted["render_work_disabled"]
                and boot.accepted["native_time_scale_requested"] == 1., "unexpected display or speed")
        require(adapter.authorize(session).native_path_intact, "native authorization after bootstrap")
        watch(adapter, session, stage, raw, result, model)
        require(adapter.authorize(session).native_path_intact, "native authorization at finish")
        for _ in range(100):
            if "GYM_TRAJ_COMMIT" in u_worker.read(raw):
                break
            time.sleep(.05)
        # Close the native replay writer before reading the private playback file.
        try:
            adapter.restart_to_frontend(session, scenario=result["scenario"], settle_seconds=.5)
        except (OSError, RuntimeError) as exc:
            # Still read the committed episode and replay after a failed unload.
            result["unload_error"] = type(exc).__name__
    finally:
        try:
            closed = adapter.shutdown(session)
            result["exited"] = closed.process_exited
        finally:
            if not result["exited"]:
                result["retained_stage"] = str(pool)
            if result["exited"] and result["save_replay"] and (
                    result["winner_team"] or (playback / "temp.rec").is_file()):
                try:
                    result["replay"] = rt.archive_replay(
                        user, out, faction=result["faction"], started=started, winner=result["winner_team"],
                        tickers=result.get("vp"), export=False)
                except OSError as exc:
                    result["replay_error"] = str(exc)
            log, warnings = save_logs(out, pool, stage, raw)
    finish_report(result, log, warnings, traj, model)
    require(closed.process_exited and closed.loose_files_restored and not closed.details.get("failures"),
            "incomplete shutdown of private session")
    require("unload_error" not in result, "world unload failed")
    if result["save_replay"]:
        require(result["replay"], "missing native replay")
    else:
        require(not any(p.is_file() for p in playback.glob("*.rec")), "unexpected recording")


def stage_game(pool, stage, faction, scar):
    import _winapi
    _winapi.CreateJunction(str(iso.ARCHIVES), str(pool / "Archives"))
    manifest = iso.stage_private(stage, scar, True)
    require(manifest["battle_sha256"] == u_worker.IMAGE and Path(manifest["user_data"]) == stage / "user",
            "unrecognized private build")
    from safety import clear_loose
    clear_loose(stage)
    iso.select_duel_faction(stage, faction)
    rt.smoke_gym.register_battle_build(manifest)
    deployed = Path(manifest["scar"])
    require(sha(deployed) == manifest["scar_sha256"], "staged SCAR mismatch")
    return deployed


@contextmanager
def scratch(result):
    # Both roster.inc and VisibleDuelStage check the shape of this private path.
    parent = HERE
    tmp = tempfile.TemporaryDirectory(prefix=".gym_pool_p5_u1_", dir=parent, delete=False)
    pool = Path(tmp.name)
    stage = pool / f"stage_{os.getpid()}"
    require(pool.resolve() == pool and pool.parent == parent, "unsafe private pool")
    try:
        yield pool, stage
    finally:
        if result.get("exited") is not False:
            for link in (stage / "engine/CoH2/Archives", pool / "Archives"):
                if link.is_junction():
                    link.rmdir()
            tmp.cleanup()


def run(args):
    if not args.dry_run:
        require_idle()
    roster, request = make_request(args)
    require(BRIDGE.is_file() and sha(BRIDGE) == BRIDGE_SHA, "missing or changed realtime_unified_1v1_v2 DLL")
    if args.duplex:
        require(sha(rt.DUPLEX) == DUPLEX_SHA, "Phase 3 MJA4 SHA mismatch")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = OUTPUT / f"{stamp}_{args.faction}_vs_{args.opponent}"
    require(out.resolve() == out, "unexpected demo output link")
    result = dict(dry_run=args.dry_run, output_dir=str(out), faction=args.faction, opponent=args.opponent,
                  difficulty=args.difficulty, map_id=args.map, map_idx=ro.MAPS.index(args.map),
                  scenario=roster["scenario"], roster=roster, explore=0, speed=request.runtime.speed,
                  with_sound=args.with_sound, save_replay=request.runtime.save_replays,
                  bridge=dict(path=str(BRIDGE), sha256=BRIDGE_SHA),
                  fairness=FAIRNESS,action_labels=LABELS,
                  commander=dict(status="unobserved", selection_enabled=False, loadout_verified=False,
                                 setup_types=None, fields=["kind", "item_type"]),
                  duplex=dict(enabled=args.duplex, weights=str(rt.DUPLEX) if args.duplex else None,
                              sha256=DUPLEX_SHA if args.duplex else None, utterances=0,
                              path=str(out / "duplex_live.jsonl") if args.duplex else None))
    with scratch(result) as (pool, stage):
        model, traj = pool / "model.bin", pool / "traj"
        result["model"] = checkpoint(args.faction, args.model, model)
        traj.mkdir()
        with environment(pool, stage, roster, model, traj) as logs:
            scar, script = scripts(pool, roster, request)
            result.update(source_scar_sha256=sha(scar), session_lua_sha256=sha(script))
            if args.dry_run:
                # Exercise the real full-screen edit on a throwaway copy only.
                user = stage / "user"
                user.mkdir(parents=True)
                shutil.copyfile(rt.smoke_gym.TEMPLATE_GFX_CFG, user / "configuration_system.lua")
                if args.duplex:
                    probe_duplex()
                    result["duplex"]["load_verified"] = True
            else:
                scar = stage_game(pool, stage, args.faction, scar)
            adapter, display = visible_adapter(stage, scar, args.with_sound)
            result.update(display=display, arguments=adapter.configuration.arguments,
                          disable_rendering=request.runtime.disable_rendering,
                          suppress_present=request.runtime.suppress_present,
                          bridge_time_scale=adapter.configuration.bridge_time_scale,
                          scar_sha256=sha(scar), environment={k: os.environ[k] for k in (
                              "COH2_LOOP_LOCAL_PARTY", "COH2_LOOP_LOCAL_ONLY", "COH2_LOOP_OFFLINE",
                              "COH2_FASTSIM_BURST", "COH2_FASTSIM_NOSLEEP", "COH2_FASTSIM_SKIP_UI",
                              "COH2_GYM_EXPLORE", "COH2_GYM_VISIBLE_DUEL_STAGE", "COH2_GYM_MAP_IDX",
                              "COH2_GYM_FACTION", "COH2_GYM_DIFF", "COH2_GYM_MODEL_PATH",
                              "COH2_GYM_SEED", "COH2_P5_SCHEMA", "COH2_P5_SLOTS", "COH2_P5_SCENARIO",
                              "COH2_P5_DIGEST")})
            if args.dry_run:
                with tempfile.TemporaryFile(dir=pool) as test:
                    test.write(b"U1V2")
                return result
            out.mkdir(parents=True)
            episodes.save(out / "demo_config.json", result)
            print(f'[1x] {args.faction} vs {args.opponent}  {args.map}  2560×1440 {display["hz"]} Hz\n'
                  f'{result["model"]["path"]}\n{out}', flush=True)
            result.update(opening_verified=False, winner_team=None, vp=None, replay=None, verified=False)
            try:
                with commentary(out, result["duplex"]):
                    play(adapter, request, pool, stage, logs, script, model, traj, out, result)
                require(sha(model) == result["model"]["sha256"] == sha(Path(result["model"]["path"]))
                        and sha(BRIDGE) == BRIDGE_SHA, "weights or bridge changed during the demo")
                result["verified"] = True
            except BaseException as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                episodes.save(out / "demo_result.json", result)
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return result


def main(argv=None):
    args = parse_args(argv)
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(f"Unified 1v1 V2 演示失败，{exc}") from exc
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
