"""Offline-only U1 demo tests. No game, live registration or external processes."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import realtime_demo as demo
else:
    import realtime_demo as demo
from promoter_coh2.session_observer import parse_observer_status


STATUS = ("promoter-session-observer-v5|demo|9|victory_point|1|500|500,500,-,-|85,0,-,-|0|"
          "standard|fixed|standard|2|1,1001,1,soviet,0,1,1,1,100,1,23,1,3,0;"
          "2,1003,0,german,1,0,1,1,100,2,24,0,0,0|0|0|0|0")
GEN = demo.DEFAULTS["german"][1]
PID = 987654
LOG = """offline boundary sockets=1 http=1 extracted_entry=1
P5 private=1 local=1 offline=1 roster=GS digest={digest}
P5 native slot=1 candidate=soviet found=1 accepted=1
P5 restore=1 chosen=2 accepted=2 sites=3
P5_PLAYER pid=1001 team=1 race=soviet human=false ai=true enabled=true actualDiff=3
P5_PLAYER pid=1003 team=0 race=german human=true ai=false enabled=false actualDiff=0
P5_BOUND own=1003 digest={digest}
Gym_Init OK fac=german diff=3 ownTeam=0
gym_engine: hot-loaded model={model} fac=1 gen={gen}
GYM_POLICY explore=0 temp=0.6500/0.5000/0.6000/0.3500
GYM_STEP #1 t=2.9
P5_SENT frame=1 op=CAP actor=1 target=17
P5_CAPTURE frame=2 pid=1003 sid=1 eid=17
UNIT_SEEN t=3.0 sid=5 bp=panzer_iv_squad_mp
TTC2_PICK side=german t=3 id=1 sid=5 act=1 mask=3
TTC2_READ side=german t=3 id=1 sid=5 act=1 status=1
TTC2_READ side=german t=4 id=1 sid=5 act=1 status=2
P5_END frames=2 checked=3 ally_cmd_blocked=0 captures=1 unknown=0
P5_WIRE frames=2 failed=0
GYM_EP_END ep=1 fac=1 win=1 (wt=0 ot=0) vp=85/0 sec=2000.0
GYM_TRAJ_COMMIT ep=1 gen={gen}
"""


def trajectory(explore=0, pid=PID, status=2):
    head = demo.u_reader.HEADER.pack(0x31544A55, 1, 3, 1, 85., 0., 2000., 2, 1, 0, 0, 0, 0, 3,
                                     1, 1, 0, 1, 2, 1, 655., 0., 0., 0, 0, 1, GEN,
                                     *demo.u_worker.TEMPS, 2.738)
    row = demo.episodes.ROW.pack(1, 5, 3, 1, status, 0, 0, 1, *([0.]*169))
    return head + bytes(2*660+444) + demo.episodes.SUFFIX.pack(0x31544A55, pid, explore, 1) + row


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=demo.HERE)))
        self.enterContext(patch.object(demo, "OUTPUT", self.root / "out"))
        self.enterContext(patch.object(demo.rt, "desktop_mode", return_value=(2560, 1440, 300)))
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("offline only")))
        self.launch = self.enterContext(patch.object(demo.rt.VisibleAdapter, "launch",
                                                    side_effect=AssertionError("unexpected launch")))
        self.stage = self.enterContext(patch.object(demo, "stage_game", side_effect=AssertionError("staging")))
        self.processes = self.enterContext(patch.object(demo.psutil, "process_iter", return_value=[]))

    def test_dry_run_defaults(self):
        for faction, opponent, code in (("german", "soviet", "GS"), ("soviet", "german", "SG")):
            with redirect_stdout(io.StringIO()) as stdout:
                demo.main(["--dry-run", "--faction", faction])
            plan = json.loads(stdout.getvalue())
            self.assertEqual((plan["faction"], plan["opponent"], plan["difficulty"]), (faction, opponent, 3))
            self.assertEqual(plan["model"]["sha256"], demo.DEFAULTS[faction][2])
            self.assertEqual(plan["model"]["parameters"], 99081)
            self.assertTrue(plan["duplex"]["load_verified"])
            self.assertTrue(plan["save_replay"] and plan["with_sound"])
            self.assertEqual(plan["bridge"]["sha256"], demo.BRIDGE_SHA)
            self.assertEqual(plan["display"], dict(windowed=False, width=2560, height=1440, hz=300))
            self.assertEqual(plan["speed"], 1.)
            self.assertEqual(plan["explore"], 0)
            self.assertEqual(plan["environment"]["COH2_P5_SLOTS"], code)
            self.assertEqual(plan["environment"]["COH2_GYM_EXPLORE"], "0")
            self.assertFalse(set(plan["arguments"]) & {"-window", "-norender", "-nosound", "-refresh"})
            self.assertTrue(Path(plan["output_dir"]).is_dir())
            self.assertFalse(Path(plan["environment"]["COH2_GYM_VISIBLE_DUEL_STAGE"]).exists())
        self.stage.assert_not_called()
        self.launch.assert_not_called()

    def test_all_maps_and_matchups(self):
        self.assertEqual(len(demo.ro.OLD), 8)
        for key in demo.ro.OLD:
            name = demo.ro.MAP_CATALOG[key].scenario
            self.assertEqual(demo.map_id(key), key)
            self.assertEqual(demo.map_id(fr"DATA:scenarios\mp\{name}\{name}.sgb"), key)
            self.assertEqual(demo.map_id(f"scenarios/mp/{name}"), key)
            for host, enemies in demo.ro.OPPONENTS.items():
                for enemy in enemies:
                    args = demo.parse_args(["--map", name, "--opponent", enemy, "--faction", host])
                    d, request = demo.make_request(args)
                    self.assertEqual(d["scenario"], name)
                    self.assertEqual(demo.ro.validate(d), (host, enemy))
                    self.assertFalse(d["legacy"])
                    self.assertFalse(request.runtime.disable_rendering or request.runtime.suppress_present)
                    self.assertTrue(request.runtime.save_replays)
                    self.assertFalse(demo.ro.request(d, 600).runtime.save_replays)
                    self.assertEqual(request.lobby.slots[1].faction, "usf" if enemy == "aef" else enemy)

    def test_options_and_override(self):
        model = demo.RUN / "round_0047/german.bin"
        self.assertTrue(demo.parse_args(["--with-sound", "--save-replay"]).with_sound)
        with patch.object(demo, "probe_duplex", side_effect=AssertionError("disabled")):
            plan = demo.run(demo.parse_args(["--model", str(model), "--dry-run", "--map", "angoville",
                "--no-duplex", "--opponent", "aef", "--no-sound", "--no-save-replay"]))
        self.assertEqual(plan["model"]["sha256"], demo.sha(model))
        self.assertEqual(plan["map_idx"], 3)
        self.assertEqual(plan["environment"]["COH2_P5_SLOTS"], "GA")
        self.assertFalse(plan["duplex"]["enabled"] or plan["save_replay"] or plan["with_sound"])
        self.assertTrue({"-nosound", "-nospeech", "-nospeechcache"} <= set(plan["arguments"]))

    def test_invalid_cli(self):
        for flags in (["--map", "nexus"], ["--opponent", "west_german"], ["--difficulty", "1"],
                      ["--faction", "soviet", "--opponent", "aef"], ["--explore", "1"],
                      ["--with-sound", "--no-sound"], ["--windowed"], ["--dry"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                demo.parse_args(flags)

    def test_no_resolution_fallback_or_bridge_substitution(self):
        with patch.object(demo.rt, "desktop_mode", return_value=(1920, 1080, 60)), self.assertRaises(ValueError):
            demo.run(demo.parse_args(["--dry-run", "--no-duplex"]))
        for bridge in (self.root / "missing.dll", demo.DEFAULTS["german"][0]):
            with patch.object(demo, "BRIDGE", bridge), self.assertRaises(ValueError):
                demo.run(demo.parse_args(["--dry-run"]))

    def test_checkpoint_integrity(self):
        path = self.root / "联合.bin"
        copy = self.root / "private.bin"
        raw = demo.DEFAULTS["german"][0].read_bytes()
        path.write_bytes(raw)
        self.assertEqual(demo.checkpoint("german", path, copy)["gen"], GEN)
        self.assertEqual(copy.read_bytes(), raw)
        with self.assertRaises(ValueError):
            demo.checkpoint("soviet", path, copy)
        for data in (b"BAD!" + raw[4:], raw[:-1], raw[:12]+bytes(4)+raw[16:],
                     raw[:-4]+struct.pack("<f", float("nan"))):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                demo.checkpoint("german", path, copy)
        path.write_bytes(raw)
        for meta in (dict(sha="0"*64, gen=GEN), dict(sha=demo.sha(path), gen=GEN+1)):
            path.with_suffix(".json").write_text(json.dumps(meta), "utf8")
            with self.assertRaises(ValueError):
                demo.checkpoint("german", path, copy)

    def test_environment_scoped_and_no_legacy_switches(self):
        old = tempfile.tempdir
        with patch.dict(os.environ, COH2_GYM_SELFPLAY="1", COH2_GYM_EXPLORE="1", COH2_GYM_GERMAN_1V1="1",
                        COH2_GYM_SHADOW_QUEUE="old", COH2_GYM_SAFE_REVERSE="1", COH2_FASTSIM_BURST="8"):
            before = dict(os.environ)
            for host in demo.HOSTS:
                roster, _ = demo.make_request(demo.parse_args(["--faction", host]))
                folder = self.root / host
                folder.mkdir()
                with demo.environment(folder, folder / "stage_1", roster, folder / "model.bin", folder) as logs:
                    self.assertEqual(tempfile.tempdir, str(logs))
                    self.assertEqual(os.environ["COH2_GYM_VISIBLE_DUEL_STAGE"], str(folder / "stage_1"))
                    self.assertEqual(os.environ["COH2_FASTSIM_BURST"], "1")
                    for key in ("COH2_FASTSIM_NOSLEEP", "COH2_FASTSIM_SKIP_UI", "COH2_GYM_EXPLORE"):
                        self.assertEqual(os.environ[key], "0")
                    for key in ("SELFPLAY", "TRACE_DIR", "GERMAN_1V1", "SHADOW_QUEUE", "SAFE_REVERSE"):
                        self.assertNotIn("COH2_GYM_"+key, os.environ)
                self.assertEqual(dict(os.environ), before)
                self.assertEqual(tempfile.tempdir, old)

    def test_existing_games_are_never_touched(self):
        for name in ("COH2BATTLE.EXE", "RelicCoH2.exe"):
            process = Mock(info={"name": name}, pid=1234)
            self.processes.return_value = [process]
            with self.assertRaisesRegex(RuntimeError, "1234"):
                demo.run(demo.parse_args([]))
            self.assertEqual(process.method_calls, [])
        self.launch.assert_not_called()
        self.stage.assert_not_called()
        self.assertFalse(demo.OUTPUT.exists())


    def test_action_feedback_and_governance(self):
        log = ""
        for k in range(1, 8):
            part = f"side=soviet t=5 id={k} sid={k} act={k} "
            log += f"TTC2_PICK {part}mask={1 + (1<<k)}\n"
            log += f"TTC2_READ {part}status=1\n"
            if k == 4:
                log += f"TTC2_READ {part}status=4\n"
            if k > 1:
                log += f"TTC2_READ {part}status={5 if k == 4 else 2}\n"
        actions = demo.episodes.log_counts(log)
        self.assertEqual(set(actions), set(demo.LABELS))
        self.assertEqual(sum(r["chosen"] for r in actions.values()), 7)
        self.assertEqual(sum(r["effective"] for r in actions.values()), 5)
        self.assertEqual(actions["sandbag"]["interrupted"], 1)
        self.assertEqual(actions["reverse"]["effective"], 0)
        self.assertEqual(actions["merge"]["effective"], 1)

    def test_trajectory_must_match_pid_explore_vp_and_feedback(self):
        roster, _ = demo.make_request(demo.parse_args([]))
        proof = dict(roster=roster, winner=0, vp=[85, 0], gen=GEN, pid=PID, units_seen=1,
                     capture_events=1, P5_END=dict(frames=2, checked=3))
        counts = demo.episodes.log_counts(LOG)
        for raw in (trajectory(pid=PID+1), trajectory(explore=1), trajectory(status=5),
                    trajectory()[:-1], b"", trajectory()[:512]):
            with self.assertRaises(ValueError):
                demo.read_trajectory(raw, proof, counts)
        with self.assertRaises(ValueError):
            demo.read_trajectory(trajectory(), dict(proof, vp=[80, 0]), counts)

    def test_opening_and_actual_roster(self):
        roster, _ = demo.make_request(demo.parse_args([]))
        for bad in (STATUS.replace("1,3,0;", "1,1,0;"), STATUS.replace("german,1,0", "german,1,1"),
                    STATUS.replace("soviet", "british")):
            with self.assertRaises(ValueError):
                demo.u_worker.verify_world(roster, parse_observer_status(bad))
        binding = demo.u_worker.verify_world(roster, parse_observer_status(STATUS))
        log = LOG.format(digest=roster["digest"], model="model", gen=GEN)
        for bad in (log.replace("explore=0", "explore=1"), log + log, log + " FATAL_P5",
                    log.replace(f"gen={GEN}", f"gen={GEN}1"),
                    log.replace("model=model", "model=wrong"), log.replace("accepted=1", "accepted=0")):
            with self.assertRaises(ValueError):
                demo.verify_opening(bad, roster, binding, "model", GEN)

    def test_commander_read_only_unknown_and_known_types(self):
        session = SimpleNamespace(pid=PID)
        binding = dict(own=[1003], enemy=[1001])
        reader = Mock()
        info = dict(selection_enabled=False, loadout_verified=False)
        with patch.dict(sys.modules, observe_stage=reader):
            reader.observe.side_effect = ValueError("unavailable")
            demo.commander_slots(session, None, self.root, binding, info)
            self.assertEqual(info["status"], "unknown")
            reader.observe.side_effect = None
            doc = dict(pid=PID, setup_types={1001: [[2, 2]]*3, 1003: [[0, 0]]*3}, inventory="excluded")
            (self.root / "handoff.json").write_text(json.dumps(doc), "utf8")
            demo.commander_slots(session, None, self.root, binding, info)
        self.assertFalse(info["selection_enabled"] or info["loadout_verified"])
        self.assertEqual(info["setup_types"]["own"], [[0, 0]]*3)
        self.assertNotIn("inventory", info)

    def fake_session(self, *, record=True, shadow_error=False):
        events = []
        scratch = demo.scratch
        self.enterContext(patch.object(demo, "scratch", lambda _: scratch(dict(dry_run=True))))
        self.enterContext(patch.dict(sys.modules, observe_stage=Mock()))
        current = parse_observer_status(STATUS)

        def stage(pool, stage, faction, scar):
            user = stage / "user"
            user.mkdir(parents=True)
            shutil.copyfile(demo.rt.smoke_gym.TEMPLATE_GFX_CFG, user / "configuration_system.lua")
            return scar

        def launch(request, pool):
            self.assertEqual(request.runtime.save_replays, record)
            self.assertEqual(os.environ["COH2_GYM_EXPLORE"], "0")
            self.assertNotIn("COH2_GYM_GERMAN_1V1", os.environ)
            self.assertTrue((pool / "promoter_session.lua").exists())
            self.assertTrue(pool.name.startswith(".gym_pool_p5_u1_"))
            events.append("launch")
            user = Path(os.environ["COH2_GYM_VISIBLE_DUEL_STAGE"]) / "user"
            raw = Path(os.environ["COH2AILAB_LOG_DIR"]) / f"coh2_frame_bridge_{PID}.log"
            raw.write_text(LOG.format(digest=os.environ["COH2_P5_DIGEST"], gen=GEN,
                                      model=os.environ["COH2_GYM_MODEL_PATH"]), "utf8")
            (user / "warnings.log").write_text("GAME -- Scenario: DATA:scenarios\\mp\\4p_across_the_rhine\n"
                                                "GAME -- AI Player: 1 CPU - Expert -1 1 soviet\n", "utf8")
            traj = Path(os.environ["COH2_GYM_TRAJ_DIR"])
            (traj / f"traj_w00_p{PID}_e0001_0.traj").write_bytes(trajectory())
            return SimpleNamespace(pid=PID, user=user)

        def restart(session, **kwargs):
            events.append("unload")
            rec = session.user / "playback/temp.rec"
            if record:
                rec.write_bytes(b"synthetic replay")
            else:
                self.assertTrue((rec / "no_recording").is_file())

        def shutdown(session):
            events.append("shutdown")
            return SimpleNamespace(process_exited=True, loose_files_restored=True, details={})

        def shadow(weights, path, *, group_text, inbox):
            events.append("open")
            self.assertTrue(group_text)
            self.assertEqual(weights, demo.rt.DUPLEX)
            path.write_text('{"event":"text","text":"好"}' + '\n{"event":"end_text","utterance":"好"}\n'
                            '{"event":"end_text","utterance":""}\n', "utf8")
            def close():
                events.append("close")
                if shadow_error:
                    raise RuntimeError("queue error")
                return dict(produced=2, consumed=2, dropped=0)
            return SimpleNamespace(close=close)

        self.stage.side_effect = stage
        self.launch.side_effect = launch
        self.enterContext(patch.object(demo.duplex_live, "Shadow", side_effect=shadow))
        self.enterContext(patch.object(demo.rt.VisibleAdapter, "authorize",
                                       return_value=SimpleNamespace(native_path_intact=True)))
        boot = SimpleNamespace(failure=None, start_called=True,
                               accepted=dict(render_suppressed=False, render_work_disabled=False,
                                             native_time_scale_requested=1.))
        self.enterContext(patch.object(demo.rt.VisibleAdapter, "bootstrap", return_value=boot))
        self.enterContext(patch.object(demo.rt.VisibleAdapter, "_state",
                                       return_value=SimpleNamespace(observer_initial={1: current})))
        self.enterContext(patch.object(demo.rt.VisibleAdapter, "observer_status", return_value=current))
        self.enterContext(patch.object(demo.rt.VisibleAdapter, "restart_to_frontend", side_effect=restart))
        self.enterContext(patch.object(demo.rt.VisibleAdapter, "shutdown", side_effect=shutdown))
        return events

    def test_terminal_replay_and_report(self):
        events = self.fake_session()
        with redirect_stdout(io.StringIO()) as stdout:
            result = demo.run(demo.parse_args([]))
        folder = Path(result["output_dir"])
        saved = demo.episodes.load(folder / "demo_result.json")
        self.assertIn('"verified": true', stdout.getvalue())
        self.assertTrue(saved["verified"] and saved["win"] and saved["opening_verified"])
        self.assertEqual(events, ["open", "launch", "unload", "shutdown", "close"])
        self.assertEqual(saved["vp"], [85, 0])
        self.assertEqual(saved["vp_by_faction"], {"german": 85, "soviet": 0})
        self.assertEqual(saved["duration_seconds"], 2000)
        self.assertEqual(saved["tech"], dict(t3=1, t4=0, medium=1, capture=1, cmd_ok=2,
                                             cmd_fail=1, t3_seconds=655., t4_seconds=None))
        self.assertEqual(len(saved["actions"]), 7)
        self.assertEqual(saved["actions"]["reverse"]["effective"], 1)
        self.assertEqual(saved["duplex"]["utterances"], 1)
        self.assertEqual(saved["duplex"]["consumed"], 2)
        replay = Path(saved["replay"]["path"])
        self.assertEqual(replay.parent, folder)
        self.assertEqual(replay.read_bytes(), b"synthetic replay")
        self.assertEqual(demo.sha(replay), saved["replay"]["sha256"])
        self.assertFalse(list(folder.rglob("*.traj")))

    def test_no_save_replay_no_duplex(self):
        events = self.fake_session(record=False)
        with redirect_stdout(io.StringIO()):
            result = demo.run(demo.parse_args(["--no-save-replay", "--no-duplex"]))
        self.assertEqual(events, ["launch", "unload", "shutdown"])
        self.assertTrue(result["verified"])
        self.assertIsNone(result["replay"])
        self.assertIsNone(result["duplex"]["path"])
        self.assertFalse(list(Path(result["output_dir"]).glob("*.rec")))

    def test_shadow_error_does_not_change_result(self):
        self.fake_session(record=False, shadow_error=True)
        with redirect_stdout(io.StringIO()):
            result = demo.run(demo.parse_args(["--no-save-replay"]))
        self.assertTrue(result["verified"] and result["win"])
        self.assertEqual(result["duplex"]["error"], "queue error")

    def test_real_text_shadow_on_private_synthetic_frame(self):
        info = {"enabled": True}
        with demo.clean_environment(), redirect_stdout(io.StringIO()):
            with demo.commentary(self.root, info):
                # gym_queue.h, first ring entry of this test's own unique mapping.
                name = os.environ["COH2_GYM_SHADOW_QUEUE"]
                with mmap.mmap(-1, 12+16+660+444+1556, tagname=name) as queue:
                    struct.pack_into("<4i", queue, 12, 1, 1, 1, 0)
                    struct.pack_into("<2f2i", queue, 28+4*116, 1.5, 2.9, 1, 0)
                    struct.pack_into("<i", queue, 28+660, 50001)
                    struct.pack_into("<2fi", queue, 28+660+4*93, 1.5, 2.9, 1)
                    struct.pack_into("<i", queue, 0, 1)  # publish after writing all fields
                    stop = time.monotonic()+3
                    while time.monotonic() < stop and struct.unpack_from("<i", queue, 4)[0] != 1:
                        time.sleep(.005)
            self.assertNotIn("COH2_GYM_SHADOW_QUEUE", os.environ)
        self.assertNotIn("error", info)
        self.assertEqual((info["produced"], info["consumed"], info["dropped"]), (1, 1, 0))
        self.assertEqual(info["utterances"], 1)
        rows = [json.loads(line) for line in (self.root / "duplex_live.jsonl").read_text("utf8").splitlines()]
        self.assertTrue(demo.duplex_live.CHINESE.fullmatch(rows[-1]["utterance"]))
        self.assertEqual("".join(r["text"] for r in rows if r["event"] == "text"), rows[-1]["utterance"])

    def test_failed_unload_preserves_terminal_evidence(self):
        self.fake_session(record=False)
        demo.rt.VisibleAdapter.restart_to_frontend.side_effect = TimeoutError("unload")
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "unload"):
            demo.run(demo.parse_args(["--no-duplex", "--no-save-replay"]))
        result = demo.episodes.load(next(demo.OUTPUT.glob("*/demo_result.json")))
        self.assertEqual(result["unload_error"], "TimeoutError")
        self.assertEqual(result["duration_seconds"], 2000.)
        self.assertTrue(result["exited"])
        self.assertFalse(result["verified"])

    def test_failed_authorization_never_bootstraps(self):
        self.fake_session(record=False)
        demo.rt.VisibleAdapter.authorize.return_value.native_path_intact = False
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "authorization"):
            demo.run(demo.parse_args(["--no-duplex", "--no-save-replay"]))
        demo.rt.VisibleAdapter.bootstrap.assert_not_called()
        demo.rt.VisibleAdapter.shutdown.assert_called_once()
        result = demo.episodes.load(next(demo.OUTPUT.glob("*/demo_result.json")))
        self.assertIsNone(result["winner_team"])
        self.assertFalse(result["opening_verified"])

    def test_replay_error_keeps_report(self):
        self.fake_session()
        with patch.object(demo.rt, "archive_replay", side_effect=OSError("stale")), \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "missing native replay"):
            demo.run(demo.parse_args([]))
        result = demo.episodes.load(next(demo.OUTPUT.glob("*/demo_result.json")))
        self.assertEqual(result["replay_error"], "stale")
        self.assertEqual(result["tech"]["capture"], 1)
        self.assertTrue(result["win"])
        self.assertFalse(result["verified"])

    def test_another_game_appears_before_launch(self):
        self.fake_session()
        self.processes.side_effect = [[], [Mock(info={"name": "Coh2Battle.exe"}, pid=4321)]]
        with self.assertRaisesRegex(RuntimeError, "4321"), redirect_stdout(io.StringIO()):
            demo.run(demo.parse_args(["--no-duplex"]))
        self.launch.assert_not_called()
        demo.rt.VisibleAdapter.shutdown.assert_not_called()


if __name__ == "__main__":
    unittest.main()
