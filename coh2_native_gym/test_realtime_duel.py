"""Offline regression tests. No game, shared user profile or champion file required."""
from contextlib import contextmanager, redirect_stderr
import hashlib
import io
import os
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import realtime_duel as rt
import replay_archive as ra
from promoter_coh2.session_observer import parse_observer_status


STATUS = ("promoter-session-observer-v5|job_german_rt-e00000001|9|victory_point|1|500|"
          "500,500,-,-|500,500,-,-|-|standard|fixed|standard|2|"
          "1,1001,1,soviet,0,1,1,1,100,1,23,1,3,0;2,1003,0,german,1,0,1,1,100,2,24,0,0,0|0|0|0|0")
LOG = """GERMAN_DUEL roster_default=allies
GERMAN_DUEL roster_default=restored
GYM_LUA: DUEL_ROSTER players=2 ownHuman=true oppHuman=false oppIsAI=true
GYM_LUA: OPP_AI_VERIFIED oppPid=1001 isAI=true aiEnabled=true reqDiff=3 actualDiff=3
GYM_LUA: OWN_CONTROL pid=1003 team=0 race=german aiEnabled=false oppRace=soviet
GYM_LUA: SLOT_RATES ownDiff=0 ownFuel=4.00 oppFuel=7.68 oppTeam=1
GYM_LUA: Gym_Init OK fac=german diff=3 ownTeam=0
gym_engine: hot-loaded model=test fac=1 gen=1595
GYM_POLICY explore=0
GYM_STEP #1 t=2.9
GYM_EP_END ep=1 fac=1 win=-1
GYM_TRAJ_COMMIT ep=1 gen=1595
"""


class RealtimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.user = self.root / "user"
        self.rec = self.user / "playback/temp.rec"
        self.rec.parent.mkdir(parents=True)
        self.out = self.root / "output"
        self.now = time.time()

    def test_rename_copy_collision_and_reversed_team(self):
        retail = self.root / "Documents"
        retail.mkdir()
        (retail / "temp.rec").write_bytes(b"keep")
        self.rec.write_bytes(b"new")
        with patch.object(ra, "playback_directory", return_value=retail):
            for _ in range(2):
                saved = ra.archive_replay(self.user, self.out, faction="german", started=self.now,
                    winner=1, tickers=[328, 0], own_team=2, export=True)
                self.assertIn("german_loss_VP0-328", saved["path"])
                self.assertEqual(Path(saved["export"]).read_bytes(), b"new")
        self.assertEqual(len(list(retail.glob("*.rec"))), 3)
        self.assertEqual(len(list(self.out.glob("*.rec"))), 2)
        self.assertEqual((retail / "temp.rec").read_bytes(), b"keep")

    def test_interrupted_and_failed_optional_export(self):
        self.rec.write_bytes(b"partial")
        with patch.object(ra, "playback_directory", side_effect=PermissionError("denied")) as export:
            item = ra.archive_replay(self.user, self.out, faction="german", started=self.now,
                                     winner=None, tickers=None, export=True)
            self.assertIn("interrupted_VPNA-NA", item["path"])
            export.assert_not_called()
            item = ra.archive_replay(self.user, self.out, faction="soviet", started=self.now,
                                     winner=1, tickers=[42, 0], export=True)
            self.assertIn("soviet_win_VP42-0", item["path"])
            self.assertEqual(item["export_error"], "denied")
            self.assertTrue(Path(item["path"]).exists())

    def test_missing_empty_and_stale_rejected(self):
        for data in (None, b"", b"previous"):
            if data is not None:
                self.rec.write_bytes(data)
            with self.assertRaises(OSError):
                ra.archive_replay(self.user, self.out, faction="soviet", started=self.now+120,
                                  winner=2, tickers=[0, 328], timeout=0)
        self.assertFalse(self.out.exists())

    def test_real_slot_order_and_same_race_failure(self):
        rt.verify_roster(parse_observer_status(STATUS), "german", 3)
        for change in (("soviet", "german"), ("1,3,0;", "1,1,0;"), ("german,1,0", "german,1,1")):
            with self.assertRaises(RuntimeError):
                rt.verify_roster(parse_observer_status(STATUS.replace(*change)), "german", 3)

    def test_opening_proof(self):
        self.assertTrue(rt.verify_start(LOG, "german", 3, 1595))
        self.assertFalse(rt.verify_start("bootstrap ready", "german", 3, 1595))
        for line in ("GYM_LUA: Gym_Init FAILED: own_p=table opp_p=nil", "FATAL_DUEL_ROSTER",
                     LOG.replace("restored", "missing"), LOG.replace("actualDiff=3", "actualDiff=1")):
            with self.assertRaises(RuntimeError):
                rt.verify_start(line, "german", 3, 1595)

    def test_observer_stall_is_bounded(self):
        log = self.root / "bridge.log"
        log.write_text(LOG)
        stub = SimpleNamespace(observer_status=lambda _: parse_observer_status(STATUS))
        with patch.object(rt.time, "monotonic", side_effect=[0, 1, 37]), patch.object(rt.time, "sleep"):
            with self.assertRaisesRegex(TimeoutError, "seq=9"):
                rt._watch(stub, None, log, {"sequence": -1, "model_path": "test"}, "german", 3, 1595, 0)

    def test_environment_does_not_leak_to_soviet_or_caller(self):
        with patch.dict(os.environ, COH2_GYM_GERMAN_1V1="old", COH2_GYM_SELFPLAY="1"):
            for side in ("german", "soviet"):
                folder = self.root / side
                folder.mkdir()
                with rt.duel_environment(self.root, folder, side, 3, "unused", 0, folder):
                    self.assertNotIn("COH2_GYM_SELFPLAY", os.environ)
                    self.assertEqual(os.getenv("COH2_GYM_GERMAN_1V1"), "1" if side == "german" else None)
                    self.assertEqual(os.getenv("COH2_FASTSIM_NOSLEEP"), "0")
                self.assertEqual(os.getenv("COH2_GYM_GERMAN_1V1"), "old")
                self.assertEqual(os.getenv("COH2_GYM_SELFPLAY"), "1")

    def test_full_terminal_flow_orders_shutdown_copy_and_cleanup(self):
        self._terminal_flow(False)

    def test_full_tactical_terminal_with_duplex_receipt_and_cleanup(self):
        self._terminal_flow(True)

    def _terminal_flow(self, tactical):
        model = self.root / "test.bin"
        model.write_bytes(struct.pack("<16s4i", b"COH2LNNMOE_V1", 1, 1595, 2, 97961) + bytes(16+97961*4))
        branch = self.root / "branch.bin"
        log = LOG
        if tactical:
            import tactical_ppo_update as ppo
            ppo.initialize(branch, 1)
            log = LOG.replace("GYM_STEP #1", "TACTICAL_LOAD ep=1 fac=1 base=1595 gen=0 sample=0 temp=1.000000\nGYM_STEP #1")
            log = log.replace("GYM_TRAJ_COMMIT", "P4_WINDOW side=german t=80.000 id=1 sid=2 act=0 start=65.000 mask=9 hp0=0.00000000 n0=4 state=short hp1=-1.00000000 n1=-1\nTACTICAL_COMMIT ep=1 fac=1 gen=0 decisions=1\nGYM_TRAJ_COMMIT")
        log = log.replace("hot-loaded model=test ", f"hot-loaded model={model} ")
        events = []
        config = self.user / "configuration_system.lua"
        config.write_bytes(rt.smoke_gym.TEMPLATE_GFX_CFG.read_bytes())
        @contextmanager
        def pool(**kwargs):
            with patch.dict(os.environ, COH2_GYM_ARCHIVES=str(self.root / "Archives")):
                yield
                self.assertTrue(list(self.out.glob("*german_loss_VP0-328.rec")))
                events.append("cleanup")
        manifest = dict(user_data=self.user, authorization=model, scar=model, scar_sha256="mock")
        with patch.object(rt.isolated_stage, "private_archive_pool", pool), \
             patch.object(rt.isolated_stage, "stage_private", return_value=manifest), \
             patch.object(rt.isolated_stage, "select_duel_faction"), \
             patch.object(rt.smoke_gym, "register_battle_build"), \
             patch.object(rt, "desktop_mode",return_value=(2560,1440,300)), \
             patch.object(rt, "VISIBLE_BRIDGE", model), patch.object(rt, "TACTICAL_BRIDGE", branch), \
             patch.dict(rt.CHAMPION_SHA256, german=hashlib.sha256(model.read_bytes()).hexdigest()), \
             patch.object(rt, "VisibleAdapter") as adapter, \
             patch("duplex_live.Shadow") as shadow:
            def attach(weights,output,*,group_text):
                self.assertTrue(group_text)
                self.assertEqual(weights,rt.DUPLEX)
                self.assertEqual(output,self.out/"rt_german_d3/duplex_live.jsonl")
                events.append("shadow")
                os.environ["COH2_GYM_SHADOW_QUEUE"]="test"
                def drain():
                    events.append("drain")
                    return dict(produced=1,consumed=1,dropped=0)
                return SimpleNamespace(close=drain)
            shadow.side_effect=attach
            instance = adapter.return_value
            instance.launch.return_value.pid = 100
            instance.bootstrap.return_value = SimpleNamespace(failure=None, start_called=True)
            instance.observer_status.return_value = parse_observer_status(STATUS.replace("|500,500,-,-|-|", "|0,328,-,-|1|"))
            def launch(request, job):
                self.assertEqual(request.runtime.speed, 1.0)
                self.assertTrue(request.runtime.save_replays)
                self.assertEqual(os.getenv("COH2_GYM_SHADOW_QUEUE"),"test")
                self.assertNotIn("-window",adapter.call_args.args[0].arguments)
                self.assertNotIn("-window",adapter.call_args.args[0].required_steam_launch_options)
                self.assertEqual(os.environ["COH2_GYM_GERMAN_1V1"], "1")
                self.assertIn("-nosound", adapter.call_args.args[0].arguments)
                self.assertEqual(adapter.call_args.args[0].hook_dll, branch if tactical else model)
                scar, = job.parent.glob("*.scar")
                self.assertEqual("Gym_TacticalBranch(" in scar.read_text("utf8"), tactical)
                if tactical:
                    import numpy as np
                    import selfplay as sp
                    self.assertEqual(os.environ["COH2_TACTICAL_GERMAN"], str(branch))
                    folder = Path(os.environ["COH2_GYM_TRAJ_DIR"])
                    hdr = sp.HEADER.pack(0x47594D34,1,3,-1,0,328,80,1,1,0,0,0,0,1,2,1,0,0,4,0,40,0,0,
                                         0,0,1,1595,.3,.4,.5,.2,-3)
                    (folder/"traj_w00_p100_e0001_9.traj").write_bytes(
                        hdr + bytes(sp.MAC-4) + struct.pack("<f", -3.) + bytes(sp.MIC))
                    header = ppo.HEADER.pack(ppo.ROLLOUT_MAGIC,1,1595,0,0,100,1,0,3,-1,1,0,0,328,80,0,1)
                    row = np.zeros(1, ppo.ROW)
                    row["frame"], row["sid"], row["mask"], row["sec"] = 1, 2, 9, 65
                    row["x"][0,-1], row["logp"] = 1., -np.log1p(np.exp(-8.))
                    (folder/"tac_w00_p100_e0001.ttraj").write_bytes(header + row.tobytes())
                name = "coh2_frame_bridge_100.log"
                (Path(tempfile.gettempdir()) / name).write_text(log)
                (job / "native_logs").mkdir()
                (job / "native_logs" / name).write_text(log)
                (self.user / "__promoter_session_observer.txt").write_text(STATUS)
                self.rec.write_bytes(b"open")
                return SimpleNamespace(pid=100)
            instance.launch.side_effect = launch
            instance.restart_to_frontend.side_effect = lambda *a, **kw: events.append("unload")
            def shutdown(session):
                events.append("shutdown")
                self.rec.write_bytes(b"final")
                return SimpleNamespace(process_exited=True, loose_files_restored=True, details={})
            instance.shutdown.side_effect = shutdown
            result = rt.run_one_realtime("german", model, self.out, tactical_branch=tactical,
                                         tactical_model=branch if tactical else None)
            self.assertEqual(Path(result["replay"]["path"]).read_bytes(), b"final")
            self.assertEqual(events, ["shadow","unload", "shutdown", "drain","cleanup"])
            self.assertEqual(result["duplex"]["dropped"],0)
            self.assertEqual(result["display"], dict(windowed=False, width=2560, height=1440, hz=300))
            self.assertEqual("tactical" in result, tactical)
            if tactical:
                info = json.loads((self.out/"rt_german_d3/result.json").read_text())["tactical"]
                self.assertEqual(info["sha256"], hashlib.sha256(branch.read_bytes()).hexdigest())
                self.assertEqual(info["choices"], [1, 0, 0, 0])
                self.assertEqual(info["effective"], [0]*4)
                self.assertTrue(info["logp_verified"])
                self.assertFalse(list((self.out/"rt_german_d3/trajs").iterdir()))

    def test_tactical_cli_and_enabled_default(self):
        with patch.object(rt, "run_one_realtime") as duel:
            for argv in (["--no-tactical-branch", "--tactical-model", "x", "--faction", "soviet"],
                         ["--tactical-branch", "--tactical-model", "x"]):
                with patch.object(sys, "argv", ["rt", *argv]), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rt.main()
            duel.assert_not_called()
            with patch.object(sys, "argv", ["rt"]):
                rt.main()
            self.assertEqual(duel.call_count, 2)
            self.assertTrue(all(call.kwargs["tactical_branch"] for call in duel.call_args_list))
            with patch.object(sys, "argv", ["rt", "--faction", "soviet", "--windowed", "--smoke-seconds", "30",
                                            "--tactical-branch", "--tactical-model", "custom.bin"]):
                rt.main()
            call = duel.call_args
            self.assertEqual(call.args[:2], ("soviet", rt.CHAMPIONS["soviet"]))
            self.assertTrue(all(call.kwargs[k] for k in ("tactical_branch","duplex","windowed")))
            self.assertEqual(call.kwargs["tactical_model"], Path("custom.bin"))
            self.assertEqual(call.kwargs["smoke_seconds"], 30)

    def test_tactical_default_faction_and_environment_isolation(self):
        import tactical_ppo_update as ppo
        defaults = {side: self.root/side/ppo.NAME for side in rt.CHAMPIONS}
        with patch.object(rt, "TACTICAL_BEST", defaults), patch.dict(rt.P4_SHA256), patch.dict(os.environ, COH2_TACTICAL_SAMPLE="1",
                COH2_TACTICAL_GERMAN="stale", COH2_TACTICAL_SOVIET="stale", COH2_TACTICAL_TEMP="6"):
            for seat, side in enumerate(("soviet", "german")):
                folder = self.root/side
                folder.mkdir()
                path = folder/ppo.NAME
                ppo.initialize(path, seat)
                rt.P4_SHA256[side] = hashlib.sha256(path.read_bytes()).hexdigest()
                info = rt.tactical_weights(side, None)
                other = "soviet" if seat else "german"
                with self.assertRaises(ValueError):
                    rt.tactical_weights(other, path)
                with rt.duel_environment(self.root, folder, side, 3, "base", 0, folder, info):
                    self.assertEqual(os.environ["COH2_TACTICAL_"+side.upper()], str(path))
                    self.assertNotIn("COH2_TACTICAL_"+other.upper(), os.environ)
                    self.assertEqual(os.environ["COH2_TACTICAL_SAMPLE"], "0")
                    self.assertEqual(os.environ["COH2_TACTICAL_TEMP"], "1")
                    self.assertEqual(os.environ["COH2_GYM_EXPLORE"], "0")
                self.assertEqual(os.environ["COH2_TACTICAL_SAMPLE"], "1")
                self.assertEqual(os.environ["COH2_TACTICAL_"+other.upper()], "stale")
                path.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    rt.tactical_weights(side, path)

    def test_tactical_load_proof_cannot_fall_back(self):
        marker = "TACTICAL_LOAD ep=1 fac=1 base=1595 gen=6 sample=0 temp=1.000000\n"
        self.assertTrue(rt.verify_start(marker+LOG, "german", 3, 1595, 6))
        for bad in ("", marker*2, marker.replace("gen=6", "gen=12"), marker.replace("sample=0", "sample=1"),
                    marker.replace("temp=1", "temp=6"), marker.replace("fac=1", "fac=0")):
            with self.assertRaises(RuntimeError):
                rt.verify_start(bad+LOG, "german", 3, 1595, 6)

    def test_tactical_failure_cleans_private_traces_only(self):
        import tactical_ppo_update as ppo
        model = self.root / "model.bin"
        model.write_bytes(struct.pack("<16s4i", b"COH2LNNMOE_V1", 0, 1587, 2, 97961) + bytes(16+97961*4))
        branch = self.root / "tactical.bin"
        ppo.initialize(branch, 0)
        foreign = self.root/"keep.traj"
        foreign.write_bytes(b"keep")
        def fail(*args):
            folder = Path(os.environ["COH2_GYM_TRAJ_DIR"])
            (folder/"a.traj").touch()
            (folder/"b.ttraj.tmp").touch()
            raise RuntimeError("stage failure")
        with patch.dict(os.environ, COH2_GYM_ARCHIVES=str(self.root / "Archives")), \
             patch.object(rt, "TACTICAL_BRIDGE", model), \
             patch.object(rt.isolated_stage, "private_archive_pool") as pool, \
             patch.object(rt.isolated_stage, "stage_private", side_effect=fail):
            with self.assertRaisesRegex(ValueError, "frozen"):
                rt.run_one_realtime("soviet", model, self.out, tactical_branch=True, tactical_model=branch)
            pool.assert_not_called()
            with patch.dict(rt.CHAMPION_SHA256, soviet=hashlib.sha256(model.read_bytes()).hexdigest()), \
                 self.assertRaisesRegex(RuntimeError, "stage failure"):
                rt.run_one_realtime("soviet", model, self.out, windowed=True, tactical_branch=True,
                                    tactical_model=branch, traj_dir=self.root)
        self.assertEqual(list(self.root.rglob("*traj*")), [foreign])

    def test_display_physical_pixels_and_real_adapter_filter(self):
        template=rt.smoke_gym.TEMPLATE_GFX_CFG.read_bytes()
        path=self.user/"configuration_system.lua"
        for windowed in (True,False):
            path.write_bytes(template)
            with patch.object(rt,"desktop_mode",return_value=(3840,2160,144)):
                display,flags=rt.demo_display(self.user,windowed)
            cfg=rt.NativeAdapterConfiguration(policy_path=path,hook_dll=path,arguments=(*flags,"-nomovies","-nosound"),
                required_steam_launch_options=("-nomovies","-nosound"),hide_game_window=False,
                isolate_game_desktop=False)
            self.assertEqual(rt.VisibleAdapter(cfg)._background_argument_errors(),[])
            self.assertEqual("-window" in rt.VisibleAdapter(cfg)._background_arguments(),windowed)
            self.assertIn("-window",rt.PinnedNativeRuntimeAdapter(cfg)._background_arguments())
            if windowed:
                self.assertEqual(path.read_bytes(),template)
            else:
                for k,v in (("window",0),("width",3840),("height",2160),("refreshratenumerator",14400)):
                    self.assertRegex(path.read_text(),rf'"{k}",\s*value = {v},')
        self.assertEqual(rt.smoke_gym.TEMPLATE_GFX_CFG.read_bytes(),template)

    def test_disabled_shadow_and_failure_cleanup(self):
        with patch("duplex_live.Shadow") as shadow:
            with rt.duel_record(self.root,{},False):
                pass
            shadow.assert_not_called()
            shadow.return_value.close.side_effect=RuntimeError("empty stream")
            with self.assertRaisesRegex(RuntimeError,"launch"):
                with rt.duel_record(self.root,{},True):
                    raise RuntimeError("launch failed")
            shadow.return_value.close.assert_called_once()
            self.assertIn("empty stream",(self.root/"result.json").read_text())

    def test_interleaved_utf8_is_grouped_by_squad(self):
        from duplex_live import Shadow
        stream=Shadow.__new__(Shadow)
        stream.log=io.StringIO()
        stream.ep=1
        stream.meta={1:dict(frame=15),2:dict(frame=15)}
        stream.state=lambda sq: dict(epoch=1)
        stream.utterances={}
        for x,y in zip("先占点","往后撤"):
            stream.emit("text",1,text=x)
            stream.emit("text",2,text=y)
        stream.emit("low_margin",2)
        stream.emit("end_text",1)
        stream.emit("end_text",2)
        rows=[json.loads(l) for l in stream.log.getvalue().encode("utf8").splitlines()]
        self.assertEqual([(r["utterance"],r["filtered"]) for r in rows[-2:]],
                         [("先占点",False),("往后撤",True)])

    def test_train_and_selfplay_cannot_export(self):
        import train_native,worker_loop
        for mode in ("train","selfplay"):
            for flag in ("--archive-replays","--export-playback"):
                for mod,extra in ((train_native,["--mode",mode,"--out-dir",str(self.out)]),
                                  (worker_loop,["--worker-id","0","--faction","soviet","--model","x",
                                   "--traj-dir","x","--run-dir","x","--stop-file","x"] +
                                   (["--summary-out","x","--selfplay-german","x"] if mode=="selfplay" else []))):
                    error=io.StringIO()
                    with patch.object(sys,"argv",["test",*extra,flag]),patch.object(mod.signal,"signal"), \
                         redirect_stderr(error),self.assertRaises(SystemExit):
                        mod.main()
                    self.assertIn("replay export",error.getvalue().lower())

    def test_batched_eval_closes_and_saves_each_native_writer(self):
        self._exercise_eval(commit=True)

    def test_batched_eval_keeps_final_replay_if_trajectory_commit_is_missing(self):
        self._exercise_eval(commit=False)

    def _exercise_eval(self, commit):
        import worker_loop as worker
        fixture = self.root / "model"
        fixture.write_bytes(struct.pack("<16s4i", b"COH2LNNMOE_V1", 1, 1595, 2, 97961) + bytes(16+97961*4))
        summary = self.root / "summary.json"
        manifest = dict(user_data=self.user, authorization=fixture, scar=fixture, scar_sha256="mock")
        argv = ["worker_loop.py", "--worker-id", "0", "--model", str(fixture), "--faction", "german",
                "--run-dir", str(self.out / "eval_runs"), "--traj-dir", str(self.out / "trajs"),
                "--max-episodes", "2", "--summary-out", str(summary), "--stop-file", str(self.root / "stop"),
                "--archive-replays", "--german-1v1", "--diff", "3", "--explore", "0"]
        with patch.object(sys, "argv", argv), patch.object(worker.signal, "signal"), \
             patch.dict(os.environ, COH2_GYM_ARCHIVES=str(self.root / "Archives")), \
             patch.object(tempfile, "tempdir", tempfile.tempdir), \
             patch.object(worker, "stage_worker_safe", return_value=manifest), \
             patch.object(worker, "register_battle_build"), patch.object(rt.isolated_stage, "clean_private"), \
             patch.object(rt.isolated_stage, "select_duel_faction"), \
             patch.object(worker, "PinnedNativeRuntimeAdapter") as adapter:
            instance = adapter.return_value
            instance.launch.return_value.pid = 101
            def bootstrap(session, request, script, ep, **kw):
                self.assertTrue(request.runtime.save_replays)
                with (Path(tempfile.gettempdir()) / "coh2_frame_bridge_101.log").open("a") as stream:
                    stream.write(f"GYM_TRAJ_COMMIT ep={ep} gen=1595\n")
                self.rec.write_bytes(b"open")
                return SimpleNamespace(failure=None, start_called=True)
            instance.bootstrap.side_effect = bootstrap
            instance.observer_status.return_value = parse_observer_status(STATUS.replace("|500,500,-,-|-|", "|80,0,-,-|0|"))
            def unload(*args, **kw):
                self.rec.write_bytes(f"closed-{instance.restart_to_frontend.call_count}".encode())
            instance.restart_to_frontend.side_effect = unload
            if not commit:
                # Skip the five second wait, leaving the world at its real
                # terminal state with no commit in the per-episode log.
                def no_commit(*args, **kwargs):
                    self.rec.write_bytes(b"open")
                    return SimpleNamespace(failure=None, start_called=True)
                instance.bootstrap.side_effect = no_commit
                with patch.object(worker, "time", wraps=time) as clock:
                    clock.monotonic.side_effect = [0, 6]
                    self.assertEqual(worker.main(), 5)
                self.assertFalse(summary.exists())
                self.assertEqual([p.read_bytes() for p in self.out.glob("*.rec")], [b"closed-1"])
                return
            self.assertEqual(worker.main(), 0)
            episodes = json.loads(summary.read_text())["episodes"]
            self.assertEqual([Path(x["replay"]["path"]).read_bytes() for x in episodes],
                             [b"closed-1", b"closed-2"])
