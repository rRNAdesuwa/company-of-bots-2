"""Offline regressions for updater output parsing and checkpoint selection."""
import contextlib
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import train_native as trainer


def metric(gen, wins, dvp):
    return (
        f"[NATIVE-PPO gen={gen} fac=SOV eps=24] WR={100*wins/24:5.1f}% "
        f"({wins}W/{24-wins}L/0D) dVP={dvp} sec=1559 K/L=18.5/11.4 VK=3.4 "
        "B=0.7 U=14.2 T3=38% T4=8% MT=0.12 cmd=103345/30 rew=-0.750 | "
        "ep=2 KL(m=0.01234123,i=0.00176543,p=0.00000049)"
    )


class TrainingMetricsTest(unittest.TestCase):
    def test_empty_map_list_fails_before_staging(self):
        args = ["train_native.py", "--mode", "eval", "--faction", "soviet", "--init-model",
                "dummy.bin", "--out-dir", "unused", "--maps", ",  ,", "--isolated-stage"]
        with patch.object(sys, "argv", args), patch.object(trainer.signal, "signal"), \
                patch.object(trainer, "run") as run, contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as exc:
            trainer.main()
        self.assertEqual(exc.exception.code, 2)
        run.assert_not_called()

    def test_padded_signed_dvp_and_small_kl(self):
        for value in (" -40.7", "  +9.0", "-114.1", "+112.3", "  +0.0"):
            with self.subTest(value=value):
                parsed = trainer.parse_ppo_line(metric(1552, 3, value))
                self.assertEqual(parsed["dvp"], float(value))
                self.assertAlmostEqual(parsed["kl_p"], 0.00000049, places=10)
        self.assertIsNone(trainer.parse_ppo_line(metric(1552, 3, "nan")))
        self.assertIsNone(trainer.parse_ppo_line("[GRAD epoch=1] norm(m=0,i=0,p=0)"))

    def test_best_and_resume(self):
        # Replay formatted output only. No game, optimizer or production weights.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as scratch:
            root = Path(scratch)
            init = root / "seed.bin"
            init.write_bytes(b"seed")
            out = root / "out"
            fake_worker = Mock()
            fake_worker.poll.return_value = 0

            def worker(**kwargs):
                (kwargs["traj_dir"] / "stub.traj").touch()
                fake_worker.poll.return_value = None
                fake_worker.wait.side_effect = lambda **kw: setattr(fake_worker.poll, "return_value", 0)
                return fake_worker

            lines = iter([(1551, 1, "-114.1"), (1552, 3, " -40.7"), (1553, 4, " -89.6"),
                          (1556, 4, " -85.8"), (1560, 4, "-119.1")])

            def update(cmd, **kwargs):
                gen, wins, dvp = next(lines)
                Path(cmd[cmd.index("--model") + 1]).write_bytes(str(gen).encode())
                return subprocess.CompletedProcess(cmd, 0, metric(gen, wins, dvp), "")

            log = io.StringIO()
            with patch.object(trainer, "spawn_worker", worker), patch.object(
                trainer.subprocess, "run", update
            ), contextlib.redirect_stdout(log), patch.object(trainer.signal, "signal"):
                for iters in (4, 1):
                    args = ["train_native.py", "--faction", "soviet", "--init-model", str(init),
                            "--out-dir", str(out), "--workers", "1", "--batch-eps", "1",
                            "--iters", str(iters)]
                    with patch.object(sys, "argv", args):
                        self.assertEqual(trainer.main(), 0)
            self.assertEqual(log.getvalue().count("NEW BEST saved"), 4)
            self.assertEqual((out / "best_soviet_lnn_moe.bin").read_bytes(), b"1553")
            with (out / "metrics.csv").open(encoding="utf-8", newline="") as f:
                self.assertEqual([int(r["gen"]) for r in csv.DictReader(f)],
                                 [1551, 1552, 1553, 1556, 1560])
            self.assertEqual(init.read_bytes(), b"seed")

    def test_sync_balances_maps_and_saves_behavior(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as scratch:
            root = Path(scratch)
            init = root / "seed.bin"
            init.write_bytes(b"1550")
            out = root / "out"
            starts = []

            def spawn(**kw):
                worker = Mock()
                worker.poll.return_value = 0
                wid = kw["wid"]
                starts.append((wid, int(kw["model_path"].read_bytes()), kw["max_episodes"]))
                for ep in range(kw["max_episodes"]):
                    (kw["traj_dir"] / f"traj_w{wid:02d}_e{ep}.traj").touch()
                return worker

            def update(cmd, **kw):
                self.assertIn("--strict-gen", cmd)
                samples = list((out / "trajs").glob("*.traj"))
                self.assertEqual(len(samples), 4)
                for path in samples:
                    path.unlink()
                model = Path(cmd[cmd.index("--model")+1])
                gen = int(model.read_bytes()) + 1
                model.write_bytes(str(gen).encode())
                return subprocess.CompletedProcess(cmd, 0, metric(gen, gen - 1550, "+12"), "")

            args = ["train_native.py", "--faction", "soviet", "--init-model", str(init),
                    "--out-dir", str(out), "--workers", "2", "--maps", "angoville,caen",
                    "--sync-batches", "--batch-eps", "4", "--stagger-s", "0", "--iters", "2"]
            with patch.object(trainer, "spawn_worker", spawn), patch.object(trainer.subprocess, "run", update), \
                    patch.object(trainer.signal, "signal"), patch.object(sys, "argv", args), \
                    patch.object(trainer.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(trainer.main(), 0)
            self.assertEqual(starts, [(0,1550,2),(1,1550,2),(0,1551,2),(1,1551,2)])
            self.assertEqual((out / "best_soviet_lnn_moe.bin").read_bytes(), b"1551")
            self.assertEqual((out / "soviet_lnn_moe.bin").read_bytes(), b"1552")

    def test_failed_eval_cannot_pass_on_stale_summary(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as scratch:
            root = Path(scratch)
            runs = root / "eval_runs"
            runs.mkdir()
            old = runs / "eval_summary_w00.json"
            old.write_text('{"episodes":[{"won":true}],"gym_ep_ends":["old"]}', encoding="utf-8")
            worker = Mock()
            worker.poll.return_value = 3
            args = ["train_native.py", "--mode", "eval", "--faction", "soviet", "--init-model",
                    "dummy.bin", "--out-dir", str(root), "--workers", "1", "--eval-eps-per-worker", "1"]
            with patch.object(trainer, "spawn_worker", return_value=worker), patch.object(trainer.signal, "signal"), \
                    patch.object(sys,"argv",args), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Incomplete evaluation"):
                    trainer.main()
            self.assertFalse(old.exists())
            summary = trainer.json.loads((root / "eval_soviet_d2.json").read_text())
            self.assertEqual((summary["rc3"], summary["total"]), (1,0))


if __name__ == "__main__":
    unittest.main()
