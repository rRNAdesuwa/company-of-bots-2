"""The two-slot roster is opt-in for Germany. Never alter a shared profile."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import isolated_stage
import train_native

GYM = Path(__file__).resolve().parent
MAPS = ('across_the_rhine_2v2', 'arnhem_checkpoint', 'crossing_in_the_woods',
        'angoville', 'crossroads', 'caen', 'bayeux', 'novgorod_outskirts')


class GermanDuelTests(unittest.TestCase):
    def test_lobby_and_observer_separation(self):
        from smoke_gym import build_1v1_request, build_gym_scar
        with tempfile.TemporaryDirectory(dir=GYM) as folder:
            scar = Path(folder) / 'test.scar'
            for own, opp in [('german', 'soviet'), ('soviet', 'german')]:
                for mid in MAPS:
                    r = build_1v1_request(mid, own, 3)
                    self.assertFalse(r.lobby.validate())
                    self.assertEqual(r.lobby.map.slots, 4 if mid == MAPS[0] else 2)
                    slots = [(s.controller, s.faction, s.team, s.difficulty)
                             for s in r.lobby.slots if s.controller != 'closed']
                    self.assertEqual(slots, [('training_agent', own, 1, 'standard'),
                                             ('computer', opp, 2, 'expert')])
                build_gym_scar(scar, own, 3, german_1v1=own=='german')
                script = scar.read_text(encoding='utf-8')
                self.assertIn("GYM_TWO_SLOT = true", script)
                self.assertIn("PROMOTER_CAPABILITY_SESSION_READ_ONLY = false", script)
                self.assertNotIn("__gym_obs_destroy", script)
                self.assertLess(script.index("FATAL_DUEL_ROSTER"), script.index("OPP_AI_VERIFIED"))
            build_gym_scar(scar, 'german', 3)
            script = scar.read_text(encoding='utf-8')
            self.assertNotIn("GYM_TWO_SLOT = true", script)
            self.assertIn("__gym_obs_destroy", script)

    def test_unsafe_rosters_rejected_before_stage(self):
        args = ['train_native.py', '--mode', 'eval', '--german-1v1',
                '--init-model', 'unused', '--out-dir', 'unused', '--faction']
        for bad in [['soviet', '--reuse-archives'], ['german'],
                    ['german', '--reuse-archives', '--legacy-german-eval']]:
            with patch.object(sys, 'argv', args+bad), patch.object(train_native.signal, 'signal'), \
                    patch.object(isolated_stage, 'private_archive_pool') as pool, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_native.main()
            pool.assert_not_called()

    def test_private_preference_preserves_other_fields_and_rejects_links(self):
        with tempfile.TemporaryDirectory(dir=GYM) as tmp:
            root = Path(tmp) / ('stage_%d' % os.getpid())
            ini = root / 'user/local.ini'
            ini.parent.mkdir(parents=True)
            original = b'[]' + b'\r\nlatest_race=soviet\r\nother=\xff\r\n'
            ini.write_bytes(original)
            isolated_stage.select_duel_faction(root, 'german')
            self.assertEqual(ini.read_bytes(), original.replace(b'soviet', b'german'))
            isolated_stage.select_duel_faction(root, 'soviet')
            self.assertEqual(ini.read_bytes(), original)
            for malformed in [b'[]', original*2]:
                ini.write_bytes(malformed)
                with self.assertRaises(ValueError):
                    isolated_stage.select_duel_faction(root, 'german')
                self.assertEqual(ini.read_bytes(), malformed)
            ini.write_bytes(original)
            duplicate = root / 'shared.ini'
            os.link(ini, duplicate)
            with self.assertRaises(ValueError):
                isolated_stage.select_duel_faction(root, 'german')
            self.assertEqual(duplicate.read_bytes(), original)

    def test_1v1_carried_across_synchronous_rollouts(self):
        with tempfile.TemporaryDirectory(dir=GYM) as tmp:
            directory = Path(tmp)
            init = directory / 'fixture'
            init.write_bytes(b'one')
            args = ['train_native.py', '--mode', 'train', '--german-1v1', '--reuse-archives',
                    '--faction', 'german', '--diff', '3', '--init-model', str(init),
                    '--workers', '1', '--out-dir', str(directory), '--batch-eps', '1',
                    '--sync-batches', '--iters', '2', '--stagger-s', '0']
            from test_train_native import metric
            calls = []

            def spawn(cmd, **kw):
                from unittest.mock import Mock
                calls.append(cmd)
                (directory / 'trajs/traj_w00_stub.traj').touch()
                proc = Mock()
                proc.poll.return_value = 0
                return proc

            def ppo(cmd, **kw):
                (directory / 'trajs/traj_w00_stub.traj').unlink()
                line = metric(1580+len(calls), 1, '+12').replace('SOV', 'GER')
                return train_native.subprocess.CompletedProcess(cmd, 0, line, '')

            with patch.object(sys, 'argv', args), patch.object(train_native.signal, 'signal'), \
                    patch.object(isolated_stage, 'private_archive_pool', return_value=contextlib.nullcontext()) as pool, \
                    patch.object(train_native.subprocess, 'Popen', spawn), \
                    patch.object(train_native.subprocess, 'run', ppo), \
                    patch.object(train_native.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(train_native.main(), 0)
            pool.assert_called_once_with(human=True)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all('--german-1v1' in cmd for cmd in calls))
