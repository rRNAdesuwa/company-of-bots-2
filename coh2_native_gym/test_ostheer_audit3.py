"""Deterministic public dispatcher checks for German expert games only."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import isolated_stage

ROOT = Path(__file__).resolve().parent

@unittest.skipUnless(sys.platform == 'win32' and shutil.which('g++'), 'Windows and WinLibs')
class OstheerDispatcherTests(unittest.TestCase):
    def test_offline_items_only_for_active_account(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            source = Path(td)
            user = source / 'user'
            user.mkdir()
            name = '76561197960265735item-coh2-coh2.dat'
            (source / name).write_bytes(b'current')
            (source / '76561197960265736item-coh2-coh2.dat').write_bytes(b'other')
            with patch.dict(os.environ, COH2_LOCAL_ITEMS_DIR=td), patch('winreg.OpenKey'), \
                    patch('winreg.QueryValueEx', return_value=(7, 4)):
                isolated_stage.stage_local_items(user)
                self.assertEqual([p.name for p in user.iterdir()], [name])
                self.assertEqual((user / name).read_bytes(), b'current')
                (user / name).write_bytes(b'seed')
                isolated_stage.stage_local_items(user)
                self.assertEqual((user / name).read_bytes(), b'seed')

    def test_direct_launch_uses_current_user_cache_without_env(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td, patch.dict(os.environ), \
                patch('winreg.OpenKey'), patch('winreg.QueryValueEx', return_value=(7, 4)):
            os.environ.pop('COH2_LOCAL_ITEMS_DIR', None)
            seed, local, dest = (Path(td) / p for p in ('seed', 'cache', 'dest'))
            for d in (seed, local, dest):
                d.mkdir()
            name = '76561197960265735item-coh2-coh2.dat'
            (seed / '76561197960265736item-coh2-coh2.dat').write_bytes(b'other')
            (local / name).write_bytes(b'current')
            with patch.object(isolated_stage, 'LOCAL_ITEMS_DIR', local):
                isolated_stage.stage_local_items(dest, seed)
                self.assertEqual([f.name for f in dest.iterdir()], [name])
                self.assertEqual((dest / name).read_bytes(), b'current')
                (seed / name).write_bytes(b'preferred')
                self.assertEqual(isolated_stage.local_items(seed), seed / name)

    def test_missing_or_inactive_account_stops_before_pool(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td, patch('winreg.OpenKey'), \
                patch('winreg.QueryValueEx') as query, patch.dict(os.environ, COH2_LOCAL_ITEMS_DIR=td), \
                patch.object(isolated_stage, 'POOL', Path(td)), patch.object(isolated_stage, 'ARCHIVES', Path(td)), \
                patch('isolated_stage.tempfile.mkdtemp') as allocate:
            (Path(td) / 'Data.sga').write_bytes(b'seed')
            (Path(td) / '76561197960265735item-coh2-coh2.dat').touch()
            for active, message in [(7, 'COH2_LOCAL_ITEMS_DIR'), (0, 'No active Steam user')]:
                query.return_value = (active, 4)
                with self.assertRaisesRegex(RuntimeError, message):
                    with isolated_stage.private_archive_pool(human=False):
                        self.fail('should stop before starting workers')
            allocate.assert_not_called()

    def test_perimeter_economy_recovery_and_masks(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            env = {k:v for k,v in os.environ.items() if not k.startswith("COH2_GYM_")}
            env.update(TEMP=td,TMP=td)
            exe = Path(td)/'dispatch.exe'
            subprocess.run(['g++','-std=c++20','-O1', ROOT/'ostheer_expert_audit3/test_dispatch.cpp','-o',exe],
                           env=env,cwd=td,check=True)
            subprocess.run([exe],env=env,cwd=td,check=True)

