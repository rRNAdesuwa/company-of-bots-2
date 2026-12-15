"""Offline expert regressions, with no live game or checkpoint dependencies."""
import contextlib
import io
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import train_native as train

ROOT=Path(__file__).resolve().parent

class ExpertTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform=='win32' and shutil.which('g++'), 'Windows and WinLibs')
    def test_controls(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            test=Path(td)/'check.exe'
            subprocess.run(['g++','-std=c++20','-O1',str(ROOT/'expert_audit/test_expert.cpp'),
                            '-o',str(test)],check=True,cwd=td)
            subprocess.run([str(test)],check=True,cwd=td)

    def test_guard(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            files=[Path(td)/str(i) for i in range(3)]
            for p,w in zip(files,[1,-1,-1]):
                p.write_bytes(struct.pack('<Iiii',0x47594D34,1,3,w))
            self.assertEqual(train.batch_wins(files,'german',3),1)
            self.assertEqual(train.batch_wins(files[1:],'german',3),0)
            for team,diff in [('soviet',3),('german',2)]:
                with self.assertRaises(ValueError):
                    train.batch_wins(files,team,diff)
            files[1].write_bytes(b'bad')
            with self.assertRaises(ValueError):
                train.batch_wins(files,'german',3)

    def test_winless_no_update(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            root=Path(td)
            src=root/'source.bin'
            src.write_bytes(struct.pack('<16sii',b'SYNTH',1,88))
            class FakeWorker:
                def poll(self):return 0
                def wait(self,timeout=None):return 0
            def fake(**args):
                (args['traj_dir']/'traj_w00_1.traj').write_bytes(struct.pack('<Iiii',0x47594D34,1,3,-1))
                return FakeWorker()
            argv=['train_native.py','--init-model',str(src),'--out-dir',td,'--workers','1','--diff','3',
                  '--mode','train','--faction','german','--batch-eps','1','--iters','1',
                  '--sync-batches','--min-batch-wins','1','--stagger-s','0']
            txt=io.StringIO()
            with patch.object(train,'spawn_worker',fake), patch.object(train.signal,'signal'), \
                 patch.object(sys,'argv',argv), patch.object(train.subprocess,'run') as updater, \
                 contextlib.redirect_stdout(txt):
                self.assertEqual(train.main(),0)
                updater.assert_not_called()
            self.assertIn('PPO_SKIPPED',txt.getvalue())
            self.assertEqual((root/'ostheer_lnn_moe.bin').read_bytes(),src.read_bytes())
            self.assertFalse(list(root.rglob('*.traj*')))
            self.assertFalse(list(root.glob('*.opt')))
