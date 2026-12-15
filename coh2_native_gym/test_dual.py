"""Offline two-faction regressions. All weights here are synthetic."""
import contextlib
import io
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import train_native

ROOT = Path(__file__).resolve().parent


class DualTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'win32' and
                         Path(r'F:\Programs\Promoter_Game_training\coh2training\fresh_start_20261004\toolchain').is_dir(),
                         'Native lobby toolchain required')
    def test_german_player_only_gets_standard_economy(self):
        from smoke_gym import german_slots, SlotConfiguration
        spectator = SlotConfiguration(1, 'training_agent', 1, 'soviet', 'easy')
        owned = SlotConfiguration(2, 'computer', 2, 'german', 'expert')
        opponent = SlotConfiguration(3, 'computer', 1, 'soviet', 'easy')
        slots = [spectator, owned, opponent, SlotConfiguration(4)]
        for diff, rank in enumerate(('easy', 'standard', 'hard', 'expert')):
            for old in (False, True):
                with self.subTest(diff=diff, old=old):
                    result = german_slots(slots, diff, old)
                    self.assertIs(result[0], spectator)
                    self.assertIs(result[3], slots[3])
                    self.assertEqual(result[1].difficulty, rank if old else 'standard')
                    self.assertEqual(result[2].difficulty, rank)
                    self.assertEqual((owned.difficulty, opponent.difficulty), ('expert', 'easy'))

    def test_legacy_economy_is_eval_only(self):
        for bad in ([], ['--mode','eval','--sample-eval'], ['--mode','eval','--faction','soviet']):
            cmd=['train_native.py','--faction','german','--init-model','dummy','--out-dir','unused',
                 '--legacy-german-eval',*bad]
            with patch.object(sys,'argv',cmd), patch.object(train_native.signal,'signal'), \
                    patch.object(train_native,'run') as run, contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                train_native.main()
            run.assert_not_called()

    @unittest.skipUnless(sys.platform=='win32' and shutil.which('g++'), 'Windows and WinLibs')
    def test_german_v4_and_updater_guards(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
            work=Path(scratch)
            env={k:v for k,v in os.environ.items() if not k.startswith('COH2_GYM_')}
            env.update(TEMP=scratch,TMP=scratch)
            test=work/'german.exe'
            subprocess.run(['g++','-std=c++20','-O1',str(ROOT/'dual_audit/test_german.cpp'),'-o',str(test)],
                           env=env,check=True)
            subprocess.run([str(test)],env=env,cwd=work,check=True)
            model=work/'fixture.bin'
            original=model.read_bytes()
            traj,=work.glob('*.traj')
            data=traj.read_bytes()
            self.assertEqual(struct.unpack_from('<Iiii',data),(0x47594D34,1,2,-1))
            for offset,fmt,value,reason in ((0,'I',0x47594D33,'requires V4'),
                                           (12,'i',1,'Invalid V4 return'),
                                           (124,'f',float('nan'),'Invalid V4 return')):
                with self.subTest(reason=reason,value=value):
                    changed=bytearray(data)
                    struct.pack_into('<'+fmt,changed,offset,value)
                    traj.write_bytes(changed)
                    p=subprocess.run([ROOT/'native_ppo_update.exe','--model',model,'--traj-dir',work,
                                      '--strict-gen','--delete'],capture_output=True,text=True,cwd=work)
                    self.assertNotEqual(p.returncode,0)
                    self.assertIn(reason,p.stderr)
                    self.assertEqual(model.read_bytes(),original)
                    self.assertTrue(traj.exists())
                    self.assertFalse((work/'fixture.bin.opt').exists())


if __name__=='__main__':
    unittest.main()
