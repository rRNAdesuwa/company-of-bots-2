"""Actor isolation, V1/V2 optimizer migration and real dispatcher regressions."""
from pathlib import Path
import os
import struct
import subprocess
import tempfile
import unittest
import train_native

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT/'ostheer_expert_audit4'


class Audit4(unittest.TestCase):
    def test_route_and_withdraw_choices(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            exe=Path(d)/'test.exe'
            subprocess.run(['g++','-std=c++20','-O1',ROOT/'ostheer_expert_audit5/test_routes.cpp','-o',exe],cwd=d,check=True)
            env={k:v for k,v in os.environ.items() if not k.startswith('COH2_GYM_')}
            subprocess.run([exe],cwd=d,env=env,check=True)

    def test_rejects_bad_v4_returns_before_publishing(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            folder=Path(d)
            exe=folder/'fixture.exe'
            subprocess.run(['gcc','-std=c11','-O1',AUDIT/'test_groups.c','-o',exe],cwd=d,check=True)
            subprocess.run([exe],cwd=d,check=True)
            model=folder/'fixture.bin'
            original=model.read_bytes()
            win=folder/'w.traj'
            good=win.read_bytes()
            for offset,fmt,value in [(12,'i',-1),(124,'f',float('nan'))]:
                # V4 winner is field 4. The last word of the 128-byte header
                # contains the sum of team rewards.
                damaged=bytearray(good)
                struct.pack_into('<'+fmt,damaged,offset,value)
                win.write_bytes(damaged)
                c=subprocess.run([ROOT/'native_ppo_update.exe','--model',model,
                    '--traj-dir',folder,'--epochs','1','--strict-gen','--delete'],
                    cwd=d,text=True,capture_output=True)
                self.assertEqual(c.returncode,7,c.stderr)
                self.assertIn('Invalid V4 return',c.stderr)
                self.assertEqual(original,model.read_bytes())
                self.assertFalse((folder/'fixture.bin.opt').exists())
                self.assertTrue(win.exists())

    def test_independent_targets_rollback_and_clocks(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            folder=Path(d)
            exe=folder/'fixture.exe'
            subprocess.run(['gcc','-std=c11','-O1',AUDIT/'test_groups.c','-o',exe],cwd=d,check=True)
            subprocess.run([exe],cwd=d,check=True)
            src=(folder/'fixture.bin').read_bytes()
            def update(name,m,g,target):
                model=folder/(name+'.bin')
                model.write_bytes(src)
                p=subprocess.run([ROOT/'native_ppo_update.exe','--model',model,'--traj-dir',folder,
                    '--lr','.00015','--epochs','4','--strict-gen','--lr-mac-mult',str(m),
                    '--lr-gate-mult',str(g),'--target-kl',str(target)],text=True,cwd=d,capture_output=True)
                self.assertEqual(p.returncode,0,p.stderr+p.stdout)
                magic,*clocks=struct.unpack_from('<I5i',(folder/(name+'.bin.opt')).read_bytes())
                self.assertEqual(magic,0x4E4F5033)
                metrics=train_native.parse_ppo_line(p.stdout)
                self.assertIsNotNone(metrics,p.stdout)
                self.assertLess(metrics['kl_m'],.025)
                self.assertLess(metrics['kl_g'],.025)
                self.assertIn(f"applied(m={clocks[0]},i=0,p=0,g={clocks[3]}) shared={clocks[4]}",p.stdout)
                return p.stdout,clocks,metrics,model.read_bytes()
            info,clocks,metrics,weights=update('soft',.2,8,.00005)
            self.assertIn('[KL_TARGET] group=3 epoch=1',info,info)
            self.assertEqual(clocks,[4,0,0,1,1],info)
            self.assertGreater(metrics['kl_m'],0)
            info,clocks,metrics,weights=update('hard',.2,200,.002)
            self.assertIn('[KL_STOP] group=3',info,info)
            self.assertEqual(clocks,[4,0,0,0,0],info)
            self.assertEqual(metrics['kl_g'],0)
            _,_,_,ungated=update('macro',.2,0,.002)
            self.assertEqual(weights,ungated)
            info,clocks,metrics,_=update('gate',0,1,.002)
            self.assertEqual(clocks,[0,0,0,4,0],info)
            self.assertEqual(metrics['kl_m'],0)
            self.assertGreater(metrics['kl_g'],0)

