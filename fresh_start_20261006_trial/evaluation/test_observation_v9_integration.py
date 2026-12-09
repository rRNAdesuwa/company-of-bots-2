from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import sys
import numpy as np
from . import native_match_reward_observation_v9 as runtime
from . import run_trial_match_reward_observation_v9 as entry
from . import test_own_battle_metrics_v2 as fixture
T=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(T/'learner/reward_tech_v6'))
from disk_arrays import Writer


class Tests(unittest.TestCase):
    def test_production_record_diagnostic_exclusion_resources_and_index(self):
        with tempfile.TemporaryDirectory() as folder:
            trace=runtime.Trajectory(folder,token='episode-token-exact',roles={'model_player_id':1003},source_hashes={'test':'fixture'},diagnostic_only=True)
            r,f=fixture.row();trace.own_observations.add(r,f)
            frame=dict(features=np.zeros((192,24),np.float32),blueprints=np.zeros(192,np.int64),present=np.zeros(192,bool),actor_types=np.zeros(192,np.int64),scalar=np.zeros(16,np.float32),construction_actor=np.zeros(192,bool),reserved_actor=np.zeros(192,bool),retreat_actor=np.ones(192,bool),sample=10,complete=11)
            decision=dict(action=dict(opcode_index=0,actor=0),opcode_temperature=.65,actor_temperature=.75,policy_version=111,checkpoint_sha256='a'*64,old_log_probability=-1.,value=0.)
            p=dict(rl_decision=decision,prediction=dict(opcode=3,actor=0),frame=frame)
            self.assertEqual(trace.add(p,dict(world_ticks=10,sample_completed_world_ticks=11),{}),0)
            trace.credit({'reward':1.,'dt_game_seconds':2.},{'terminal_source_sha256':'b'*64})
            trace.outcome(0,'ack',native_accepted=True)
            _,meta=trace.persist(terminal={'fixture':True},qualified=True,truncated=False,guard=lambda:None)
            value=json.loads(Path(meta).read_bytes());self.assertFalse(value['training_eligible']);self.assertTrue(value['diagnostic_only'])
            self.assertEqual(value['decision_outcomes'][0]['index'],0)
            self.assertEqual(value['own_resource_battle_observations']['records'][0]['resources']['fuel'],5.5)
            self.assertEqual(value['terminal_source_sha256'],'b'*64)
    def test_all_required_runtime_and_cache_self_pins_mandatory(self):
        self.assertIn('evaluation/disk_trajectory_store_v1.py',entry.REQUIRED_NEW_SOURCES)
        self.assertIn('learner/reward_tech_v6/disk_arrays.py',entry.REQUIRED_NEW_SOURCES)
        with self.assertRaises(RuntimeError):entry.check_required_pins({})
    def test_allocation_refused_before_index_construction_at_original_floor(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            w=Writer(root,'a',(),np.float32);w.append(np.zeros(128,np.float32));d=w.finish()
            with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=2*2**30+32*2**20)):
                with patch('numpy.arange',side_effect=AssertionError('index allocated before floor')):
                    with self.assertRaisesRegex(ValueError,'host floor'):d[:]
    def test_shard_path_replacement_and_content_change_rejected_and_handles_bounded(self):
        import psutil,os
        with tempfile.TemporaryDirectory() as root:
            w=Writer(root,'a',(2,),np.float32);w.append(np.zeros((128,2),np.float32));d=w.finish();p=psutil.Process()
            before=p.num_handles()
            for _ in range(50):d[np.array([1,0,1])]
            self.assertLessEqual(p.num_handles(),before+2)
            with d.paths[0].open('r+b') as stream:stream.seek(-4,2);stream.write(b'1234')
            with self.assertRaises(ValueError):d[0]
            q=Path(root)/'replacement.npy';np.save(q,np.ones((128,2),np.float32));os.replace(q,d.paths[0])
            with self.assertRaises(ValueError):d[0]


if __name__=='__main__':unittest.main(verbosity=2)
