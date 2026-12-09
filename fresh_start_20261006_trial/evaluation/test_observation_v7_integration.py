import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from . import native_match_reward_observation_v7 as runtime
from . import test_own_battle_metrics_v2 as fixture
from . import run_trial_match_reward_observation_v7 as entry

class Tests(unittest.TestCase):
    def test_epoch_version_does_not_change_frozen_sampling_temperature(self):
        frame=dict(features=np.zeros((192,24),np.float32),blueprints=np.zeros(192,np.int64),
            present=np.zeros(192,np.bool_),actor_types=np.zeros(192,np.int64),scalar=np.zeros(16,np.float32),
            construction_actor=np.zeros(192,np.bool_),reserved_actor=np.zeros(192,np.bool_),
            retreat_actor=np.ones(192,np.bool_),sample=10,complete=11)
        decision=dict(action=dict(opcode_index=0,actor=0),opcode_temperature=.65,actor_temperature=.75,
            policy_version=38,checkpoint_sha256='a'*64,old_log_probability=-1.,value=0.)
        predicted=dict(rl_decision=decision,prediction=dict(opcode=runtime.BASIC_OPS[0],actor=0),frame=frame)
        trace=runtime.Trajectory('.',token='fixture',roles=dict(model_player_id=1003),source_hashes={})
        self.assertEqual(trace.add(predicted,dict(world_ticks=10,sample_completed_world_ticks=11),{}),0)
        self.assertEqual(trace.identity['actor_temperature'],.75)
        decision['actor_temperature']=.37
        with self.assertRaisesRegex(ValueError,'temperatures differ'):
            trace.add(predicted,dict(world_ticks=10,sample_completed_world_ticks=11),{})
    def test_probe_persists_resources_but_cannot_train(self):
        with tempfile.TemporaryDirectory() as folder:
            trace=runtime.Trajectory(folder,token='episode-token-exact',roles={'model_player_id':1003},
                source_hashes={'test':'fixture'},diagnostic_only=True)
            r,f=fixture.row();trace.own_observations.add(r,f)
            trace.rows=[dict(features=np.zeros((192,24),np.float32),blueprints=np.zeros(192,np.int64),
                present=np.zeros(192,np.bool_),actor_types=np.zeros(192,np.int64),scalar=np.zeros(16,np.float32),
                construction_actor=np.zeros(192,np.bool_),reserved_actor=np.zeros(192,np.bool_),
                retreat_actor=np.ones(192,np.bool_),opcode_index=0,actor=0,old_log_probability=-1.,value=0.)]
            trace.rewards=[0.];trace.dts=[1.]
            npz,meta=trace.persist(terminal={'fixture':True},qualified=True,truncated=False,guard=lambda:None)
            result=json.loads(Path(meta).read_bytes())
            self.assertFalse(result['training_eligible'])
            self.assertTrue(result['diagnostic_only'])
            self.assertEqual(result['schema'],'reward_tech_runtime_trajectory_v4')
            self.assertEqual(result['own_resource_battle_observations']['records'][0]['resources']['fuel'],5.5)
            fixture.resources.validate_binding(result['own_resource_battle_observations']['records'][0]['original_auxiliary'],1003)
    def test_empty_or_missing_self_pins_rejected(self):
        for pins in ({}, {'unrelated':'0'*64}):
            with self.assertRaises(RuntimeError):entry.check_required_pins(pins)
    def test_oversized_periodic_observations_defer_and_last_retained(self):
        r,f=fixture.row();series=fixture.metrics.ObservationSeries(1003)
        series.add(r,f)
        series.bytes=fixture.metrics.MAX_RETAINED_BYTES//2
        lua=fixture.native_fixture();lua.execute('function World_GetGameTime() return 45 end')
        r,f=fixture.row(lua);f['game_time']=45;series.add(r,f)
        out=series.finish()
        self.assertEqual(len(out['records']),2)
        self.assertEqual(out['records'][-1]['game_time'],45)
        self.assertEqual(out['omitted_frames'],1)

if __name__=='__main__':unittest.main()
