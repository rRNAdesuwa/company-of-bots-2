"""Actual canonical-context storage roundtrip and eligibility rejection."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np

T=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(T.parent),str(T/'learner/recovery_v21')]
from fresh_start_20261006_trial.evaluation.disk_trajectory_store_player_view_v23 import Store,specs
from fresh_start_20261006_trial.learner.recovery_v23.player_view_cache import verify_replay_proof


class PlayerViewStoreTests(unittest.TestCase):
    def test_full_context_and_public_mask_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix='player_view_store_') as td:
            store=Store(td,np,34)
            row={k:np.zeros(shape,dtype=dtype) for k,dtype,shape in specs(np,34)}
            row['player_view_context']=np.linspace(-.125,.75,192,dtype=np.float32)
            row['public_point_target'][[5,190,191]]=True
            store.add(row,dict(outcome='diagnostic_not_eligible'));store.credit(.375,2.5)
            npz=Path(td)/'diagnostic.npz';contract=store.write_npz(npz,False,lambda:None);store.close()
            with np.load(npz,allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['player_view_context'][0],row['player_view_context'])
                np.testing.assert_array_equal(saved['public_point_target'][0],row['public_point_target'])
                self.assertFalse(saved['terminated'].any())
                self.assertEqual(float(saved['reward'][0]),.375)
                self.assertEqual(float(saved['dt'][0]),2.5)
            self.assertEqual(contract['player_view_context']['shape'],[1,192])

    def test_diagnostic_or_missing_observation_proof_cannot_train(self):
        with self.assertRaisesRegex(ValueError,'missing full'):verify_replay_proof({},'not_read')
        with tempfile.TemporaryDirectory(prefix='player_view_proof_') as td:
            import hashlib
            p=Path(td)/'proof.json';p.write_text(json.dumps(dict(schema='full_natural_player_view_replay_v23',training_eligible=False)),encoding='utf8')
            binding=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError,'training_eligible'):
                verify_replay_proof(dict(player_view_replay_proof=binding),'not_read')

    def test_unreleased_trainer_import_has_no_launch_side_effect(self):
        from fresh_start_20261006_trial.learner.recovery_v23 import train_round_player_view as trainer
        self.assertEqual(trainer.TRAJECTORY_SCHEMA,'player_view_runtime_trajectory_v23')
        self.assertFalse((T/'learner/recovery_v23/SOURCE_READY.json').exists())


if __name__=='__main__':unittest.main()
