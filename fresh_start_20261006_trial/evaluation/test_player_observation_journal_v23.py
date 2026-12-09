"""Durable observation storage must include waits and reject tampering."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from .player_observation_journal_v23 import PlayerObservationJournal, verify_journal, validate_arrays


class JournalTests(unittest.TestCase):
    def test_real_retained_native_input_dtypes_are_preserved(self):
        path=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/recovery_v13/diagnostics/player_view_v23_751158816fa141999a777d11b8d4b61a/player_observations/input_000000000.npz')
        with np.load(path,allow_pickle=False) as source:
            arrays={key:source[key].copy() for key in source.files}
        validate_arrays(arrays)
        self.assertEqual(arrays['features'].dtype,np.float16)
        self.assertEqual(arrays['blueprints'].dtype,np.int32)
        self.assertEqual(arrays['actor_types'].dtype,np.int8)

    def fixture(self, journal, tick, wait):
        import hashlib
        rgb = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
        binding = dict(width=6, height=5, rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                       full_resolution=True, no_crop=True, no_downsampling=True,
                       seqlock_verified=True, captured_at_unix_ns=10, read_at_unix_ns=11)
        pixel = journal.capture(rgb, binding)
        arrays=dict(features=np.zeros((192,24),np.float32),blueprints=np.zeros(192,np.int64),
                    present=np.ones(192,bool),actor_types=np.full(192,-1,np.int64),
                    scalar=np.zeros(16,np.float32),player_view_context=np.zeros(192,np.float32),
                    production_support=np.zeros((192,32),bool),production_weights=np.ones(32,np.float32))
        arrays.update({k:np.zeros(192,bool) for k in
                       ('construction_actor','reserved_actor','retreat_actor','production_actor')})
        arrays.update(complete=tick, player_view=dict(schema='causal_player_view_v23',
                      completed_world_ticks=tick, own_hud={'game_time': tick}),
                      keys=[('entity', 7)], public_point_bindings={7: {}},
                      player_pixels_binding=pixel, player_pixels_receipt={},
                      player_view_fact_receipt={}, neural_domain_leaf_counts={})
        return dict(frame=arrays, wait=wait, sampling={'decision_counter': tick})

    def test_waits_full_pixels_and_all_observations_survive_close(self):
        with tempfile.TemporaryDirectory() as output:
            journal = PlayerObservationJournal(output)
            journal.add(self.fixture(journal, 1, True))
            journal.add(self.fixture(journal, 2, False))
            receipt = journal.close()
            checked = verify_journal(receipt['path'])
            self.assertEqual(checked['observations'], 2)
            self.assertEqual(checked['chain_sha256'], receipt['chain_sha256'])
            self.assertFalse(receipt['training_eligible'])
            with np.load(journal.root/'input_000000001.npz') as inputs:
                self.assertTrue(inputs['public_point_target'][0])
                self.assertEqual(inputs['player_view_context'].shape, (192,))

    def test_edits_missing_files_and_reordered_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as output:
            journal = PlayerObservationJournal(output)
            journal.add(self.fixture(journal, 1, True))
            journal.add(self.fixture(journal, 2, False))
            journal.close()
            original = journal.path.read_bytes()
            lines = original.splitlines(keepends=True)
            journal.path.write_bytes(b''.join(reversed(lines)))
            with self.assertRaisesRegex(ValueError, 'chain mismatch'):
                verify_journal(journal.path)
            journal.path.write_bytes(original)
            inputs = journal.root/'input_000000000.npz'
            inputs.write_bytes(inputs.read_bytes()+b'edited')
            with self.assertRaisesRegex(ValueError, 'file binding differs'):
                verify_journal(journal.path)

    def test_future_pixels_and_repeated_observations_are_rejected(self):
        with tempfile.TemporaryDirectory() as output:
            journal = PlayerObservationJournal(output)
            predicted = self.fixture(journal, 1, True)
            journal.add(predicted)
            with self.assertRaisesRegex(ValueError, 'noncausal'):
                journal.add(predicted)
            import time
            pixel=predicted['frame']['player_pixels_binding']
            future=dict(pixel,captured_at_unix_ns=time.time_ns()+10**12,
                        read_at_unix_ns=time.time_ns()+10**12+1)
            with self.assertRaisesRegex(ValueError,'future'):
                journal.capture(np.arange(90,dtype=np.uint8).reshape(5,6,3),future)
            journal.close()

    def test_wait_frame_with_malformed_shape_or_support_is_rejected(self):
        with tempfile.TemporaryDirectory() as output:
            journal=PlayerObservationJournal(output)
            predicted=self.fixture(journal,1,True)
            predicted['frame']['scalar']=np.zeros(192,np.float32)
            with self.assertRaisesRegex(ValueError,'shape/dtype: scalar'):journal.add(predicted)
            predicted['frame']['scalar']=np.zeros(16,np.float32)
            predicted['frame']['production_actor'][0]=True
            with self.assertRaisesRegex(ValueError,'actor/support differ'):journal.add(predicted)
            journal.close()


if __name__ == '__main__':
    unittest.main()
