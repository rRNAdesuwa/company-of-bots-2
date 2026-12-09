import unittest
from unittest.mock import patch
from .player_history_prefetch_v34 import prefetched_raw_slice


class Prefetch(unittest.TestCase):
    def test_preserves_all_ordered_frames_and_final_decoder_state(self):
        def source(receipt, state):
            for n in range(100):
                state['index'] = n+1
                yield bytes([n]), {'sequence': n+1}
        state = {}
        with patch('fresh_start_20261006_trial.evaluation.player_history_prefetch_v34.replay_raw_slice', source):
            rows = list(prefetched_raw_slice({}, state))
        self.assertEqual(rows, [(bytes([n]), {'sequence': n+1}) for n in range(100)])
        self.assertEqual(state['index'], 100)

    def test_original_decoder_failure_propagates_after_all_prior_frames(self):
        def source(receipt, state):
            yield b'ok', {'sequence': 1}
            raise ValueError('original compressed hash differs')
        with patch('fresh_start_20261006_trial.evaluation.player_history_prefetch_v34.replay_raw_slice', source):
            stream = prefetched_raw_slice({}, {})
            self.assertEqual(next(stream), (b'ok', {'sequence': 1}))
            with self.assertRaisesRegex(ValueError, 'original compressed hash differs'):
                next(stream)


if __name__ == '__main__':
    unittest.main()
