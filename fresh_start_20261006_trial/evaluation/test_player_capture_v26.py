"""Failure provenance and private-output containment, without launching games."""
import queue
import threading
import time
import unittest


class CaptureFailureProvenance(unittest.TestCase):
    def test_primary_writer_error_survives_secondary_queue_and_cleanup_errors(self):
        from .player_render_history_v26 import RenderHistory
        instance = object.__new__(RenderHistory)
        instance.error = None
        instance.error_lock = threading.Lock()
        instance.failure_events = []
        instance.writer_phase = 'archive_data_write_and_flush'
        instance.writer_phase_started = time.monotonic()
        instance.writer_sequence = 123
        instance.work = queue.Queue()
        primary = OSError('injected archive failure')
        instance._record_error(primary)
        instance._record_error(queue.Full())
        instance._record_error(ValueError('injected cleanup timeout'))
        self.assertIs(instance.error, primary)
        self.assertEqual(len(instance.failure_events), 3)
        self.assertEqual(instance.failure_events[0]['writer_sequence'], 123)
        self.assertEqual(instance.failure_events[0]['message'], 'injected archive failure')
        with self.assertRaisesRegex(ValueError, 'injected archive failure'):
            instance.check()

    def test_new_private_backend_and_runner_share_same_scoped_output(self):
        from pathlib import Path
        from .trial_backend_player_capture_v26 import make_backend
        root = Path(__file__).resolve().parents[1]
        # Exact namespace mismatch must fail before staging any files or
        # launching a process, even with a valid diagnostic identifier.
        with self.assertRaisesRegex(ValueError, 'exact private diagnostic output'):
            make_backend(0, root / 'other_project', diagnostic_id='player_view_v23_'+'0'*32)
        self.assertFalse((root / 'other_project').exists())
        with self.assertRaisesRegex(ValueError, 'previous instance forbidden'):
            make_backend(0, root, diagnostic_id='player_view_v23_'+'0'*32, previous_instance=True)


if __name__ == '__main__':
    unittest.main()
