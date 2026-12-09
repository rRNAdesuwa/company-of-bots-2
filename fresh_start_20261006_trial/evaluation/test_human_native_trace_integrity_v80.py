"""Closed temporary raw streams and process doubles; never a native launch."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import psutil
from . import human_native_trace_integrity_v80 as integrity


class ClosedTraceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='closed_native_trace_')
        self.root = Path(self.temp.name); self.output = self.root/'waves/wave_000001/lane_00'
        self.logs = self.output/'native_logs'; self.logs.mkdir(parents=True)
        self.exe = self.output/'physical_instance/engine/Coh2Battle.exe'
        self.exe.parent.mkdir(parents=True); self.exe.write_bytes(b'synthetic no native code')
        self.pid = 4242; self.ctime = 100.
        self.cleanup = dict(private_native_gone=True,ports_released=True,loose_files_restored=True)
        self.frames = [dict(schema='native_display_tree_semantic_v74_candidate',pid=self.pid,
            sequence=i,filetime=116444736000000000+i,nodes=[],tree_complete=False) for i in (1,2)]
        self.trace = self.logs/f'coh2_player_render_semantic_{self.pid}.jsonl'
        self.trace.write_bytes(b''.join(json.dumps(f).encode()+b'\n' for f in self.frames))
        self.status = dict(schema='reliable_native_trace_io_v80',pid=self.pid,poisoned=False,
            **{key:0 for key in integrity.COUNTERS})
        self.status.update(attempted_records=2,committed_records=2,last_attempted_sequence=2,
            last_committed_sequence=2,committed_bytes=self.trace.stat().st_size)
        self.status_path = self.logs/'TRACE_IO_STATUS_V80.json'; self.save_status()
        self.semantic_path = self.logs/'RENDER_SEMANTIC_STATUS_V74.json'
        self.semantic_path.write_text(json.dumps(dict(schema='native_semantic_display_observer_v74',
            stopped=True,snapshots=2,exceptions=0)))
        self.root_patch = patch.object(integrity,'PRIVATE_ROOT',self.root); self.root_patch.start()
        self.process_patch = patch.object(integrity.psutil,'Process',side_effect=psutil.NoSuchProcess(self.pid))
        self.process_patch.start()

    def tearDown(self):
        self.process_patch.stop(); self.root_patch.stop(); self.temp.cleanup()

    def save_status(self):
        self.status_path.write_text(json.dumps(self.status))

    def verify(self, **kwargs):
        options = dict(pid=self.pid,create_time=self.ctime,executable=self.exe,cleanup=self.cleanup,
            native_candidate_status=integrity.V80_STATUS,formal=True)
        options.update(kwargs)
        return integrity.verify_closed_native_trace(self.output,**options)

    def test_complete_raw_stream_does_not_require_active_terminal_ui(self):
        receipt = self.verify()
        self.assertTrue(receipt['verified']); self.assertEqual(receipt['records'],2)
        self.assertEqual(receipt['bytes'],self.trace.stat().st_size)
        self.assertTrue(receipt['terminal_frames_not_admitted_as_active_input'])

    def test_recovered_io_errors_are_counted_but_not_fabricated_loss(self):
        self.status.update(open_failures=1,short_writes=2,retries=1,last_error=32); self.save_status()
        receipt = self.verify()
        self.assertEqual(receipt['io_status']['short_writes'],2)
        self.assertTrue(receipt['verified'])

    def test_incomplete_final_line_rejected(self):
        self.trace.write_bytes(self.trace.read_bytes()[:-1])
        self.status['committed_bytes'] -= 1; self.save_status()
        with self.assertRaisesRegex(ValueError,'incomplete final'): self.verify()

    def test_wrong_status_pid_rejected(self):
        self.status['pid'] += 1; self.save_status()
        with self.assertRaisesRegex(ValueError,'PID/schema'): self.verify()

    def test_wrong_frame_pid_rejected(self):
        self.frames[1]['pid'] += 1
        self.trace.write_bytes(b''.join(json.dumps(f).encode()+b'\n' for f in self.frames))
        with self.assertRaisesRegex(ValueError,'frame PID'): self.verify()

    def test_any_failure_marker_prevents_qualification(self):
        (self.logs/'TRACE_IO_FAILURE_V80.json').write_text(json.dumps(dict(pid=self.pid,poisoned=True)))
        with self.assertRaisesRegex(ValueError,'failure marker'): self.verify()

    def test_committed_bytes_mismatch_rejected(self):
        self.status['committed_bytes'] += 1; self.save_status()
        with self.assertRaisesRegex(ValueError,'byte count'): self.verify()

    def test_missing_or_repeated_sequence_rejected(self):
        for sequence in (1,3):
            with self.subTest(sequence=sequence):
                self.frames[1]['sequence'] = sequence
                self.trace.write_bytes(b''.join(json.dumps(f).encode()+b'\n' for f in self.frames))
                with self.assertRaisesRegex(ValueError,'sequence missing/repeated'): self.verify()

    def test_committed_record_count_mismatch_rejected(self):
        self.trace.write_bytes(json.dumps(self.frames[0]).encode()+b'\n')
        with self.assertRaisesRegex(ValueError,'record count'): self.verify()

    def test_poisoned_or_terminal_failure_rejected(self):
        for key,value in (('poisoned',True),('terminal_failures',1)):
            with self.subTest(key=key):
                self.status.update(poisoned=False,terminal_failures=0)
                self.status[key] = value; self.save_status()
                with self.assertRaisesRegex(ValueError,'poisoned/failure'): self.verify()

    def test_attempted_but_uncommitted_record_rejected(self):
        self.status['attempted_records'] = 3; self.save_status()
        with self.assertRaisesRegex(ValueError,'record/sequence counts'): self.verify()

    def test_native_process_must_have_exited(self):
        with patch.object(integrity.psutil,'Process',return_value=SimpleNamespace(create_time=lambda:self.ctime)):
            with self.assertRaisesRegex(ValueError,'still alive'): self.verify()

    def test_pid_reuse_does_not_claim_other_process(self):
        with patch.object(integrity.psutil,'Process',return_value=SimpleNamespace(create_time=lambda:self.ctime+100)):
            self.assertTrue(self.verify()['native_lifetime_ended'])

    def test_exact_private_executable_and_cleanup_required(self):
        with self.assertRaisesRegex(ValueError,'exact worker'):
            self.verify(executable=self.root/'other/physical_instance/engine/Coh2Battle.exe')
        with self.assertRaisesRegex(ValueError,'cleanup'):
            self.verify(cleanup=dict(self.cleanup,ports_released=False))

    def test_legacy_is_explicitly_unsupported_and_never_formal(self):
        self.status_path.unlink()
        for native_status in integrity.LEGACY_STATUSES:
            with self.subTest(native_status=native_status):
                receipt = self.verify(native_candidate_status=native_status,formal=False)
                self.assertFalse(receipt['verified']); self.assertFalse(receipt['formal_eligible'])
                self.assertEqual(receipt['status'],'legacy_integrity_status_unsupported')
                with self.assertRaisesRegex(ValueError,'formal worker requires V80'):
                    self.verify(native_candidate_status=native_status)

    def test_stop_status_is_required_and_bound_to_committed_count(self):
        self.semantic_path.write_text(json.dumps(dict(schema='native_semantic_display_observer_v74',stopped=False,snapshots=2)))
        with self.assertRaisesRegex(ValueError,'did not stop'): self.verify()


if __name__ == '__main__':
    unittest.main()
