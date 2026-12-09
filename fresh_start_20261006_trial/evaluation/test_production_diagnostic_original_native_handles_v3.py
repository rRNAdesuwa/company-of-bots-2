"""Root Windows creation-HANDLE tests using suspended Python, never a game."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from .production_diagnostic_original_native_handles_v3 import OriginalNativeHandles
TOOLCHAIN=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')
sys.path.insert(0,str(TOOLCHAIN/'src'))
from promoter_coh2 import native_process as native
from promoter_coh2.isolated_desktop import create_isolated_desktop

class OriginalHandleTests(unittest.TestCase):
    def setUp(self):
        self.owner=OriginalNativeHandles(Path(sys.executable),['-B','-c','pass'])
        self.addCleanup(lambda:self.owner.close() if self.owner.process is not None or self.owner.job is not None else None)
        self.desktop=create_isolated_desktop();self.addCleanup(self.desktop.close)
    def launch(self):
        return self.owner.private_launcher(native)(Path(sys.executable),['-B','-c','pass'],
                                                   desktop_name=self.desktop.startup_name)
    def test_creation_HANDLES_retained_and_job_assigned_before_resume(self):
        view=self.launch();proof=self.owner.authenticate()
        self.assertEqual(view.pid,proof['pid']);self.assertTrue(proof['OS_original_creation_HANDLE_verified'])
        self.assertTrue(proof['original_private_job_membership_verified'])
        self.assertIsNotNone(self.owner.thread)
        closed=self.owner.close();self.assertTrue(closed['all_original_HANDLES_closed'])
        self.assertTrue(closed['original_native_HANDLE_signalled']);self.assertTrue(closed['private_job_empty'])
    def test_original_module_globals_unchanged(self):
        original_create=native.launch_suspended.__globals__['_CreateProcessW']
        original_close=native.launch_suspended.__globals__['_CloseHandle']
        self.launch();self.assertIs(native.launch_suspended.__globals__['_CreateProcessW'],original_create)
        self.assertIs(native.launch_suspended.__globals__['_CloseHandle'],original_close)
    def test_wrong_arguments_refused_before_creation(self):
        with self.assertRaisesRegex(ValueError,'argv mismatch'):
            self.owner.private_launcher(native)(Path(sys.executable),['-B','-c','wrong'],desktop_name=self.desktop.startup_name)
        self.assertFalse(self.owner.admitted);self.assertIsNone(self.owner.process)
    def test_second_creation_is_forbidden(self):
        self.launch()
        with self.assertRaisesRegex(ValueError,'one native creation'):self.launch()
    def test_exception_after_CreateProcess_preserves_creation_HANDLES_for_cleanup(self):
        from . import production_diagnostic_owned_job_candidate_v3 as owned
        with patch.object(owned,'process_identity',side_effect=ValueError('fixture post-creation query failure')):
            with self.assertRaisesRegex(ValueError,'post-creation'):self.launch()
        self.assertIsNotNone(self.owner.process);self.assertIsNotNone(self.owner.thread)
        # Even unknown identity cannot escape original HANDLE termination/close.
        with self.assertRaisesRegex(ValueError,'cleanup failed'):self.owner.close()
        self.assertIsNone(self.owner.process);self.assertIsNone(self.owner.thread);self.assertIsNone(self.owner.job)
        self.assertTrue(self.owner.close_receipt['original_native_HANDLE_signalled'])
        original=dict(self.owner.close_receipt)
        with self.assertRaisesRegex(ValueError,'permanent original native closure failure'):self.owner.close()
        self.assertEqual(self.owner.close_receipt,original)
    def test_nonisolated_fallback_forbidden(self):
        # The retained launcher has a Popen path without desktop_name; the clone
        # must forbid it before any creation rather than claiming HANDLE capture.
        with self.assertRaisesRegex(ValueError,'isolated desktop'):
            self.owner.private_launcher(native)(Path(sys.executable),['-B','-c','pass'])
    def test_wait_parameter_rejects_INFINITE_negative_zero_nan_and_overbudget(self):
        self.launch()
        for value in (-.001,-1,0,float('inf'),float('nan'),31,True,'20'):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'finite cleanup wait'):
                self.owner.close(value)
        self.assertIsNotNone(self.owner.process);self.assertIsNone(self.owner.close_receipt)
        closed=self.owner.close(.5);self.assertTrue(closed['all_original_HANDLES_closed'])
    def test_successful_reclose_is_idempotent_without_mutable_receipt_alias(self):
        self.launch();first=self.owner.close();first['errors'].append('caller mutation')
        second=self.owner.close();self.assertEqual(second['errors'],[])
    def test_close_before_creation_is_terminal_and_future_launch_refused(self):
        first=self.owner.close()
        with self.assertRaisesRegex(ValueError,'closed owner'):self.launch()
        self.assertFalse(self.owner.admitted);self.assertIsNone(self.owner.process)
        self.assertEqual(self.owner.close(),first)

if __name__=='__main__':unittest.main()
