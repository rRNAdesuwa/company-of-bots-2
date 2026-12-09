import ast
import inspect
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch
from .trace_receipt_wait_20261026 import preserve_primary,receipt_wait_function
from . import collection_recovery_v20261026 as recovery


class Checks(unittest.TestCase):
    def test_primary_failure_not_masked(self):
        report={};primary=ValueError('original capture error')
        try:
            try:raise primary
            finally:
                with preserve_primary(report):raise TimeoutError('private UI trace receipt deadline')
        except ValueError as actual:self.assertIs(actual,primary)
        self.assertTrue(report['trace_stop_completion_unknown'])

    def test_standalone_stop_failure_remains_fatal(self):
        with self.assertRaises(TimeoutError):
            with preserve_primary({}):raise TimeoutError('deadline')

    def test_clone_changes_only_post_write_wait(self):
        from fresh_start_20261006_trial.learner.human_input_v68 import native_transport
        original=native_transport.set_private_ui_trace
        tree=ast.parse(inspect.getsource(original));node=tree.body[0]
        block=next(n for n in node.body if isinstance(n,ast.Try))
        block.body.insert(1,ast.parse('deadline=time.monotonic()+30').body[0])
        expected=compile(ast.fix_missing_locations(tree),'<expected>','exec').co_consts[0]
        actual=receipt_wait_function(original).__code__
        self.assertEqual(expected.co_code,actual.co_code)
        self.assertEqual(expected.co_consts,actual.co_consts)

    def test_only_exact_closed_owned_timeout_may_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            ep=Path(temp);session=dict(pid=999999,create_time=1)
            cleanup={k:True for k in ('private_native_gone','ports_released','loose_files_restored')}
            life=dict(session=session,cleanup=cleanup,executable=str(ep/'physical_instance/engine/Coh2Battle.exe'))
            (ep/'LIVE_AI_LIFECYCLE_V90.json').write_text(json.dumps(life))
            report=dict(session=session,cleanup=cleanup.copy(),failure='TimeoutError: private UI trace receipt deadline')
            with patch.object(recovery,'same_process',return_value=False):
                self.assertTrue(recovery.recovery_permission(report,ep)['allowed'])
                report['cleanup']['ports_released']=False
                self.assertFalse(recovery.recovery_permission(report,ep)['allowed'])
            report['cleanup']['ports_released']=True
            with patch.object(recovery,'same_process',return_value=True):
                self.assertFalse(recovery.recovery_permission(report,ep)['allowed'])

if __name__=='__main__':unittest.main()
