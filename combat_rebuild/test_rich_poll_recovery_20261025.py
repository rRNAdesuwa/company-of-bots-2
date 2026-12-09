import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from .rich_poll_recovery_20261025 import install,timeout_detail,PREFIX,ACK_TIMEOUT

def error(**changes):
    value=dict(sequence=12,world_ticks=100,last_game_state=0,last_event='state_sample',visibility_query_error=ACK_TIMEOUT)
    value.update(changes)
    return ValueError(PREFIX+json.dumps(value))

class Checks(unittest.TestCase):
    def call(self, failures, *, row=None, terminal=False):
        sampler=NS(last_completed_state_row=None);calls=[]
        def original(timeout):
            calls.append(timeout)
            if failures:raise failures.pop(0)
            sampler.last_completed_state_row=row
            return NS(terminal=terminal)
        with tempfile.TemporaryDirectory() as directory:
            b=dict(poll=original,sampler=sampler,output=Path(directory));install(b)
            try:return b['poll'](.25),calls
            finally:self.assertLessEqual(len(calls),2)
    def test_fresh_complete_read_only(self):
        _,calls=self.call([error()],row=dict(seq=13,world_ticks=101,sample_completed_world_ticks=102))
        self.assertEqual(len(calls),2)
    def test_second_timeout_is_fatal(self):
        with self.assertRaises(ValueError):self.call([error(),error()])
    def test_missing_stale_and_regressed_rows_fatal(self):
        for row in [None,dict(seq=12,world_ticks=101,sample_completed_world_ticks=102),
                    dict(seq=13,world_ticks=99,sample_completed_world_ticks=102)]:
            with self.subTest(row=row),self.assertRaises(ValueError):self.call([error()],row=row)
    def test_natural_terminal_propagates(self):
        result,calls=self.call([error()],terminal=True);self.assertTrue(result.terminal)
    def test_owner_integrity_and_other_errors_not_recovered(self):
        for e in [ValueError('owner differs'),error(observer_error='bad owner'),error(visibility_query_error='FOW mismatch'),
                  error(last_game_state=1),RuntimeError(PREFIX+'bad')]:
            self.assertIsNone(timeout_detail(e))
            with self.subTest(error=e),self.assertRaises(type(e)):self.call([e])

if __name__=='__main__':unittest.main()
