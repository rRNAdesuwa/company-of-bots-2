import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .frame_wait_v20261025 import frame


class Checks(unittest.TestCase):
    def run_wait(self, *, good=True, sequence=2, wall=20, predicate=None, schema=None, error=None):
        now=[0.]; polls=[]
        value=dict(schema=schema or 'native_display_tree_semantic_v88_candidate',sequence=sequence,
                   filetime=116444736000000000+int(wall*10000000),tree_complete=good,
                   binding_cycle_complete=True,ui_live_players_v88=dict(complete=True,replay=False,is_in_game=True))
        with tempfile.TemporaryDirectory() as d:
            obj=SimpleNamespace(output=Path(d),control_frames=[],read_frames=lambda:None)
            def sample(label):
                polls.append(label);now[0]+=21
                if error:raise error
                obj.control_frames.append(value)
            obj.sample=sample
            with patch('combat_rebuild.frame_wait_v20261025.time.monotonic',side_effect=lambda:now[0]), \
                 patch('combat_rebuild.frame_wait_v20261025.time.sleep',side_effect=lambda n:now.__setitem__(0,now[0]+n)):
                try:return frame(obj,after_wall=10,after_sequence=1,predicate=predicate)
                finally:self.assertEqual(len(polls),1)

    def test_buffer_after_slow_callback_is_examined(self):
        self.assertEqual(self.run_wait()['sequence'],2)

    def test_stale_incomplete_and_predicate_rejected_stay_rejected(self):
        for kwargs in [dict(good=False),dict(sequence=1),dict(wall=9),dict(predicate=lambda f:False)]:
            with self.subTest(kwargs=kwargs),self.assertRaises(TimeoutError):self.run_wait(**kwargs)

    def test_schema_error_propagates(self):
        with self.assertRaises(ValueError):self.run_wait(schema='wrong')

    def test_callback_integrity_error_propagates(self):
        with self.assertRaisesRegex(ValueError,'owner'):self.run_wait(error=ValueError('owner differs'))


if __name__=='__main__':unittest.main()
