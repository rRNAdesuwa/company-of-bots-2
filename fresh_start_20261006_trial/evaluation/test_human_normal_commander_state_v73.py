import json
from pathlib import Path
import tempfile
import unittest
from .human_normal_commander_state_v73 import normal_commander_state


EMPTY = '''[100] owned commander request queued=1 player_id=1003
[100] owned commander slot=0 empty
[100] owned commander slot=1 empty
[100] owned commander slot=2 empty
[100] owned commander rejected: target not unique in actual three-slot roster matches=0
'''


class CommanderStateTest(unittest.TestCase):
    def read(self, text, pid=10):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); log=base/'coh2_frame_bridge_10.log'; front=base/'frontend.json'
            log.write_text(text); front.write_text(json.dumps(dict(pid=pid,inventory_managers=[])))
            return normal_commander_state(bridge_log=log,frontend_snapshot=front,observer=1003,pid=10,
                                          legacy_failure='5575 activation failed')

    def test_standard_empty_mode_keeps_failed_unlock_failed(self):
        state=self.read(EMPTY)
        self.assertEqual(state['mode'],'standard_without_commander')
        self.assertFalse(state['fixed_5575_required'])
        self.assertFalse(state['previous_failure_reclassified_as_success'])
        self.assertFalse(state['selected_commander_activation_proved'])

    def test_partial_or_later_nonempty_roster_never_falls_back_to_old_empty(self):
        with self.assertRaisesRegex(ValueError,'fully empty'):
            self.read(EMPTY+'[101] owned commander request queued=1 player_id=1003\n[101] owned commander slot=0 empty\n')
        with self.assertRaisesRegex(ValueError,'fully empty'):
            self.read(EMPTY+'[101] owned commander normal command submitted player_id=1003 opcode=99\n')

    def test_different_native_lifetime_or_player_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'PID differs'):
            self.read(EMPTY,pid=11)
        with self.assertRaisesRegex(ValueError,'no observed own'):
            self.read(EMPTY.replace('player_id=1003','player_id=1004'))


if __name__=='__main__':
    unittest.main()
