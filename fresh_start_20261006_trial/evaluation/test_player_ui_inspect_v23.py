import unittest
from fresh_start_20261006_trial.evaluation.player_ui_inspect_v23 import KEYS,PHASES,inspection_spec


class OrdinaryInspectionTests(unittest.TestCase):
    def test_only_reviewed_selection_and_map_keys(self):
        definitions=KEYS.read_bytes()
        result=[inspection_spec(p,definitions,dict(width=2560,height=1440)) for p in PHASES]
        self.assertEqual([r['vk'] for r in result],[0x70,0xbe,0x2d])
        self.assertEqual(result[0]['mouse_move'],[2176,1152])
        with self.assertRaises(ValueError):inspection_spec('debug_reveal',definitions,dict(width=2560,height=1440))

    def test_changed_game_binding_is_rejected(self):
        definitions=KEYS.read_bytes().replace(b'combo="Period"',b'combo="X"')
        with self.assertRaises(ValueError):inspection_spec('own_infantry',definitions,dict(width=2560,height=1440))


if __name__=='__main__':unittest.main()
