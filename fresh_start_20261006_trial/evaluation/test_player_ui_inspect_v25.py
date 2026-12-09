import unittest
from .player_ui_inspect_v25 import KEYS,inspection_plan


class PrivateInspectionContract(unittest.TestCase):
    def test_full_plan_uses_only_normal_selection_keys_and_known_HUD_anchors(self):
        plan=inspection_plan(dict(width=2560,height=1440),KEYS.read_bytes())
        self.assertEqual(len(plan),147)
        self.assertEqual(len({v['label'] for v in plan}),147)
        self.assertEqual({v['virtual_key'] for v in plan if v['virtual_key'] is not None},
                         {0x70,0x71,0x72,0x73,0x74,0xbc,0xbe,0xbf,0x2d})
        for v in plan:
            self.assertTrue(v['ordinary_UI_only'])
            self.assertTrue(0<=v['mouse_move'][0]<2560 and 0<=v['mouse_move'][1]<1440)
        labels={v['label'] for v in plan}
        self.assertIn('select_production_building0_lower_portrait_progress_area',labels)
        self.assertFalse(any(v.endswith('_experience') or v.endswith('_rank') for v in labels))

    def test_changed_keymap_and_unverified_resolution_are_refused(self):
        definitions=KEYS.read_bytes()
        with self.assertRaises(ValueError):
            inspection_plan(dict(width=1920,height=1080),definitions)
        with self.assertRaises(ValueError):
            inspection_plan(dict(width=2560,height=1440),definitions.replace(b'combo="Period"',b'combo="A"'))


if __name__=='__main__':unittest.main()
