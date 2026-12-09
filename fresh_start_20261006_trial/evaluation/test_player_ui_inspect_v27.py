import unittest
from .player_ui_inspect_v27 import KEYS,inspection_plan

class NestedMenuContract(unittest.TestCase):
    def test_only_own_builder_menu_open_hover_close_no_simulation_shortcuts(self):
        plan=inspection_plan(dict(width=2560,height=1440),KEYS.read_bytes())
        self.assertEqual(len(plan),31)
        self.assertEqual({p['virtual_key'] for p in plan if p['virtual_key'] is not None},{0xbc,0x56,0x42,0x1b})
        self.assertEqual([p['label'] for p in plan if p['virtual_key'] is not None],
            ['OWN_builder_selection','production_buildings_open','production_buildings_close','field_defenses_open','field_defenses_close'])
        self.assertTrue(all(p['ordinary_UI_only'] for p in plan))
    def test_changed_nested_menu_binding_refused(self):
        with self.assertRaises(ValueError):
            inspection_plan(dict(width=2560,height=1440),KEYS.read_bytes().replace(b'combo="V"',b'combo="T"'))

if __name__=='__main__':unittest.main()
