import copy
from types import SimpleNamespace
import unittest
from .human_world_units_v74 import collect_world_unit_facts, native_world_selection_targets


def frame():
    return dict(sequence=1,pid=1,filetime=116444737000000000,tree_complete=True,binding_cycle_complete=True,
        stage_width=2560,stage_height=1440,nodes=[dict(path='stage/decorator',visible_chain=True,gate_read_complete=True,
            ui_world_selectable=dict(schema='normal_world_selectable_v74',display_constructor='[class _SquadDecorator]',
                complete=True,available=True,source='DataBinder.instance.getData(displayed_control)',
                constructor='[class Squad]',ui_object_identity_not_policy='opaque:1',
                fields=dict(health=.5,healthVisible=True,size=3,rankProgress=.8,rankVisible=True),
                ordinary_mouse_selection_handler=True,author_click_method=1049,author_control_method=22322,
                bounds_stage=dict(x=500,y=400,width=60,height=20)))])


def collect(f):
    return collect_world_unit_facts(f,observed_at=100.,episode='e',observer=1003,
                                   scope=SimpleNamespace(episode='e',observer=1003))


class WorldTest(unittest.TestCase):
    def test_normal_display_fields_and_click_target_are_independent_of_actor_id(self):
        facts,receipt=collect(frame())
        self.assertEqual({f['field']:f['value'] for f in facts}['remaining_models'],3)
        self.assertEqual(len({f['subject'] for f in facts}),1)
        self.assertFalse(receipt['world_actor_identity_inferred'])
        target=native_world_selection_targets(frame())[0]
        self.assertEqual((target['x'],target['y']),(530,410))
        self.assertFalse(target['actor_id_inferred'])
        self.assertTrue(target['selection_ack_still_required'])

    def test_read_failure_is_explicit_and_mouse_handler_is_required(self):
        f=frame();f['nodes'][0]['ui_world_selectable'].update(available=False,complete=False,reason='getData_failed')
        facts,receipt=collect(f);self.assertEqual(facts,[])
        self.assertEqual(receipt['withheld'][0]['reason'],'getData_failed')
        f=frame();f['nodes'][0]['ui_world_selectable']['ordinary_mouse_selection_handler']=False
        self.assertEqual(native_world_selection_targets(f),[])
        self.assertGreater(len(collect(f)[0]),0)

    def test_hidden_decorator_and_outside_screen_cannot_be_clicked(self):
        f=frame();f['nodes'][0]['visible_chain']=False
        self.assertEqual(native_world_selection_targets(f),[])
        self.assertEqual(collect(f)[0],[])
        f=frame();f['nodes'][0]['ui_world_selectable']['bounds_stage']['x']=3000
        self.assertEqual(native_world_selection_targets(f),[])


if __name__=='__main__':
    unittest.main()
