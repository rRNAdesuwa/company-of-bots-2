import copy
from types import SimpleNamespace
import unittest
from .human_map_units_v71 import collect_map_unit_facts, verify_map_unit_fact
from .human_accessible_exact_tokens_v66 import compile_exact_facts


def sample():
    return dict(sequence=4, pid=123, filetime=116444737000000000,
        binding_cycle_complete=True, tree_complete=True, nodes=[dict(path='stage/map',
        visible_chain=True, gate_read_complete=True, ui_map=dict(complete=True,
            constructor='[class _MiniMapContent]', display_flag=1, providers=[dict(
                route='mapItemDataProvider', source_length=1, excluded_by_actual_display_flags=0,
                items=[dict(provider_index=0, constructor='[class MapItem]',
                    fields=dict(x=5.5, z=8.25, displayFlags=1, icon='enemy_icon', color=0xff0000),
                    selectable_ui_identity=dict(available=True, map_item_connected=True, author_method=4688,
                        normal_access_route='MapContent.getTooltipSelectableItem', constructor='[class Squad]',
                        ui_object_identity_not_policy='iface:unjoined_enemy', fields=dict(
                            health=.75, healthVisible=True, size=5, rank=1, rankVisible=True,
                            rankProgress=.35, weaponIcon='weapon', retreating=True,
                            driverHealth=.2, hasDriver=False)))])]))])


def collect(frame):
    return collect_map_unit_facts(frame, observed_at=100., episode='episode', observer=1003,
                                 scope=SimpleNamespace(episode='episode', observer=1003))


class MapDtoTest(unittest.TestCase):
    def test_unjoined_enemy_preserves_count_health_equipment_position_without_actor_id(self):
        facts, receipt = collect(sample()); by_field = {f['field']: f for f in facts}
        self.assertEqual(by_field['remaining_models']['value'], 5)
        self.assertEqual(by_field['health_fraction']['value'], .75)
        self.assertEqual(by_field['weapon_icon']['value'], 'weapon')
        self.assertEqual(by_field['map_position_x']['value'], 5.5)
        self.assertEqual(len({f['subject'] for f in facts}), 1)
        self.assertFalse(receipt['world_actor_identity_inferred'])
        self.assertNotIn('progress_fraction', by_field)
        self.assertNotIn('driver.health_fraction', by_field)
        self.assertTrue(all('iface:' not in str(f['value']) for f in facts))
        admitted = [{k:v for k,v in f.items() if k not in ('observed_at','evidence')} | {'age_seconds': .1} for f in facts]
        domains, encoded = compile_exact_facts(admitted)
        self.assertEqual(len(encoded['global_subject_bindings']), 1)

    def test_display_hidden_disconnected_and_missing_health_gate(self):
        frame = sample(); frame['nodes'][0]['visible_chain'] = False
        self.assertEqual(collect(frame)[0], [])
        frame = sample(); row = frame['nodes'][0]['ui_map']['providers'][0]['items'][0]
        row['selectable_ui_identity']['map_item_connected'] = False
        with self.assertRaisesRegex(ValueError, 'hover source'):
            collect(frame)
        frame = sample(); row = frame['nodes'][0]['ui_map']['providers'][0]['items'][0]
        row['selectable_ui_identity']['fields']['healthVisible'] = False
        self.assertNotIn('health_fraction', {f['field'] for f in collect(frame)[0]})

    def test_temporary_getitem_address_reuse_does_not_merge_different_markers(self):
        frame = sample(); frame['nodes'].append(copy.deepcopy(frame['nodes'][0]))
        frame['nodes'][1]['path'] = 'stage/tactical'
        self.assertEqual(collect(frame)[1]['objects'], 2)
        frame['nodes'][1]['ui_map']['providers'][0]['items'][0]['selectable_ui_identity']['fields']['health'] = .5
        facts, receipt = collect(frame)
        self.assertEqual({f['value'] for f in facts if f['field'] == 'health_fraction'}, {.5, .75})
        self.assertEqual(len({f['subject'] for f in facts}), 2)
        self.assertTrue(receipt['temporary_getitem_handles_not_deduplicated_or_persisted'])

    def test_disappearance_has_no_current_fact_or_inferred_death(self):
        frame = sample(); frame['nodes'][0]['ui_map']['providers'][0].update(
            source_length=1, items=[], excluded_by_actual_display_flags=1)
        self.assertEqual(collect(frame)[0], [])
        self.assertTrue(collect(frame)[1]['disappearance_is_not_death'])

    def test_verifier_detects_changed_dto_and_provider_slot_reuse_has_new_subject(self):
        frame = sample(); fact = collect(frame)[0][0]
        self.assertTrue(verify_map_unit_fact(fact, frame, observed_at=100., episode='episode', observer=1003,
                                          scope=SimpleNamespace(episode='episode', observer=1003)))
        frame['sequence'] += 1
        self.assertNotEqual(fact['subject'], collect(frame)[0][0]['subject'])
        self.assertFalse(verify_map_unit_fact(fact, frame, observed_at=100., episode='episode', observer=1003,
                                          scope=SimpleNamespace(episode='episode', observer=1003)))


if __name__ == '__main__':
    unittest.main()
