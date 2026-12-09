import unittest

from .human_map_identity_v69 import map_roster_identity_links


def frame():
    return dict(sequence=1, pid=123, tree_complete=True, binding_cycle_complete=True, nodes=[
        dict(path='stage/roster', visible_chain=True, gate_read_complete=True, ui_roster=dict(complete=True,
            providers=[dict(route='unitDataProvider', complete=True, length=1, items=[dict(
                provider_index=0, constructor='[class Squad]', ui_object_identity_not_policy='iface:unit',
                fields={'size': 4, 'health': 1})])])),
        dict(path='stage/map', visible_chain=True, gate_read_complete=True, ui_map=dict(complete=True,
            display_flag=1, providers=[dict(route='mapItemDataProvider', source_length=1,
                excluded_by_actual_display_flags=0, items=[dict(constructor='[class MapItem]',
                    provider_index=0, fields=dict(x=12, z=34, displayFlags=3),
                    selectable_ui_identity=dict(available=True, map_item_connected=True, author_method=4688,
                        constructor='[class Squad]', ui_object_identity_not_policy='iface:unit'))])]))])


class MapIdentityTest(unittest.TestCase):
    def test_same_dto_join_has_no_guessed_world_actor(self):
        links, receipt = map_roster_identity_links(frame())
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]['map_position'], [12, 34])
        self.assertIsNone(links[0]['runtime_actor_id'])
        self.assertFalse(receipt['positional_matching_used'])

    def test_identical_positions_do_not_match_different_handles(self):
        f = frame(); f['nodes'][1]['ui_map']['providers'][0]['items'][0]['selectable_ui_identity']['ui_object_identity_not_policy'] = 'iface:different'
        links, receipt = map_roster_identity_links(f)
        self.assertEqual(links, [])
        self.assertEqual(receipt['unbound'][0]['reason'], 'selectable_not_in_current_roster')

    def test_closed_display_and_disconnected_getitem_rejected(self):
        f = frame(); f['nodes'][1]['ui_map']['providers'][0]['items'][0]['fields']['displayFlags'] = 2
        with self.assertRaisesRegex(ValueError, 'not displayed'):
            map_roster_identity_links(f)
        f = frame(); f['nodes'][1]['ui_map']['providers'][0]['items'][0]['selectable_ui_identity']['map_item_connected'] = False
        with self.assertRaisesRegex(ValueError, 'authored route'):
            map_roster_identity_links(f)

    def test_class_alias_cannot_forge_join(self):
        f = frame(); f['nodes'][1]['ui_map']['providers'][0]['items'][0]['selectable_ui_identity']['constructor'] = '[class Entity]'
        with self.assertRaisesRegex(ValueError, 'class mismatch'):
            map_roster_identity_links(f)


if __name__ == '__main__':
    unittest.main()
