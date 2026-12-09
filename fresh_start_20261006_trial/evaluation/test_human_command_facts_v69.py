import copy
import unittest

from .human_command_facts_v69 import collect_command_facts, gated_issuable_values, verify_command_fact
from .human_identity_v66 import WorldScope


def scope():
    return WorldScope('episode', 1003, 1.0, 1, frozenset({50001}), frozenset(), frozenset(), frozenset(),
                      {50001: ()}, {}, 'callback-sha')


def item():
    return {'constructor': '[class Issuable]', 'ui_object_identity_not_policy': '123:456',
            'fields': {'type': 0, 'present': True, 'available': False, 'active': False, 'activeProgress': .66,
                       'activeSecondsVisible': False, 'activeSecondsRemaining': 41,
                       'recharging': False, 'rechargeProgress': .87, 'productionsVisible': False,
                       'productions': 3, 'productionProgress': .44, 'veterancyPreviewVisible': False,
                       'veterancyPreviewRank': 2, 'veterancyPreviewRankProgress': .11,
                       'munitionCost': 65, 'reasonUnavailable': 'Not enough Resources'},
            'properties': {'name': 'Demolition Charge', 'icon': 'demo', 'help': 'Plant an explosive charge.'},
            'hotkeys': {'issueHotkey': {'text': 'D', 'code': 68}}}


def frame():
    return {'schema': 'native_display_tree_semantic_v68_candidate', 'binding_cycle_complete': True,
            'normal_binder_called_once': True, 'actual_stage_attached': True, 'tree_complete': True,
            'nodes': [{'path': 'stage/0', 'visible_chain': True, 'gate_read_complete': True,
                       'ui_accessible': {'constructor': '[class CommandCard_Commands]', 'complete': True,
                          'providers': [{'route': 'selection.commandCardIssuables', 'complete': True,
                                         'length': 1, 'items': [{'provider_index': 0, 'item': item()}]}]}}]}


def collect(f):
    return collect_command_facts(f, observed_at=10, episode='episode', observer=1003, scope=scope())


class CommandFactsTest(unittest.TestCase):
    def test_closed_progress_gates_withhold_nonzero_values(self):
        facts, receipt = collect(frame())
        fields = {f['field'] for f in facts}
        self.assertFalse(fields & {'active_fraction', 'active_seconds_remaining', 'recharge_fraction',
                                  'production_count', 'production_fraction', 'preview_veterancy_rank', 'preview_veterancy_fraction'})
        self.assertEqual(len(receipt['withheld_fields']), 7)
        self.assertIn('cost.munition', fields)
        self.assertIn('reasonUnavailable', fields)

    def test_open_gates_emit_current_values(self):
        dto = item()
        for key in ('active', 'activeSecondsVisible', 'recharging', 'productionsVisible', 'veterancyPreviewVisible'):
            dto['fields'][key] = True
        values, withheld = gated_issuable_values(dto, 'selection.commandCardIssuables')
        indexed = {v['field']: v['value'] for v in values}
        self.assertEqual(indexed['active_seconds_remaining'], 41)
        self.assertEqual(indexed['recharge_fraction'], .87)
        self.assertEqual(indexed['production_count'], 3)
        self.assertFalse(withheld)

    def test_absent_slots_do_not_supply_fake_zero_costs(self):
        f = frame(); f['nodes'][0]['ui_accessible']['providers'][0]['items'][0]['item'] = {
            'constructor': '[class Issuable]', 'present': False, 'fields': {}}
        facts, _ = collect(f)
        self.assertEqual({r['field']:r['value'] for r in facts},
                         dict(slot_count=1,present_count=0,route_visible=True))
        self.assertFalse(any(r['field'].startswith('cost.') for r in facts))

    def test_empty_visible_route_is_observed_zero_and_summary_is_verifiable(self):
        f=frame();provider=f['nodes'][0]['ui_accessible']['providers'][0]
        provider.update(length=0,items=[])
        facts,receipt=collect(f)
        self.assertEqual({r['field']:r['value'] for r in facts},
                         dict(slot_count=0,present_count=0,route_visible=True))
        self.assertEqual(receipt['provider_census'][0]['present_rows'],0)
        for fact in facts:
            self.assertTrue(fact['subject'].endswith(':summary'))
            self.assertTrue(verify_command_fact(fact,f,observed_at=10,episode='episode',observer=1003,scope=scope()))
        bad=copy.deepcopy(facts[0]);bad['value']=1
        self.assertFalse(verify_command_fact(bad,f,observed_at=10,episode='episode',observer=1003,scope=scope()))

    def test_provider_closed_gate_cannot_manufacture_empty_menu(self):
        f=frame();f['nodes'][0]['ui_accessible']['providers'][0]['accessible']=False
        facts,_=collect(f)
        self.assertEqual(facts,[])

    def test_hidden_chain_suppresses_all_descendant_values(self):
        f = frame(); f['nodes'][0]['visible_chain'] = False
        facts, receipt = collect(f)
        self.assertEqual(facts, [])
        self.assertEqual(receipt['withheld_fields'][0]['reason'], 'display_chain_gate_closed_or_unread')

    def test_truncation_and_component_route_spoof_rejected(self):
        f = frame(); f['nodes'][0]['ui_accessible']['providers'][0]['length'] = 2
        with self.assertRaises(ValueError): collect(f)
        f = frame(); f['nodes'][0]['ui_accessible']['providers'][0]['route'] = 'enemy.abilities'
        with self.assertRaises(ValueError): collect(f)

    def test_scope_and_replayed_value_tamper_rejected(self):
        f = frame(); facts, _ = collect(f)
        with self.assertRaises(ValueError):
            collect_command_facts(f, observed_at=10, episode='another', observer=1003, scope=scope())
        target = next(v for v in facts if v['field'] == 'cost.munition')
        args = dict(observed_at=10, episode='episode', observer=1003, scope=scope())
        self.assertTrue(verify_command_fact(target, f, **args))
        target = copy.deepcopy(target); target['value'] = 60
        self.assertFalse(verify_command_fact(target, f, **args))

    def test_opaque_handles_and_internal_vk_not_features(self):
        facts, receipt = collect(frame())
        self.assertTrue(all('123:456' not in str(f) for f in facts))
        self.assertFalse(any(f['field'].endswith('.code') for f in facts))
        self.assertFalse(receipt['actor_identity_inferred'])
        self.assertFalse(receipt['all_actor_menu_coverage'])

    def test_map_gate_is_actual_displayflag_not_enemy_guess(self):
        f = frame(); f['nodes'] = [{'path': 'stage/map', 'visible_chain': True, 'gate_read_complete': True,
            'ui_map': {'constructor': '[class _MiniMapContent]', 'complete': True, 'display_flag': 1,
                'providers': [{'route': route, 'source_length': 0, 'items': [], 'excluded_by_actual_display_flags': 0}
                              for route in ('mapItemDataProvider', 'mapBlipDataProvider', 'mapIconOverlayDataProvider',
                                            'mapPathPreviewDataProvider', 'issuableFeedbackDataProvider')],
                'camera_perspective_world': [{'x': 1, 'y': 999, 'z': 2}] * 4}}]
        provider = f['nodes'][0]['ui_map']['providers'][0]
        provider.update(source_length=1, items=[{'provider_index': 0, 'constructor': '[class MapItem]',
            'fields': {'displayFlags': 2, 'x': 9999, 'z': 7777, 'icon': 'hidden'}}])
        with self.assertRaisesRegex(ValueError, 'displayFlags'): collect(f)
        provider['items'][0]['fields']['displayFlags'] = 3
        facts, _ = collect(f)
        self.assertTrue(any(v['value'] == 9999 for v in facts))
        self.assertFalse(any(v['value'] == 999 for v in facts))
        self.assertFalse(any('displayFlags' in v['field'] for v in facts))


if __name__ == '__main__':
    unittest.main()
