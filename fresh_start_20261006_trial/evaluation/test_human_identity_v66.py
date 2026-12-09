import copy
import unittest

from .human_identity_v66 import (WorldScope, IdentityLedger, provider_items,
                                 bind_singleton_own_roster, selection_transition, bind_selected_ui)
from .human_identity_v66 import ui_constructor_matches_kind


def scope(at=10, visible=True, own=(7,)):
    return WorldScope('test-episode', 1003, at, int(at), frozenset(own),
        frozenset([70, 71, 72, 73]), frozenset([9] if visible else []),
        frozenset([90] if visible else []), {k: (70, 71, 72, 73) for k in own},
        {9: (90,)} if visible else {}, 'a' * 64)


def provider(ids=('opaque:a',), selected=()):
    return {'complete': True, 'length': len(ids), 'route': 'unitDataProvider',
        'items': [{'provider_index': i, 'ui_object_identity_not_policy': x,
                   'constructor': '[class Squad]',
                   'fields': {'inSelection': x in selected, 'health': .5, 'size': 4}}
                  for i, x in enumerate(ids)]}


class IdentityTests(unittest.TestCase):
    def test_scopes_and_no_enemy_total_count_guess(self):
        s = scope()
        self.assertEqual(s.require_current('squad', 7), 'own')
        self.assertEqual(s.require_current('entity', 90), 'visible_foreign')
        self.assertEqual(s.remaining_models(7)['value'], 4)
        self.assertEqual(s.remaining_models(9)['meaning'], 'exact_visible_models_lower_bound')
        with self.assertRaises(ValueError): s.require_current('squad', 10)
        with self.assertRaises(ValueError): WorldScope.from_row({}, episode='e', observer=1003)

    def test_last_seen_preserves_observation_and_rejects_hidden_update(self):
        ledger = IdentityLedger(episode='test-episode', observer=1003)
        fact = {'domain': 'unit_health', 'field': 'health_fraction', 'subject': 'squad:9',
                'value': .5, 'knowledge': 'current', 'access': 'normal_selection', 'observed_at': 10}
        ledger.observe_world_fact(scope(), kind='squad', runtime_id=9, fact=fact)
        fact['value'] = 1  # caller mutation cannot rewrite the observation
        hidden = scope(15, visible=False)
        rows = ledger.last_seen(hidden)
        self.assertEqual(rows[0]['value'], .5)
        self.assertEqual(rows[0]['observed_at'], 10)
        self.assertEqual(rows[0]['knowledge'], 'last_seen')
        self.assertNotIn('death_proved', rows[0])
        with self.assertRaises(ValueError):
            ledger.observe_world_fact(hidden, kind='squad', runtime_id=9,
                fact={**fact, 'observed_at': 15})
        self.assertEqual(ledger.last_seen(scope(16)), [])

    def test_handles_do_not_become_features_or_survive_disappearance(self):
        ledger = IdentityLedger(episode='test-episode', observer=1003)
        first = ledger.update_ui(sequence=1, ui_identities=['native-pointer'])['native-pointer']
        self.assertEqual(first, 'ui_unit:1')
        self.assertEqual(ledger.update_ui(sequence=2, ui_identities=['native-pointer'])['native-pointer'], first)
        ledger.update_ui(sequence=3, ui_identities=[])
        self.assertNotEqual(ledger.update_ui(sequence=4, ui_identities=['native-pointer'])['native-pointer'], first)
        with self.assertRaises(ValueError): ledger.update_ui(sequence=4, ui_identities=[])

    def test_singleton_only_no_matching_by_identical_statistics(self):
        self.assertEqual(bind_singleton_own_roster(scope(), provider())['opaque:a']['runtime_id'], 7)
        self.assertEqual(bind_singleton_own_roster(scope(own=(7, 8)), provider()), {})
        self.assertEqual(bind_singleton_own_roster(scope(own=(7, 8)), provider(('opaque:a', 'opaque:b'))), {})
        malformed = provider(); malformed['complete'] = False
        with self.assertRaises(ValueError): bind_singleton_own_roster(scope(), malformed)
        duplicate = provider(('same', 'same'))
        with self.assertRaises(ValueError): provider_items(duplicate)

    def test_normal_selection_requires_actual_causal_readback(self):
        before = {'episode': 'test', 'pid': 3, 'sequence': 1, 'at': 1,
                  'provider': provider(('a', 'b'), ('a',))}
        after = {'episode': 'test', 'pid': 3, 'sequence': 2, 'at': 2,
                 'provider': provider(('a', 'b'), ('b',))}
        got = selection_transition(before, after, intended_ui_identity='b')
        self.assertEqual(got['ui_identity'], 'b')
        self.assertIsNone(got['world_identity'])
        unchanged = copy.deepcopy(after); unchanged['provider'] = before['provider']
        with self.assertRaises(ValueError): selection_transition(before, unchanged, intended_ui_identity='b')
        wrong_lifetime = copy.deepcopy(after); wrong_lifetime['pid'] = 4
        with self.assertRaises(ValueError): selection_transition(before, wrong_lifetime, intended_ui_identity='b')

    def test_real_selection_bridge_requires_stable_bracket(self):
        selected = [{'kind': 'squad', 'runtime_id': 7, 'relation': 'own'}]
        before, after = (scope(10), selected), (scope(11), selected)
        p = provider(('a', 'b'), ('b',))
        binding = bind_selected_ui(p, before=before, after=after, ui_at=10.5, before_at=10, after_at=11)
        self.assertEqual(binding['b']['runtime_id'], 7)
        with self.assertRaises(ValueError):
            bind_selected_ui(p, before=before, after=(scope(11), []), ui_at=10.5, before_at=10, after_at=11)
        with self.assertRaises(ValueError):
            bind_selected_ui(p, before=before, after=after, ui_at=12, before_at=10, after_at=11)

    def test_authored_strategic_point_subclass_binds_only_to_entity(self):
        selected=[dict(kind='entity',runtime_id=70,relation='own')]
        p=provider(('point',),('point',));p['route']='selectionDataProvider'
        p['items'][0]['constructor']='[class StrategicPoint]'
        binding=bind_selected_ui(p,before=(scope(10),selected),after=(scope(11),selected),
            ui_at=10.5,before_at=10,after_at=11)
        self.assertEqual(binding['point']['runtime_id'],70)
        self.assertEqual(binding['point']['kind'],'entity')
        squad=[dict(kind='squad',runtime_id=7,relation='own')]
        with self.assertRaisesRegex(ValueError,'selected type differs'):
            bind_selected_ui(p,before=(scope(10),squad),after=(scope(11),squad),
                ui_at=10.5,before_at=10,after_at=11)
        for constructor in ('[class SelectableItem]','[class UnknownEntitySubclass]','[class Squad]'):
            self.assertFalse(ui_constructor_matches_kind(constructor,'entity'))


if __name__ == '__main__':
    unittest.main()
