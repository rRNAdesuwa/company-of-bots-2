"""Focused safety/coverage regression tests; no native launch or optimizer."""
import copy
import unittest

from .human_accessible_domains_v66 import (
    CausalFactMemory, FIELD_SPECS, candidates_from_view, project_candidates,
    registry, validate_candidate,
)
from .human_accessible_input_v65 import REQUIRED_DOMAINS, admit


def candidate(domain='unit_health', subject='squad:7', field='health_fraction', value=.75,
              relation='own', source_path=None):
    return dict(domain=domain, subject=subject, field=field, value=value, relation=relation,
                source_path=source_path or ['own_ui_status', 0, 'ui_health_fraction'])


def resolver(row, context):
    # Synthetic independent binding fixture. Native production must replace
    # this with its retained source/identity/visibility evidence verifier.
    if 'coverage_domain' in row:
        return row['census']['evidence'] == 'closed_fixture_census'
    return dict(access='on_screen', knowledge='unknown' if row['value'] is None else 'current',
                observed_at=context['decision_time'], evidence='independent_fixture', value=row['value'])


def project(rows, **kwargs):
    return project_candidates(rows, episode='episode-a', observer=1003,
                              decision_time=20., resolve_evidence=resolver, **kwargs)


class DomainProjectionTests(unittest.TestCase):
    def test_scope_has_all_domains_without_claiming_native_permission(self):
        self.assertEqual(set(REQUIRED_DOMAINS), {s['domain'] for s in registry()})
        self.assertGreater(len(FIELD_SPECS), 150)
        snapshot, report = project([candidate()])
        self.assertEqual(snapshot['facts'][0]['value'], .75)
        self.assertFalse(report['formal_training_allowed'])
        self.assertTrue(all(c['status'] == 'incomplete' for c in snapshot['coverage'].values()))
        self.assertEqual(report['truncated_facts'], 0)

    def test_bound_resources_members_and_points_are_preserved(self):
        view = dict(schema='causal_player_view_v23',
                    own_ui_status=[dict(id=7, blueprint='combat_engineer_squad', ui_health_fraction=.625,
                                        veterancy_rank=1, moving=True, position=[3., 0., 8.])],
                    visible_ui_status=[dict(id=21, blueprint='grenadier_squad', ui_health_fraction=.4)],
                    own_squads=[dict(id=7, member_count=3)],
                    own_hud=dict(resources=dict(manpower=239, munition=47, fuel=31),
                                 income_rates=dict(manpower=280, munition=26, fuel=16),
                                 population=dict(used=18, cap=100), game_time=20),
                    public_map_points=[dict(key='map_point:3', kind='victory', position=[36., 65.],
                                            current_team_id=1, own_supply_available=True,
                                            capture_progress_visible=True, capture_progress=-.5)])
        rows = candidates_from_view(view)
        snapshot, report = project(rows)
        fields = {(f['domain'], f['subject'], f['field']): f['value'] for f in snapshot['facts']}
        self.assertEqual(fields['unit_members', 'squad:7', 'remaining_models'], 3)
        self.assertEqual(fields['unit_health', 'squad:21', 'health_fraction'], .4)
        self.assertEqual(fields['economy_population', 'own_hud', 'manpower'], 239)
        self.assertEqual(fields['objectives_supply', 'map_point:3', 'capture_progress'], -.5)
        self.assertEqual(report['admitted_count'], len(rows))
        # The adapter accepts the existing display projection, never silently
        # truncates a raw engine float into an apparently authored HUD number.
        view['own_hud']['resources']['manpower'] = 239.75
        with self.assertRaisesRegex(ValueError, 'displayed integer'):
            candidates_from_view(view)

    def test_no_unverified_getter_or_foreign_queue_admission(self):
        snapshot, report = project_candidates([candidate()], episode='e', observer=1,
                                              decision_time=1., resolve_evidence=lambda r, c: None)
        self.assertEqual(snapshot['facts'], [])
        self.assertEqual(report['rejected'][0]['reason'], 'independent_native_UI_evidence_missing')
        with self.assertRaisesRegex(ValueError, 'relation'):
            validate_candidate(candidate('production_reinforcement', field='queue_size', value=1,
                                         relation='visible_foreign'))
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            validate_candidate(candidate(field='hidden_absolute_hp', value=80.))
        bad = candidate(value=[1, 2, 3])
        with self.assertRaisesRegex(ValueError, 'scalar'):
            validate_candidate(bad)

    def test_grants_cannot_change_value_clock_or_precision(self):
        for patch, message in ((dict(value=.2), 'value differs'),
                               (dict(observed_at=21.), 'future'),
                               (dict(observed_at=19.), 'stale'),
                               (dict(access='public_static', knowledge='public_static'), 'access route')):
            def bad_resolver(r, c):
                return resolver(r, c) | patch
            with self.assertRaisesRegex(ValueError, message):
                project_candidates([candidate()], episode='e', observer=1, decision_time=20.,
                                   resolve_evidence=bad_resolver)
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            project([candidate(), candidate(value=.4)])
        with self.assertRaisesRegex(ValueError, 'nonnegative integer'):
            validate_candidate(candidate('unit_members', field='remaining_models', value=-1))

    def test_dynamic_menu_values_need_exact_subject_and_source_evidence(self):
        rows = [candidate('production_reinforcement', 'entity:2/product:conscript', 'manpower_cost', 240,
                          source_path=['display', 'selection', 'conscript', 'cost', 'manpower']),
                candidate('abilities_upgrades', 'squad:7/ability:mine', 'displayed_cooldown_seconds', 9.5,
                          source_path=['display', 'selection', 'mine', 'cooldown_text'])]
        proofs = {tuple(r['source_path']): copy.deepcopy(r) for r in rows}

        def strict(r, ctx):
            if proofs.get(tuple(r['source_path'])) != r:
                return None
            return resolver(r, ctx) | dict(access='normal_hover')
        snapshot, _ = project_candidates(rows, episode='e', observer=1, decision_time=20., resolve_evidence=strict)
        self.assertEqual(len(snapshot['facts']), 2)
        rows[0]['subject'] = 'entity:99/product:conscript'
        snapshot, report = project_candidates(rows, episode='e', observer=1, decision_time=20., resolve_evidence=strict)
        self.assertEqual(len(snapshot['facts']), 1)
        self.assertEqual(report['rejected'][0]['subject'], 'entity:99/product:conscript')

    def test_census_checks_specific_fields_not_nonempty_domain(self):
        census = {'unit_health': dict(required=[dict(subject='squad:7', field='health_fraction'),
                                               dict(subject='squad:21', field='health_fraction')],
                                      surface_inventory_closed=True, evidence='closed_fixture_census')}
        snapshot, _ = project([candidate()], coverage_census=census)
        self.assertEqual(snapshot['coverage']['unit_health']['status'], 'incomplete')
        self.assertEqual(snapshot['coverage']['unit_health']['missing_fields'], ['squad:21/health_fraction'])
        snapshot, _ = project([candidate(), candidate(subject='squad:21')], coverage_census=census)
        self.assertEqual(snapshot['coverage']['unit_health']['status'], 'verified')
        facts, receipt = admit(snapshot, episode='episode-a', observer=1003, decision_time=20.,
                               verify_evidence=lambda row, source: True)
        self.assertEqual(len(facts), 2)
        self.assertFalse(receipt['input_complete'])

    def test_history_retains_observed_values_and_never_resolves_hidden_state(self):
        memory = CausalFactMemory('episode-a', 1003)
        snapshot, _ = project([candidate()])
        self.assertEqual(memory.update(snapshot, decision_time=20., currently_observed_subjects=['squad:7']), [])
        empty = dict(snapshot, facts=[])
        past = memory.update(empty, decision_time=21., currently_observed_subjects=[])
        self.assertEqual(past[0]['value'], .75)
        self.assertEqual(past[0]['knowledge'], 'last_seen')
        self.assertEqual(past[0]['observed_at'], 20.)
        self.assertNotIn('dead', past[0])
        # A subject visible again replaces its old field set even when health
        # cannot be read, avoiding stale optional values next to current facts.
        self.assertEqual(memory.update(empty, decision_time=22., currently_observed_subjects=['squad:7']), [])
        self.assertEqual(memory.update(empty, decision_time=23., currently_observed_subjects=[]), [])
        with self.assertRaisesRegex(ValueError, 'identity'):
            memory.update(dict(empty, episode='other'), decision_time=24., currently_observed_subjects=[])


if __name__ == '__main__':
    unittest.main()
