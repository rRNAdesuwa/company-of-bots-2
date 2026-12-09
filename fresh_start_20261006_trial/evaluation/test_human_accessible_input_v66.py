"""Counterexample regression and admission front-door QA, not native proof."""
import copy
import json
import unittest
import numpy as np
from . import human_accessible_input_v66 as candidate


class ExactFrontDoorTests(unittest.TestCase):
    def snapshot(self, value):
        return dict(schema=candidate.SCHEMA, episode='offline_contract', observer=1,
            facts=[dict(domain='unit_health', subject='own_fixture', field='health_fraction',
                value=value, unit=None, precision='display_fraction', access='normal_selection',
                knowledge='current', observed_at=10., evidence='synthetic_test_only')],
            coverage={name: dict(status='incomplete', missing_fields=['native_binding'], evidence=None)
                      for name in candidate.REQUIRED_DOMAINS})

    def prepare(self, snapshot, verifier=lambda row, snapshot: True):
        return candidate.prepare(snapshot, episode='offline_contract', observer=1,
            decision_time=11., verify_evidence=verifier)

    def test_fraction_alias_reaches_distinct_policy_input(self):
        a, ar = self.prepare(self.snapshot(.75))
        b, br = self.prepare(self.snapshot(.75000001))
        self.assertFalse(np.array_equal(a['unit_health']['features'], b['unit_health']['features']))
        af = candidate.decode_exact_facts(a, ar['transport'])
        bf = candidate.decode_exact_facts(b, br['transport'])
        self.assertEqual(af[0]['value'], .75)
        self.assertEqual(bf[0]['value'], .75000001)
        self.assertEqual(af[0]['age_seconds'], 1.)
        self.assertEqual(ar['transport']['dropped_tokens'], 0)
        self.assertFalse(ar['formal_training_allowed'])
        self.assertFalse(ar['admission']['input_complete'])
        self.assertFalse(ar['production_connected'])

    def test_unverified_and_hidden_states_never_become_input(self):
        with self.assertRaises(ValueError):
            self.prepare(self.snapshot(.75), lambda row, snapshot: False)
        for change in (lambda s: s.update(rgb=[0, 1, 2]),
                       lambda s: s['facts'][0].update(knowledge='unknown'),
                       lambda s: s['facts'][0].update(observed_at=12.)):
            snapshot = self.snapshot(.75)
            change(snapshot)
            with self.assertRaises(ValueError):
                self.prepare(snapshot)

    def test_disk_protocol_roundtrip_retains_order_type_and_subject_binding(self):
        snapshot = self.snapshot(.75)
        text = copy.deepcopy(snapshot['facts'][0])
        text.update(domain='selection_tooltips', field='description', value='剩余三人 — 🛠',
                    precision='display_text')
        snapshot['facts'].append(text)
        domains, result = self.prepare(snapshot)
        facts = candidate.decode_exact_facts(domains, result['transport'])
        self.assertEqual(facts[1]['value'], text['value'])
        self.assertEqual(facts[1]['subject'], text['subject'])
        self.assertEqual(result['transport']['cache_stage'], 'before_trainable_SE')
        # Raw runtime subject handles remain binding metadata, not a numeric
        # neural feature. Renaming handles with unchanged grouping is invariant.
        for row in snapshot['facts']:
            row['subject'] = 'different_runtime_handle'
        changed, other = self.prepare(snapshot)
        for domain in candidate.REQUIRED_DOMAINS:
            self.assertTrue(np.array_equal(domains[domain]['features'], changed[domain]['features']))
        self.assertNotEqual(result['transport']['subject_bindings'], other['transport']['subject_bindings'])

    def test_cross_domain_subjects_survive_reversed_local_order(self):
        snapshot = self.snapshot(.75)
        other = copy.deepcopy(snapshot['facts'][0])
        other.update(subject='second_unit', value=.5)
        snapshot['facts'].append(other)
        for subject, count in (('second_unit', 2), ('own_fixture', 4)):
            row = copy.deepcopy(snapshot['facts'][0])
            row.update(domain='unit_members', subject=subject, field='remaining_models',
                       value=count, precision='display_integer')
            snapshot['facts'].append(row)
        domains, result = self.prepare(snapshot)
        meta = result['transport']['domains']
        self.assertEqual(meta['unit_health']['object_ordinals'], [0, 1])
        self.assertEqual(meta['unit_members']['object_ordinals'], [1, 0])
        for domain in ('unit_health', 'unit_members'):
            for (first, last), ordinal in zip(domains[domain]['object_ranges'], meta[domain]['object_ordinals']):
                self.assertEqual(int(domains[domain]['features'][first, 10]), ordinal)
        decoded = candidate.decode_exact_facts(domains, result['transport'])
        self.assertEqual({(r['subject'], r['domain']): r['value'] for r in decoded},
                         {('own_fixture', 'unit_health'): .75, ('second_unit', 'unit_health'): .5,
                          ('own_fixture', 'unit_members'): 4, ('second_unit', 'unit_members'): 2})


if __name__ == '__main__':
    unittest.main()
