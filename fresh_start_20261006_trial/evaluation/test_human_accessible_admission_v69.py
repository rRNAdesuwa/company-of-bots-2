import copy
import unittest

from .human_accessible_admission_v69 import admit
from .human_accessible_input_v65 import REQUIRED_DOMAINS, SCHEMA


def snapshot():
    return dict(schema=SCHEMA, episode='e', observer=1, facts=[], coverage={
        d: dict(status='incomplete', missing_fields=['uncaptured'], evidence=None) for d in REQUIRED_DOMAINS})


class EmptyDomainAdmissionTests(unittest.TestCase):
    def test_real_empty_history_does_not_need_fake_policy_fact(self):
        s = snapshot(); proof = dict(kind='episode_history_empty_v69', episode='e', observer=1,
                                    observed_sources=1, previously_observed_foreign_subjects=0)
        s['coverage']['history'] = dict(status='verified_empty', missing_fields=[], evidence=proof)
        calls = []
        def verifier(record, original):
            calls.append(record)
            return original is s and record == {'coverage_domain': 'history', **s['coverage']['history']}
        facts, receipt = admit(s, episode='e', observer=1, decision_time=1., verify_evidence=verifier)
        self.assertEqual(facts, [])
        self.assertEqual(receipt['verified_empty_domains'], ['history'])
        self.assertNotIn('history', receipt['missing_domains'])
        self.assertFalse(receipt['input_complete'])
        self.assertFalse(receipt['formal_training_allowed'])
        self.assertEqual(len(calls), 1)

    def test_boolean_or_wrong_owner_empty_claim_does_not_bypass_evidence(self):
        for proof, error in ((True, 'structured'),
                             (dict(kind='native_complete_empty_provider_v69', episode='other', observer=1), 'episode'),
                             (dict(kind='producer_says_empty', episode='e', observer=1), 'proof kind')):
            s = snapshot(); s['coverage']['history'] = dict(status='verified_empty', missing_fields=[], evidence=proof)
            with self.assertRaisesRegex(ValueError, error):
                admit(s, episode='e', observer=1, decision_time=1., verify_evidence=lambda a, b: True)

    def test_empty_proof_still_requires_independent_verification(self):
        s = snapshot(); s['coverage']['history'] = dict(status='not_applicable', missing_fields=[],
            evidence=dict(kind='episode_history_empty_v69', episode='e', observer=1))
        with self.assertRaisesRegex(ValueError, 'unverified'):
            admit(s, episode='e', observer=1, decision_time=1., verify_evidence=lambda a, b: False)

    def test_existing_scalar_and_time_guards_remain(self):
        s = snapshot(); s['facts'] = [dict(domain='unit_health', subject='squad:7', field='health_fraction',
            value=.5, unit='fraction', precision='display_fraction', access='normal_selection', knowledge='current',
            observed_at=2., evidence='fixture')]
        with self.assertRaisesRegex(ValueError, 'future'):
            admit(s, episode='e', observer=1, decision_time=1., verify_evidence=lambda a, b: True)
        s['facts'][0]['observed_at'] = 1.; s['facts'][0]['value'] = 2.
        with self.assertRaisesRegex(ValueError, 'fraction'):
            admit(s, episode='e', observer=1, decision_time=1., verify_evidence=lambda a, b: True)


if __name__ == '__main__':
    unittest.main()
