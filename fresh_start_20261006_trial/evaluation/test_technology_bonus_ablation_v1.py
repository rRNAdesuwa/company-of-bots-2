"""Reward ablation cases and inherited policy/cache/Lua compatibility checks."""
import ast
import copy
import importlib.util
import sys
import unittest
from pathlib import Path

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T.parent), str(T / 'learner/reward_tech_v6')]
from fresh_start_20261006_trial.evaluation.technology_v5 import CompletionReward as Control
from fresh_start_20261006_trial.evaluation.technology_v6 import CompletionReward as Candidate
from fresh_start_20261006_trial.evaluation.technology_v6 import masks as candidate_masks
from fresh_start_20261006_trial.evaluation.technology_v5 import masks as control_masks

spec = importlib.util.spec_from_file_location('ablation_inherited_policy_tests', T / 'learner/reward_tech_v6/test_tech.py')
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


class AblationTests(unittest.TestCase):
    @staticmethod
    def domain(bp='motorpool_mp', progress=None, ident=10, position=None):
        return dict(buildings=[] if progress is None else [dict(
            id=ident, blueprint=bp, progress=progress, position=position or [40, 0])])

    def events(self, cls, bp='motorpool_mp', retry=False):
        reward = cls()
        reward.step(self.domain(), 0, dict(game_time=0, row_sequence=0))
        reward.submitted(dict(blueprint=bp, position=[10 if retry else 40, 0]), 1, 4, 2)
        start = 2
        if retry:
            reward.step(self.domain(), 301, dict(game_time=301, row_sequence=1))
            reward.submitted(dict(blueprint=bp, position=[40, 0]), 302, 5, 3)
            start = 303
        reward.step(self.domain(bp, .3), start, dict(game_time=start, row_sequence=2))
        return reward, reward.step(self.domain(bp, 1), start + 1,
                                  dict(game_time=start + 1, row_sequence=3))

    def test_both_completion_bonuses_zero_with_full_evidence_preserved(self):
        for bp, expected in [('motorpool_mp', .075), ('tank_depot_mp', .125)]:
            _, control = self.events(Control, bp)
            _, candidate = self.events(Candidate, bp)
            self.assertEqual(control[0]['reward'], expected)
            self.assertEqual(candidate[0]['reward'], 0.0)
            self.assertEqual({k: v for k, v in candidate[0].items() if k != 'reward'},
                             {k: v for k, v in control[0].items() if k != 'reward'})

    def test_retry_keeps_actual_request_snapshot_and_zero_bonus(self):
        _, events = self.events(Candidate, retry=True)
        self.assertEqual(events[0]['request']['position'], [40, 0])
        self.assertEqual(events[0]['request']['receipt_sequence'], 5)
        self.assertEqual(events[0]['reward'], 0.0)

    def test_rebuild_and_duplicate_cannot_create_reward(self):
        reward, events = self.events(Candidate)
        self.assertEqual(len(events), 1)
        self.assertEqual(reward.step(self.domain(progress=1, ident=11), 4, {}), [])

    def test_ack_and_unobserved_completed_building_do_not_create_event(self):
        reward = Candidate()
        reward.step(self.domain(), 0, {})
        reward.submitted(dict(blueprint='motorpool_mp', position=[40, 0]), 1, 4, 2)
        self.assertEqual(reward.step(self.domain(progress=1), 2, {}), [])

    def test_existing_completed_building_is_baseline_only(self):
        reward = Candidate()
        self.assertEqual(reward.step(self.domain(progress=1), 0, {}), [])
        self.assertEqual(reward.step(self.domain(progress=1), 1, {}), [])

    def test_masks_and_engineer_reservation_are_identical(self):
        domain = dict(proposals=[dict(actor_id=10)], busy_actor_ids=[],
                      threatened_actor_ids=[], buildings=[])
        args = domain, [('squad', 10)], 4, {10: dict(clock=1, blueprint='motorpool_mp')}, 2
        self.assertEqual(candidate_masks(*args), control_masks(*args))

    def test_unknown_or_regressing_clock_still_rejected(self):
        reward = Candidate()
        reward.step(self.domain(), 2, {})
        with self.assertRaises(ValueError):
            reward.step(self.domain(), 1, {})

    def test_original_started_request_survives_later_retry(self):
        reward = Candidate()
        reward.step(self.domain(), 0, {})
        proposal = dict(blueprint='motorpool_mp', position=[40, 0])
        reward.submitted(proposal, 1, 4, 2)
        reward.step(self.domain(progress=.3), 2, {})
        proposal['position'][0] = 100
        reward.submitted(proposal, 302, 5, 3)
        event = reward.step(self.domain(progress=1), 303, {})[0]
        self.assertEqual(event['request']['position'], [40, 0])
        self.assertEqual(event['reward'], 0.0)


class BindingTests(unittest.TestCase):
    def test_exact_config_rejects_legacy_bool_alias_nan_and_other_shaping(self):
        spec = importlib.util.spec_from_file_location('ablation_service_validator',
            T / 'ops/train_reward_service_observation_v12.py')
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        config = dict(vp_enabled=True, micro_enabled=True, vp_weight=.2,
                      micro_weight=.01, vp_absolute_budget=.2, micro_absolute_budget=.05,
                      initial_tickets=500, technology_t3=0.0, technology_t4=0.0,
                      technology_absolute_budget=.2, technology_completion_bonus_enabled=False,
                      ablation_id='technology_completion_bonus_off_v1')
        self.assertTrue(service.valid_ablation_reward_config(config))
        for key, value in [('technology_t3', False), ('technology_t3', .075),
                           ('technology_t4', .125), ('technology_t3', float('nan')),
                           ('vp_weight', .3), ('initial_tickets', 500.0),
                           ('ablation_id', 'legacy'), ('technology_completion_bonus_enabled', 0)]:
            bad = dict(config, **{key: value})
            self.assertFalse(service.valid_ablation_reward_config(bad), (key, value))

    def test_runtime_only_changes_completion_reward_module_and_metadata(self):
        old = (T / 'evaluation/native_match_reward_observation_v10.py').read_text(encoding='utf-8')
        new = (T / 'evaluation/native_match_reward_observation_v11.py').read_text(encoding='utf-8')
        restored = new.replace('technology_v6', 'technology_v5').replace(
            'technology_t3=0.0,technology_t4=0.0,technology_absolute_budget=.2,technology_completion_bonus_enabled=False,ablation_id="technology_completion_bonus_off_v1"',
            'technology_t3=.075,technology_t4=.125,technology_absolute_budget=.2')
        self.assertEqual(restored, old)

    def test_new_wrapper_import_and_required_pins_bind_actual_candidate(self):
        text = (T / 'evaluation/run_trial_match_reward_observation_v12.py').read_text(encoding='utf-8')
        tree = ast.parse(text)
        assignment = next(n for n in tree.body if isinstance(n, ast.Assign) and
                          any(isinstance(t, ast.Name) and t.id == 'REQUIRED_NEW_SOURCES' for t in n.targets))
        required = ast.literal_eval(assignment.value)
        for name in ['evaluation/technology_v6.py', 'evaluation/native_match_reward_observation_v11.py',
                     'ops/train_reward_service_observation_v12.py']:
            self.assertIn(name, required)
        self.assertIn('from fresh_start_20261006_trial.evaluation.native_match_reward_observation_v11 import run_match', text)
        self.assertNotIn('native_match_reward_observation_v12', text)

    def test_pruner_transaction_changes_only_current_service_identity(self):
        old = (T / 'ops/continuous_consumed_payload_pruner_v14.py').read_text(encoding='utf-8')
        new = (T / 'ops/continuous_consumed_payload_pruner_v15.py').read_text(encoding='utf-8')
        restored = new.replace('continuous_consumed_payload_pruner_v15', 'continuous_consumed_payload_pruner_v14')
        restored = restored.replace('continuous_consumed_payload_pruner_source_v15', 'continuous_consumed_payload_pruner_source_v14')
        restored = restored.replace('service_v12_observation', 'service_v11_observation').replace('observation_v12', 'observation_v11')
        self.assertEqual(restored, old)

    def test_learner_and_match_limits_remain_same(self):
        service = (T / 'ops/train_reward_service_observation_v12.py').read_text(encoding='utf-8')
        self.assertIn("CODE / 'learner/reward_tech_v6/train_round_tech.py'", service)
        self.assertIn('match_time_limit_seconds=None', service)
        self.assertIn('technology_completion_bonus_off_v1', service)


def suite():
    result = unittest.TestSuite()
    for cls in [AblationTests, BindingTests, legacy.PolicyTests, legacy.LuaTests]:
        result.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    return result


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(suite())
    raise SystemExit(not result.wasSuccessful())
