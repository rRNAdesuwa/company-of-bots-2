import unittest
from types import SimpleNamespace
from .train_direct_continue_v1 import select_untrained_games
from .full_training_then_ten_v1 import natural_outcome
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import natural_result


class FullTrainingContinuationTests(unittest.TestCase):
    def inventory(self):
        return dict(all_sealed_natural_sources_accounted_for=True,games=[
            dict(whole_game_split_key=k,passed_current_loader_record_checks=True) for k in ('first','late')])

    def test_only_late_games_are_added_without_dropping_prior_coverage(self):
        self.assertEqual([g['whole_game_split_key'] for g in select_untrained_games(self.inventory(),{'first'})],['late'])
        with self.assertRaises(ValueError):select_untrained_games(self.inventory(),{'missing'})

    def test_unconverted_or_duplicate_originals_block_full_data_claim(self):
        value=self.inventory();value['all_sealed_natural_sources_accounted_for']=False
        with self.assertRaises(ValueError):select_untrained_games(value,{'first'})
        value=self.inventory();value['games'].append(dict(value['games'][0]))
        with self.assertRaises(ValueError):select_untrained_games(value,{'first'})

    def result(self,winner,acks=3,reason='natural',censored=False):
        roles=dict(model_team=1,enemy_team=2)
        obs=SimpleNamespace(terminal_reason=reason,winner_team=winner,winner_source='scar_vp_tickers')
        terminal=natural_result(obs,roles,model_acknowledgements=acks,sampled_frames=2,roles_unchanged=True,native_poll_terminal=True)
        return dict(completed=True,learned_policy=True,roles=roles,terminal=terminal,censored=censored)

    def test_actual_native_terminal_contract_counts_wins_and_losses(self):
        self.assertEqual(natural_outcome(self.result(1)),'win')
        self.assertEqual(natural_outcome(self.result(2)),'loss')

    def test_timeout_and_unattributed_win_do_not_become_model_win(self):
        self.assertIsNone(natural_outcome(self.result(1,censored=True)))
        self.assertIsNone(natural_outcome(self.result(1,reason='timeout')))
        self.assertEqual(natural_outcome(self.result(1,acks=0)),'unattributed_native_win')
        value=self.result(2);value['failure']='native_exit';self.assertIsNone(natural_outcome(value))


if __name__=='__main__':unittest.main()
