from types import SimpleNamespace
import unittest
from unittest.mock import patch
from .human_selection_restore_v76 import restoration_plan


class RestorationPlanTests(unittest.TestCase):
    def plan(self, original, own, buildings=()):
        scope=SimpleNamespace(relation=lambda k,i:'own' if (k,i) in own else 'hidden',
                              callback_sequence=123,game_time=47.)
        aux=dict(player_information=dict(domains=dict(player_view_v23=dict(own_buildings=list(buildings)))))
        with patch('evaluation.human_selection_restore_v76.selection_from_auxiliary',return_value=(scope,[])):
            return restoration_plan(original,aux,episode='e',observer=1003)

    def test_removed_original_not_replaced_by_new_actor(self):
        result=self.plan((('squad',7),('squad',8)),{('squad',8),('squad',9)})
        self.assertEqual(result['target'],(('squad',8),))
        self.assertEqual(result['removed'],[dict(actor=['squad',7],reason='removed_from_current_own_scope')])
        self.assertFalse(result['inferred_death']);self.assertFalse(result['hidden_lookup'])

    def test_all_original_actors_missing_means_empty_restore_target(self):
        result=self.plan((('squad',7),),{('squad',9)})
        self.assertEqual(result['target'],())

    def test_static_no_longer_selectable_is_explicit(self):
        result=self.plan((('entity',70),),{('entity',70)},[dict(actor_id=70,blueprint='map_entry_point')])
        self.assertEqual(result['removed'][0]['reason'],'no_longer_static_selectable')

    def test_missing_selectability_evidence_cannot_silently_drop_current_actor(self):
        with self.assertRaisesRegex(ValueError,'lacks unique'):
            self.plan((('entity',70),),{('entity',70)})


if __name__=='__main__':unittest.main()
