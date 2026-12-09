import copy
import unittest
from .player_objectives_v27 import objective_control
from .player_view_features_v23 import feature,leaves

class PublicObjectiveContract(unittest.TestCase):
    def view(self):
        return dict(own_hud=dict(public_vp=dict(own_team_id=7,own_team_available=True)),
            public_map_points=[dict(kind='victory',current_ownership_available=True,current_team_id=t)
                               for t in (7,9,None)])
    def test_one_each_differs_from_one_uncontested_and_every_leaf_encoded(self):
        first=self.view();a=objective_control(first)['victory']
        self.assertEqual(a['known_held_counts'],dict(own_team=1,opposing_team=1,neutral=1,unknown=0))
        self.assertEqual(a['held_difference'],0)
        other=copy.deepcopy(first);other['public_map_points'][1]['current_team_id']=None
        b=objective_control(other)['victory'];self.assertEqual(b['held_difference'],1)
        encoded=lambda v:[(p,feature(p,x)[0].tobytes()) for p,x in leaves(v)]
        self.assertNotEqual(encoded(a),encoded(b))
    def test_unknown_is_never_neutral_or_opposing_and_start_sites_excluded(self):
        view=self.view();view['public_map_points'][0]['current_ownership_available']=False
        view['public_map_points'].append(dict(kind='starting_territory',current_ownership_available=False))
        a=objective_control(view)
        self.assertIsNone(a['victory']['held_difference'])
        self.assertEqual(a['victory']['known_held_counts']['unknown'],1)
        view['own_hud']['public_vp']['own_team_available']=False
        self.assertEqual(objective_control(view)['victory']['known_held_counts']['unknown'],2)
    def test_hidden_and_reward_truth_do_not_contribute(self):
        view=self.view();a=objective_control(view)
        view.update(hidden_enemy=dict(team=7,points=100),reward=dict(own_VP_count=99),observer=dict(points=0))
        self.assertEqual(a,objective_control(view))

if __name__=='__main__':unittest.main()
