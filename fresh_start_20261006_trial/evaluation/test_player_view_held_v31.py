import copy
import unittest
from unittest.mock import patch
import numpy as np
from .test_player_view_v23 import row, neural_bytes
from .player_view_held_v31 import PlayerView
from .player_frame_v23 import encode_frame


def project(value):
    aux = value['own_auxiliary']
    return PlayerView(map_name='across_the_rhine_2v2', observer=aux['observer_player_id'],
                      episode_token=aux['resource_callback_token']).project(value)


def fixture(kind):
    value = row()
    aux = value['own_auxiliary']
    from .controlled_resources import validate_binding
    validate_binding(aux, aux['observer_player_id'])
    squad = aux['squads'][0]
    entity = next(e for e in value['entities'] if e['id'] in squad['entity_ids'])
    holder = dict(kind=kind, blueprint='hq_mp', position=[10, 20])
    status = dict(id=squad['id'], blueprint=entity['blueprint'], heading=1.25,
                  in_building=kind == 'building', in_vehicle=kind == 'vehicle', holder=holder)
    aux['player_information']['domains']['player_view_v23'] = dict(
        schema='native_player_view_v23', observer_player_id=aux['observer_player_id'],
        game_time=aux['game_time'], own_squads=[status])
    return value


class HiddenHeldHeading(unittest.TestCase):
    def test_held_heading_and_individual_pose_do_not_change_fact_or_actor_arrays(self):
        for kind in ('building', 'vehicle'):
            with self.subTest(kind=kind):
                original = fixture(kind)
                altered = copy.deepcopy(original)
                aux = altered['own_auxiliary']
                aux['player_information']['domains']['player_view_v23']['own_squads'][0]['heading'] = -987.5
                for e in altered['entities']:
                    if e['id'] in aux['squads'][0]['entity_ids']:
                        e.update(x=9999, y=8888, z=-7777)
                # Only these synthetic occupancy mutations bypass ACK equality.
                # fixture() first authenticates the unmodified retained row.
                with patch('fresh_start_20261006_trial.evaluation.player_view_v23.validate_binding'), \
                        patch('fresh_start_20261006_trial.evaluation.player_frame_v23.validate_binding'):
                    a, b = project(original), project(altered)
                    self.assertEqual(neural_bytes(a), neural_bytes(b))
                    fa = encode_frame(original, aux['observer_player_id'], 192, view=a)
                    fb = encode_frame(altered, aux['observer_player_id'], 192, view=b)
                for name in ('features', 'scalar', 'blueprints', 'present', 'actor_types'):
                    self.assertTrue(np.array_equal(fa[name], fb[name]), name)
                self.assertNotIn('heading', a['own_ui_status'][0])
                self.assertEqual(a['own_ui_status'][0]['holder']['position'], [10, 20])

    def test_visible_unheld_heading_and_known_holder_movement_remain_inputs(self):
        held = fixture('building')
        moved = copy.deepcopy(held)
        moved['own_auxiliary']['player_information']['domains']['player_view_v23']['own_squads'][0]['holder']['position'][0] += 1
        unheld = fixture('building')
        s = unheld['own_auxiliary']['player_information']['domains']['player_view_v23']['own_squads'][0]
        s['in_building'] = False
        s.pop('holder')
        turned = copy.deepcopy(unheld)
        turned['own_auxiliary']['player_information']['domains']['player_view_v23']['own_squads'][0]['heading'] += 1
        with patch('fresh_start_20261006_trial.evaluation.player_view_v23.validate_binding'):
            self.assertNotEqual(neural_bytes(project(held)), neural_bytes(project(moved)))
            self.assertNotEqual(neural_bytes(project(unheld)), neural_bytes(project(turned)))


if __name__ == '__main__':
    unittest.main()
