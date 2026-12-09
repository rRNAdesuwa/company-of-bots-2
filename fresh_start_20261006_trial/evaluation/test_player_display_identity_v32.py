import copy
import unittest
from unittest.mock import patch
import numpy as np
from .test_player_view_v23 import row, neural_bytes
from .player_display_identity_v32 import identity
from .player_view_display_v32 import PlayerView
from .player_frame_display_v32 import encode_frame

A = 'ebps/environment/art_ambient/bridges/bridge_35_01.rgd'
B = 'ebps/environment/art_ambient/bridges/bridge_35_01_invuln.rgd'


def project(value):
    aux = value['own_auxiliary']
    return PlayerView(map_name='across_the_rhine_2v2', observer=aux['observer_player_id'],
        episode_token=aux['resource_callback_token'], display_language='english').project(value)


class DisplayIdentity(unittest.TestCase):
    def test_variant_name_is_not_neural_fact_actor_bucket_or_sorting_signal(self):
        original = row()
        aux = original['own_auxiliary']
        from .controlled_resources import validate_binding
        validate_binding(aux, aux['observer_player_id'])
        e = dict(id=99999990, owner_id=None, blueprint=A, kind='environment',
                 x=aux['squads'][0]['position'][0], y=0,
                 z=aux['squads'][0]['position'][2], visible=True)
        original['entities'].append(e)
        aux['visible_entity_ids'].append(e['id'])
        altered = copy.deepcopy(original)
        altered['entities'][-1]['blueprint'] = B
        self.assertEqual(identity(A), identity(B))
        with patch('fresh_start_20261006_trial.evaluation.player_view_v23.validate_binding'), \
                patch('fresh_start_20261006_trial.evaluation.player_frame_display_v32.validate_binding'):
            va, vb = project(original), project(altered)
            self.assertEqual(neural_bytes(va), neural_bytes(vb))
            fa = encode_frame(original, aux['observer_player_id'], 192, view=va)
            fb = encode_frame(altered, aux['observer_player_id'], 192, view=vb)
            for name in ('features', 'scalar', 'blueprints', 'present', 'actor_types'):
                self.assertTrue(np.array_equal(fa[name], fb[name]), name)
            self.assertEqual(fa['keys'], fb['keys'])
            self.assertIn(('entity', e['id']), fa['keys'])
            moved = copy.deepcopy(altered)
            moved['entities'][-1]['x'] += 1
            self.assertNotEqual(neural_bytes(va), neural_bytes(project(moved)))

    def test_unknown_does_not_expose_string_or_numeric_internal_identifier(self):
        self.assertEqual(identity('internal_unrendered_variant_a'), identity('internal_unrendered_variant_b'))
        self.assertEqual(identity(1234567), identity(9876543))
        self.assertNotEqual(identity(A), identity('conscript_soldier_mp'))


if __name__ == '__main__':
    unittest.main()
