import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from .construction_tasks_v2 import ConstructionTasks
from . import learning_execution_v2 as policy


class BarracksLimit(unittest.TestCase):
    def setUp(self):
        self.symbols = {'ebps:1':'ebps/races/soviet/buildings/base_building/barracks_mp.rgd',
                        'ebps:2':'ebps/races/soviet/buildings/base_building/tank_depot_mp.rgd'}
        self.tasks = ConstructionTasks(self.symbols)
        self.row = dict(sample_completed_world_ticks=1,
            entities=[dict(id=5,owner_id=1003,blueprint='races/soviet/buildings/hq/hq_mp',x=20.,z=30.)],
            own_auxiliary=dict(game_time=1.,squads=[dict(id=7),dict(id=8)],
                player_information=dict(domains=dict(own_technology=dict(available=True,buildings=[])))))
        self.roles = dict(model_player_id=1003, model_player_index=2)
        self.d = dict(opcode=79,actor_id=7,argument_symbol='ebps:1',position=[30.,0.,40.],direction_bin=3,queued=False)
        self.channel = SimpleNamespace(can_construct=lambda *a, **k: True)

    def start(self):
        d, proof = self.tasks.prepare(self.d,self.row,self.roles,self.channel)
        self.tasks.acknowledged(d,self.row,proof)
        return d, proof

    def test_second_engineer_cannot_build_during_first_task(self):
        self.start()
        with self.assertRaisesRegex(ValueError,'barracks_once'):
            self.tasks.prepare(dict(self.d,actor_id=8),self.row,self.roles,self.channel)

    def test_completion_and_later_disappearance_never_reset_match_limit(self):
        d, _ = self.start()
        self.row['own_auxiliary']['player_information']['domains']['own_technology']['buildings'] = [
            dict(id=9,blueprint='barracks_mp',position=d['position'][::2],progress=1)]
        self.tasks.observe(self.row)
        self.assertFalse(self.tasks.jobs)
        self.row['own_auxiliary']['player_information']['domains']['own_technology']['buildings'] = []
        with self.assertRaisesRegex(ValueError,'barracks_once'):
            self.tasks.prepare(self.d,self.row,self.roles,self.channel)

    def test_retreat_stop_timeout_release_builder_not_limit(self):
        for opcode in (39,54,None):
            with self.subTest(opcode=opcode):
                self.setUp();self.start()
                if opcode is None:
                    self.row['own_auxiliary']['game_time']=182.;self.tasks.observe(self.row)
                else:
                    d=dict(self.d,opcode=opcode)
                    self.assertIsNone(self.tasks.prepare(d,self.row,self.roles,None)[1])
                    self.tasks.acknowledged(d,self.row,None)
                self.assertFalse(self.tasks.jobs)
                self.assertTrue(self.tasks.forbidden_construct_symbols)
                # Other technology buildings remain possible after release.
                self.tasks.prepare(dict(self.d,argument_symbol='ebps:2'),self.row,self.roles,self.channel)

    def test_existing_partial_barracks_blocks_even_without_local_ack(self):
        self.row['own_auxiliary']['player_information']['domains']['own_technology']['buildings'] = [
            dict(id=9,blueprint='barracks_mp',position=[30.,40.],progress=.1)]
        with self.assertRaisesRegex(ValueError,'barracks_once'):
            self.tasks.prepare(self.d,self.row,self.roles,self.channel)

    def test_enemy_barracks_does_not_consume_own_limit(self):
        self.row['entities'].append(dict(id=99,owner_id=1001,blueprint=self.symbols['ebps:1']))
        self.tasks.prepare(self.d,self.row,self.roles,self.channel)
        self.assertIsNone(self.tasks.barracks_limit)

    def test_precommand_resources_or_placement_failure_allows_retry(self):
        for message in ('CONSTRUCT_PAID failed: error: insufficient_resources;manpower=30',
                        'CONSTRUCT_PAID failed: error: placement_invalid'):
            d,p=self.tasks.prepare(self.d,self.row,self.roles,self.channel)
            event=self.tasks.unconfirmed(d,self.row,p,RuntimeError(message))
            self.assertEqual(event['reason'],'barracks_precommand_rejected_limit_not_consumed')
            self.assertIsNone(self.tasks.barracks_limit)
            self.assertFalse(self.tasks.jobs)
        self.start()

    def test_unknown_submission_blocks_duplicate_without_success_claim(self):
        d,p=self.tasks.prepare(self.d,self.row,self.roles,self.channel)
        event=self.tasks.unconfirmed(d,self.row,p,RuntimeError('native receipt timeout'))
        self.assertFalse(event['construction_completion_claimed'])
        self.assertFalse(self.tasks.jobs)
        with self.assertRaisesRegex(ValueError,'barracks_once'):
            self.tasks.prepare(self.d,self.row,self.roles,self.channel)

    def test_limit_masks_argument_and_construct_actor_only(self):
        x={'subjects':['builder7','builder8'],'kind':torch.tensor([2,2]),
           'query_options':{'builder7':{'construct':['ebps:1']},
                            'builder8':{'construct':['ebps:1','ebps:2']}},
           '_script_forbidden_construct_symbols':{'ebps:1'}}
        c=SimpleNamespace(symbols=['ebps:1','ebps:2'])
        with patch.object(policy.previous,'actor_mask',return_value=torch.tensor([True,True])):
            self.assertEqual(policy.actor_mask(x,79).tolist(),[False,True])
            self.assertEqual(policy.actor_mask(x,54).tolist(),[True,True])
        self.assertEqual(policy.argument_mask(c,x,79,0).tolist(),[False,False])
        self.assertEqual(policy.argument_mask(c,x,79,1).tolist(),[False,True])


if __name__=='__main__':unittest.main()
