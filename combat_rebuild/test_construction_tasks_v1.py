import copy
import unittest
from types import SimpleNamespace
from .construction_tasks_v1 import ConstructionTasks


class Tasks(unittest.TestCase):
    def setUp(self):
        self.tasks = ConstructionTasks({'ebps:1':'ebps/races/soviet/buildings/base_building/barracks_mp.rgd', 'ebps:2':'ebps/mine_mp.rgd'})
        self.row = dict(sample_completed_world_ticks=1, entities=[dict(id=5,owner_id=1003,blueprint='races/soviet/buildings/hq/hq_mp',x=20.,z=30.)],
            own_auxiliary=dict(game_time=1.,squads=[dict(id=7)],player_information=dict(domains=dict(own_technology=dict(available=True,buildings=[])))))
        self.roles = dict(model_player_id=1003,model_player_index=2)
        self.d = dict(opcode=79,actor_id=7,argument_symbol='ebps:1',position=[999.,0.,999.],direction_bin=3,queued=True,target_kind='position')

    def start(self):
        self.executed, self.proof = self.tasks.prepare(self.d,self.row,self.roles,SimpleNamespace(can_construct=lambda *a,**k: True))
        self.tasks.acknowledged(self.executed,self.row,self.proof)

    def test_placement_preserves_model_choice_and_only_current_own_base(self):
        self.start()
        self.assertEqual(self.executed['actor_id'],7)
        self.assertEqual(self.executed['argument_symbol'],'ebps:1')
        self.assertLessEqual(__import__('math').dist(self.executed['position'][::2],[20.,30.]),28.000001)
        self.assertEqual(self.d['position'],[999.,0.,999.])
        self.assertEqual(len(self.tasks.jobs),1)

    def test_false_placement_never_creates_job_or_command(self):
        calls=[]
        with self.assertRaisesRegex(ValueError,'no native-confirmed'):
            self.tasks.prepare(self.d,self.row,self.roles,SimpleNamespace(can_construct=lambda *a,**k: calls.append(a) or False))
        self.assertEqual(len(calls),16)
        self.assertEqual(self.tasks.jobs,{})

    def test_ack_or_partial_progress_does_not_complete(self):
        self.start(); row=copy.deepcopy(self.row)
        row['own_auxiliary']['player_information']['domains']['own_technology']['buildings']=[dict(id=9,blueprint='barracks_mp',progress=.5,position=self.executed['position'][::2])]
        self.assertEqual(self.tasks.observe(row),[])
        row['own_auxiliary']['player_information']['domains']['own_technology']['buildings'][0]['progress']=1
        self.assertEqual(self.tasks.observe(row)[0]['reason'],'actual_owned_building_completed')
        self.assertEqual(self.tasks.jobs,{})

    def test_reservation_blocks_retasking_allows_model_retreat(self):
        self.start()
        with self.assertRaisesRegex(ValueError,'reserved'):
            self.tasks.prepare(dict(self.d,opcode=38),self.row,self.roles,None)
        retreat=dict(self.d,opcode=54)
        self.assertIsNone(self.tasks.prepare(retreat,self.row,self.roles,None)[1])
        self.assertEqual(self.tasks.acknowledged(retreat,self.row,None)['reason'],'model_retreat')

    def test_field_structure_does_not_use_base_tool(self):
        d=dict(self.d,argument_symbol='ebps:2')
        self.assertEqual(self.tasks.prepare(d,self.row,self.roles,None),(d,None))

    def test_missing_actor_timeout_and_regression_are_explicit(self):
        self.start(); row=copy.deepcopy(self.row);row['own_auxiliary']['game_time']=182
        self.assertEqual(self.tasks.observe(row)[0]['reason'],'execution_timeout_not_success')
        row['sample_completed_world_ticks']=0
        with self.assertRaisesRegex(ValueError,'regressed'):self.tasks.observe(row)
        self.start();row=copy.deepcopy(self.row);row['own_auxiliary']['squads']=[]
        self.assertIn('not_confirmed_death',self.tasks.observe(row)[0]['reason'])


if __name__ == '__main__':unittest.main()
