import copy,tempfile,json,unittest
from pathlib import Path
from .rts_timeline_v1 import Timeline,snapshot,action_effects


def row(tick=1):
    return dict(seq=tick,sample_completed_world_ticks=tick,
        entities=[dict(id=10,owner_id=1,x=0.,y=0.,z=0.,blueprint='own',health=100.,visible=True),
                  dict(id=99,owner_id=2,x=90.,z=90.,health=1.,visible=False)],
        own_auxiliary=dict(observer_player_id=1,game_time=float(tick),resources={'manpower':200.},
            squads=[dict(id=5,entity_ids=[10],position=[0.,0.,0.],has_destination=False,destination=None)],
            player_information={'domains':{}}))


class RTSTimelineTests(unittest.TestCase):
    def test_hidden_enemy_and_absence_never_become_damage_or_death(self):
        a=snapshot(row());self.assertNotIn('99',a['entities'])
        r=row(2);r['own_auxiliary']['squads']=[];b=snapshot(r)
        e=action_effects(a,b,dict(actor_id=5,opcode=38,position=[10.,0.,0.]))
        self.assertFalse(e['exclusive_causality_proved'])
        self.assertFalse(e['events'][0]['confirmed_death'])

    def test_ack_and_resource_change_alone_are_not_effect(self):
        a=snapshot(row());r=row(2);r['own_auxiliary']['resources']['manpower']=180.
        e=action_effects(a,snapshot(r),dict(actor_id=5,opcode=48,target_id=99))
        self.assertFalse(e['observable_change']);self.assertFalse(e['ack_is_effect'])
        self.assertEqual(e['skill_damage_attribution'],'unknown')

    def test_every_callback_and_decision_has_a_timeline_with_explicit_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            t=Timeline(directory);t.callback(row())
            t.decision(0,dict(opcode=38,actor_id=5,position=[10.,0.,0.]),row(),status='acknowledged',details={})
            r=row(4);r['own_auxiliary']['squads'][0]['position']=[3.,0.,0.];t.callback(r);t.finish(None)
            lines=[json.loads(s) for s in (Path(directory)/'RTS_TIMELINE.jsonl').read_text().splitlines()]
            self.assertEqual(sum(v['kind']=='observation' for v in lines),2)
            self.assertEqual(sum(v['kind']=='decision' for v in lines),1)
            self.assertTrue(any(v.get('observation_gap_game_seconds')==3 for v in lines))
            self.assertTrue(any(v['kind']=='action_followup' for v in lines))
            with self.assertRaises(ValueError):t.callback(row(1))


if __name__=='__main__':unittest.main()
