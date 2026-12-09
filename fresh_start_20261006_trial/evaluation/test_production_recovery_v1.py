"""Lua 5.1 callback -> original wire binding -> production masks regression tests."""
from pathlib import Path
import copy
import importlib.util
import unittest
from .controlled_resources import parse_auxiliary
from .production_recovery_v1 import observation, build_production_support, resolve_production

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('production_fixture', ROOT/'fresh_start_20261006_trial/scar/test_trial_observer_scar.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)

def runtime(change=''):
    lua=fixture.runtime()
    lua.execute('''
      stock=1000;fuel=200;used=20;cap=100;cast=true;cp=2;active=true
      buildings={{id=9001,bp='hq_mp',queue=0,progress=1},{id=9002,bp='tank_depot_mp',queue=0,progress=1}}
      function Player_GetResource(p,r) assert(p==model);return r==1 and stock or r==3 and fuel or 100 end
      function Player_GetCurrentPopulation(p,c) assert(p==model);return used end
      function Player_GetMaxPopulation(p,c) assert(p==model);return cap end
      function Player_GetEntities(p) assert(p==model);return buildings end
      function EGroup_CountSpawned(g) return #g end
      function EGroup_GetSpawnedEntityAt(g,i) return g[i] end
      function Entity_IsBuilding(e) return true end
      function Entity_GetPlayerOwner(e) return model end
      function Entity_GetBlueprint(e) return e.bp end
      function BP_GetName(bp) return bp end
      function BP_GetSquadBlueprint(s) return s end
      function BP_GetAbilityBlueprint(s) return s end
      function BP_GetUpgradeBlueprint(s) return s end
      function Entity_GetBuildingProgress(e) return e.progress end
      function Entity_HasProductionQueue(e) return true end
      function Entity_GetProductionQueueSize(e) return e.queue end
      function Entity_GetPosition(e) return {x=10,y=0,z=20} end
      function Player_HasUpgrade(p,u) return false end
      function Player_HasAbility(p,a) return true end
      function Player_CanCastAbilityOnPosition(p,a,v) return cast end
      function World_Pos(x,y,z) return {x=x,y=y,z=z} end
      function Squad_GetPlayerOwner(s) return model end
      function Squad_GetBlueprint(s) return 'combat_engineer_squad_mp' end
      function PromoterRecovery_CommanderEnsure(p)
        return {activation_observed=active,command_points=cp,upgrades={guard_troops=true,hm120_mortar_unlock=true,t34_85_unlock=true},diagnostic='safe"\\\\test'}
      end
    ''')
    lua.execute((ROOT/'fresh_start_20261006_trial/scar/production_recovery_v1.scar').read_text(encoding='utf-8'))
    if change:lua.execute(change)
    return lua

def row_for(lua):
    ok,msg=fixture.request(lua);assert ok,msg
    aux=parse_auxiliary(msg,owner=1003,expected_token='episode-token-exact',ack_sequence=42,
        ack_status='ok',request_points_payload='',command_path='synthetic-command',ack_path='synthetic-ack')
    return dict(own_auxiliary=aux,game_state=0,world_ticks=100,sample_completed_world_ticks=101,
        entities=[dict(id=9001,owner_id=1003,blueprint='hq_mp'),dict(id=9002,owner_id=1003,blueprint='tank_depot_mp')])

class ProductionTests(unittest.TestCase):
    def test_callback_wire_support_and_callin_resolution(self):
        row=row_for(runtime());domain=observation(row,1003)
        self.assertTrue(domain['available']);self.assertEqual(len(domain['candidates']),8)
        self.assertEqual(domain['squads'][0]['blueprint'],'combat_engineer_squad_mp')
        self.assertFalse(domain['full_legality_proved'])
        frame=dict(keys=[('entity',9001),('entity',9002)],present=[True,True,False])
        vocab=dict(production={'sbps:139':0,'sbps:114':1,'sbps:186':2})
        mask,audit=build_production_support(row,frame,vocab)
        self.assertEqual(mask,[[True,True,False],[False,False,True],[False,False,False]])
        resolved=resolve_production(row,frame,dict(opcode=3,actor=0,production=0),vocab)
        self.assertEqual((resolved['opcode'],resolved['actor_id'],resolved['blueprint_symbol']),(86,1003,'abilities:351'))
        self.assertIsNone(resolve_production(row,frame,dict(opcode=3,actor=1,production=2),vocab))

    def test_native_rejection_unknown_and_doctrine_gates(self):
        for change in ('cast=false','cp=1','active=false','Player_HasAbility=function() return false end',
                       'Player_CanCastAbilityOnPosition=function() error("native unavailable") end'):
            with self.subTest(change=change):
                d=observation(row_for(runtime(change)),1003)
                self.assertFalse(any(c['kind']=='callin' for c in d['candidates']))
        d=observation(row_for(runtime('active=false')),1003)
        self.assertNotIn('sbps:186',{c['symbol'] for c in d['candidates']})

    def test_queue_progress_economy_and_population_are_current(self):
        for change in ('stock=0','used=100','buildings[1].queue=1;buildings[2].queue=1',
                       'buildings[1].progress=.9;buildings[2].progress=.9',
                       'Entity_GetProductionQueueSize=function() error("unsupported") end'):
            with self.subTest(change=change):
                d=observation(row_for(runtime(change)),1003)
                self.assertEqual(d['candidates'],[])

    def test_foreign_and_tampered_data_rejected(self):
        row=row_for(runtime());row['entities'][0]['owner_id']=1001
        with self.assertRaises(ValueError):observation(row,1003)
        row=row_for(runtime());row['own_auxiliary']['player_information']['domains']['own_production']['candidates'][0]['cost']['manpower']=0
        with self.assertRaisesRegex(ValueError,'actual ACK'):observation(row,1003)
        row=row_for(runtime('Entity_GetPlayerOwner=function(e) return enemy end'))
        self.assertFalse(observation(row,1003)['available'])

if __name__=='__main__':unittest.main()
