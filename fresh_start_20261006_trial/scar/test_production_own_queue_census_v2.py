"""Offline Lua 5.1 fixtures, never a native capability/deployment proof."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experimental/lua_test_runtime_20260922'))
from lupa.lua51 import LuaRuntime

SOURCE=Path(__file__).with_name('production_own_queue_census_v2.scar')

def runtime():
    lua=LuaRuntime(unpack_returned_tuples=True)
    lua.execute('''
        reads=0;bp_reads=0;clock_calls=0;queue_size_calls=0
        PITEM_Spawn=17;PITEM_Upgrade=23
        model={id=1003,race='soviet',ai=false,enabled=false,human=true}
        foreign={id=1001,race='german',ai=true,enabled=true,human=false}
        producer={owner=model,id=10,bp='tank_depot_mp',items={{bp='t_34_76_squad_mp',kind=PITEM_Spawn},{bp='upgrade_x',kind=PITEM_Upgrade}}}
        ordinary={owner=model,id=11,bp='other',items=nil}
        tank={owner=model,id=20,bp='t_34_76_squad_mp'}
        entities={producer,ordinary};squads={tank}
        request={owner=1003,token='fixture-episode',sequence=7,source_sha256=string.rep('a',64)}
        PROMOTER_CAPABILITY_SESSION_CONFIG={token='fixture-episode',read_only_observer=false,trial_resource_owner_mode='trial_model_controlled'}
        function Player_GetID(p) return p.id end
        function Player_GetRaceName(p) return p.race end
        function AI_IsAIPlayer(p) return p.ai end
        function AI_IsEnabled(p) return p.enabled end
        function Player_IsHuman(p) return p.human end
        function World_GetGameTime() clock_calls=clock_calls+1;return 100+clock_calls end
        function Player_GetEntities(p) assert(p==model);reads=reads+1;return entities end
        function Player_GetSquads(p) assert(p==model);reads=reads+1;return squads end
        function EGroup_CountSpawned(g) return #g end
        function SGroup_CountSpawned(g) return #g end
        function EGroup_GetSpawnedEntityAt(g,index) assert(index>=1);return g[index] end
        function SGroup_GetSpawnedSquadAt(g,index) assert(index>=1);return g[index] end
        function Entity_GetPlayerOwner(e) return e.owner end
        function Squad_GetPlayerOwner(s) return s.owner end
        function Entity_GetGameID(e) return e.id end
        function Squad_GetGameID(s) return s.id end
        function Entity_GetBlueprint(e) bp_reads=bp_reads+1;return e.bp end
        function Squad_GetBlueprint(s) bp_reads=bp_reads+1;return s.bp end
        function BP_GetName(bp) return bp end
        function Entity_HasProductionQueue(e) return e.items~=nil end
        function Entity_GetProductionQueueSize(e) queue_size_calls=queue_size_calls+1;return #e.items end
        function Entity_GetProductionQueueItemType(e,index) assert(index>=0);return e.items[index+1].kind end
        function Entity_GetProductionQueueItem(e,index) assert(index>=0);return e.items[index+1].bp end
        function Enum_ToString(k) return ({[17]='PITEM_Spawn',[23]='PITEM_Upgrade'})[k] end
    ''')
    lua.execute(SOURCE.read_text(encoding='utf-8'))
    return lua

def query(lua):
    g=lua.globals()
    return json.loads(g.PromoterProduction_OwnQueueCensus_v2(g.model,g.request))

class CensusTests(unittest.TestCase):
    def test_loading_no_reads_no_hooks_no_orders(self):
        lua=runtime();g=lua.globals()
        self.assertEqual(g.reads,0)
        self.assertIsNone(g.PromoterCapability_ObserverAux)
        self.assertIsNone(g.Command_EntityBuildSquad)
        self.assertIsNone(g.PromoterCapability_Execute)

    def test_native_enum_equality_zero_based_queue_one_based_own_groups(self):
        value=query(runtime());p=value['producers'][0]
        self.assertEqual(p['entity_id'],10)
        self.assertEqual([r['index']for r in p['items']],[0,1])
        self.assertEqual([r['is_spawn']for r in p['items']],[True,False])
        self.assertEqual(value['own_squads'],[dict(squad_id=20,blueprint_short_name='t_34_76_squad_mp')])
        self.assertEqual(value['sample_start_game_seconds'],101)
        self.assertEqual(value['sample_complete_game_seconds'],102)
        self.assertFalse(value['atomic_snapshot']);self.assertFalse(value['availability_proven'])
        self.assertFalse(value['new_id_is_birth_proof']);self.assertFalse(value['absence_is_loss_proof'])
        self.assertEqual(value['producer_spawn_causation'],'UNKNOWN')

    def test_invalid_roles_request_or_enum_fail_before_census_reads(self):
        for mutation in ('request.owner=1001','request.sequence=0','request.sequence=math.huge',
                         "request.token='foreign'","request.source_sha256='bogus'",'model.ai=true',
                         'model.enabled=true',"model.race='german'",'model.human=false','PITEM_Spawn=nil'):
            lua=runtime();lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)
            self.assertEqual(lua.globals().reads,0)

    def test_foreign_entity_rejected_before_blueprint_reads(self):
        lua=runtime();lua.execute('producer.owner=foreign')
        with self.assertRaises(Exception):query(lua)
        self.assertEqual(lua.globals().bp_reads,0)

    def test_foreign_squad_rejected(self):
        lua=runtime();lua.execute('tank.owner=foreign')
        with self.assertRaises(Exception):query(lua)

    def test_dynamic_owner_queue_size_episode_clock_fail_closed(self):
        for mutation in (
            'function Entity_GetProductionQueueItem(e,i) e.owner=foreign;return e.items[i+1].bp end',
            'function Entity_GetProductionQueueSize(e) queue_size_calls=queue_size_calls+1;return queue_size_calls==1 and 2 or 1 end',
            "function Player_GetSquads(p) PROMOTER_CAPABILITY_SESSION_CONFIG.token='changed';return squads end",
            'function World_GetGameTime() clock_calls=clock_calls+1;return clock_calls==1 and 100 or 99 end'):
            lua=runtime();lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)

    def test_count_bounds_and_unknown_native_queue_data(self):
        for mutation in ('function EGroup_CountSpawned(g) return 257 end',
                         'function SGroup_CountSpawned(g) return 513 end',
                         'function Entity_GetProductionQueueSize(e) return 65 end',
                         'function Entity_GetProductionQueueItem(e,i) return nil end',
                         'function Enum_ToString(k) return nil end',
                         'producer.id=0','producer.id=0/0'):
            lua=runtime();lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)

    def test_duplicate_ids_and_group_count_change_fail_closed(self):
        for mutation in ('ordinary.id=producer.id','squads={tank,tank}',
                         'n=0;function SGroup_CountSpawned(g) n=n+1;return n==1 and 1 or 0 end'):
            lua=runtime();lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)

    def test_unknown_queue_support_and_kind_fail_closed(self):
        for mutation in ('function Entity_HasProductionQueue(e) return nil end',
                         'function Entity_HasProductionQueue(e) return 0 end',
                         'function Entity_GetProductionQueueItemType(e,i) return nil end'):
            lua=runtime();lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)

    def test_exact_total_512_queue_items_supported_by_fixture(self):
        lua=runtime();lua.execute("""
            entities={}
            for i=1,8 do
                local e={owner=model,id=i,bp='producer',items={}}
                for j=1,64 do e.items[j]={bp='tank',kind=PITEM_Spawn} end
                entities[i]=e
            end
        """)
        value=query(lua)
        self.assertEqual(sum(len(p['items'])for p in value['producers']),512)

    def test_total_queue_item_513_fail_closed(self):
        lua=runtime();lua.execute("""
            entities={}
            for i=1,9 do
                local e={owner=model,id=i,bp='producer',items={}}
                for j=1,(i==9 and 1 or 64) do e.items[j]={bp='tank',kind=PITEM_Spawn} end
                entities[i]=e
            end
        """)
        with self.assertRaises(Exception):query(lua)

    def test_json_payload_256KiB_bound_after_individual_counts_pass(self):
        lua=runtime();lua.execute("""
            entities={};squads={};local name=string.rep('x',256)
            for i=1,8 do
                local e={owner=model,id=i,bp=name,items={}}
                for j=1,64 do e.items[j]={bp=name,kind=PITEM_Spawn} end
                entities[i]=e
            end
            for i=1,512 do squads[i]={owner=model,id=i,bp=name} end
        """)
        with self.assertRaises(Exception):query(lua)

    def test_producer_or_squad_blueprint_and_id_changes_fail_closed(self):
        for mutation in (
            "function Entity_GetProductionQueueItem(e,i) e.id=e.id+1;return e.items[i+1].bp end",
            "function Entity_GetProductionQueueItem(e,i) e.bp='changed';return e.items[i+1].bp end",
            "n=0;function Squad_GetGameID(s) n=n+1;return n==1 and s.id or s.id+1 end",
            "n=0;function Squad_GetBlueprint(s) n=n+1;return n==1 and s.bp or 'changed' end"):
            lua=runtime();lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)

    def test_empty_own_groups_zero_is_actual_fixture_count(self):
        lua=runtime();lua.execute('entities={};squads={}')
        value=query(lua)
        self.assertEqual(value['producers'],[]);self.assertEqual(value['own_squads'],[])
        self.assertEqual(value['entity_count'],0);self.assertEqual(value['squad_count'],0)

if __name__=='__main__':unittest.main()
