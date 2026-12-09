"""Lua 5.1 fixture tests only; no actual native getter or callback validation."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experimental/lua_test_runtime_20260922"))
from lupa.lua51 import LuaRuntime

SOURCE = Path(__file__).with_name("production_cost_shape_probe_v2.scar")


def runtime():
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute('''
        RT_Manpower=1;RT_Munition=2;RT_Fuel=3;CT_Personnel=1
        model={id=1003,race='soviet',ai=false,enabled=false,human=true}
        enemy={id=1001,race='german',ai=true,enabled=true,human=false}
        PROMOTER_CAPABILITY_SESSION_CONFIG={token='fixture-episode',
            read_only_observer=false,trial_resource_owner_mode='trial_model_controlled'}
        reads=0;cost_calls=0;changed_owner=false;cost_value={['manpower']=310,[1]=90}
        request={owner=1003,token='fixture-episode',sequence=10,
            source_sha256=string.rep('a',64),blueprints={'t_34_76_squad_mp'}}
        function Player_GetID(p) return p.id end
        function Player_GetRaceName(p) return p.race end
        function AI_IsAIPlayer(p) return p.ai end
        function AI_IsEnabled(p) return p.enabled end
        function Player_IsHuman(p) return p.human end
        function World_GetGameTime() return 12.5 end
        function own(p) assert(p==model,'foreign query');reads=reads+1 end
        function Player_GetResource(p,r) own(p);return ({310,0,90})[r] end
        function Player_GetCurrentPopulation(p,c) own(p);return 85 end
        function Player_GetMaxPopulation(p,c) own(p);return 100 end
        function SBP_Exists(bp) return bp~='absent' end
        function BP_GetSquadBlueprint(bp) if bp=='absent' then return nil end;return bp end
        function BP_GetName(bp) return bp end
        function Player_GetSquadBPCost(p,bp)
            own(p);cost_calls=cost_calls+1
            if changed_owner then p.id=1001 end
            return cost_value
        end
    ''')
    lua.execute(SOURCE.read_text(encoding="utf-8"))
    return lua


def query(lua):
    return json.loads(lua.globals().PromoterProduction_CostShapeProbe_v2(
        lua.globals().model, lua.globals().request))


class ProbeTests(unittest.TestCase):
    def test_loading_performs_zero_queries_and_adds_no_callback_hook(self):
        lua = runtime()
        self.assertEqual(lua.globals().reads, 0)
        self.assertIsNone(lua.globals().PromoterCapability_ObserverAux)
        self.assertIsNone(lua.globals().PromoterCapability_Execute)

    def test_own_shape_resource_population_and_original_episode_no_enable(self):
        lua = runtime(); value = query(lua)
        self.assertEqual(value['owner'], 1003)
        self.assertEqual(value['completed_sequence'], 10)
        self.assertEqual(value['token'], 'fixture-episode')
        self.assertEqual(value['resources'], dict(manpower=310, munition=0, fuel=90))
        self.assertEqual(value['population'], dict(used=85, cap=100))
        self.assertFalse(value['availability_proven'])
        item = value['items'][0]
        self.assertFalse(item['production_available'])
        self.assertEqual(item['cost_shape']['component_semantics'], 'UNKNOWN')
        self.assertEqual(len(item['cost_shape']['fields']), 2)
        self.assertEqual(lua.globals().cost_calls, 1)

    def test_unrecognized_return_type_is_observed_without_indexing(self):
        for expression, typ in (('nil', 'nil'), ('true', 'boolean'), ('5', 'number'),
                                ('function() error("must not execute") end', 'function'),
                                ('newproxy(true)', 'userdata')):
            lua = runtime(); lua.execute('cost_value=' + expression)
            if typ == 'userdata':
                lua.execute('getmetatable(cost_value).__index=function() error("must not index") end')
            value = query(lua)['items'][0]
            self.assertEqual(value['cost_shape']['return_type'], typ)
            self.assertEqual(value['cost_shape']['fields'], [])
            self.assertFalse(value['production_available'])

    def test_foreign_ai_episode_invalid_owner_source_sequence_rejected_before_stock(self):
        for expression in ("request.owner=1001", "model.ai=true", "model.enabled=true",
                           "model.race='german'", "request.token='wrong'", "request.sequence=0",
                           "request.owner=0/0", "request.owner=math.huge",
                           "request.source_sha256='not-pinned'"):
            lua = runtime(); lua.execute(expression)
            with self.subTest(expression=expression), self.assertRaises(Exception): query(lua)
            self.assertEqual(lua.globals().reads, 0)

    def test_changed_owner_during_cost_read_never_publishes(self):
        lua = runtime(); lua.execute('changed_owner=true')
        with self.assertRaises(Exception): query(lua)

    def test_resolved_blueprint_mismatch_never_queries_cost(self):
        lua = runtime(); lua.execute("BP_GetName=function(bp) return 'different' end")
        with self.assertRaises(Exception): query(lua)
        self.assertEqual(lua.globals().cost_calls, 0)

    def test_failed_getter_or_missing_blueprint_stays_diagnostic_unknown(self):
        lua = runtime(); lua.execute('Player_GetSquadBPCost=nil')
        item = query(lua)['items'][0]
        self.assertFalse(item['cost_getter_ok']); self.assertFalse(item['production_available'])
        lua = runtime(); lua.execute("request.blueprints={'absent'}")
        with self.assertRaises(Exception): query(lua)
        self.assertEqual(lua.globals().cost_calls, 0)

    def test_blueprint_and_cost_field_bounds_before_publication(self):
        for expression in ("request.blueprints={'a','a'}", "request.blueprints={'../enemy'}",
                           "request.blueprints={}", "request.blueprints={};for i=1,9 do request.blueprints[i]='b'..i end",
                           "cost_value={};for i=1,33 do cost_value[i]=i end"):
            lua = runtime(); lua.execute(expression)
            with self.assertRaises(Exception): query(lua)

    def test_rejects_unknown_stock_and_escapes_cost_shape_strings(self):
        lua = runtime()
        lua.execute("Player_GetResource=function(p,r) own(p);return 0/0 end")
        with self.assertRaises(Exception): query(lua)
        lua = runtime(); lua.execute("cost_value={['quoted\\\"key']='line\\nvalue'}")
        field = query(lua)['items'][0]['cost_shape']['fields'][0]
        self.assertEqual(field['key'], 'quoted"key')
        self.assertEqual(field['value'], 'line\nvalue')


class ActualLookupGuardTests(unittest.TestCase):
    def test_absent_SBP_helper_never_called_exact_native_lookup_succeeds(self):
        lua=runtime();lua.execute('SBP_Exists=nil')
        item=query(lua)['items'][0]
        self.assertTrue(item['exists']);self.assertTrue(item['cost_getter_ok'])
        self.assertFalse(item['production_available'])
    def test_lookup_or_name_missing_throwing_unknown_never_queries_cost(self):
        for expr in ("BP_GetSquadBlueprint=nil","BP_GetSquadBlueprint=function() error('unknown') end","BP_GetName=nil"):
            lua=runtime();lua.execute(expr)
            with self.subTest(expr=expr),self.assertRaises(Exception):query(lua)
            self.assertEqual(lua.globals().cost_calls,0)

if __name__ == '__main__': unittest.main()
