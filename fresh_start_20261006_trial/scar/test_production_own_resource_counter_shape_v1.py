"""Offline Lua 5.1 fixtures, never native getter or full-runner validation."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experimental/lua_test_runtime_20260922'))
from lupa.lua51 import LuaRuntime
SOURCE=Path(__file__).with_name('production_own_resource_counter_shape_v1.scar')

def runtime():
    lua=LuaRuntime(unpack_returned_tuples=True)
    lua.execute('''
        reads=0;clock=10;model={id=1003,race='soviet',human=true,ai=false,enabled=false}
        PROMOTER_CAPABILITY_SESSION_CONFIG={token='fixture-episode',read_only_observer=false,
            trial_resource_owner_mode='trial_model_controlled'}
        request={diagnostic_only=true,owner=1003,sequence=7,token='fixture-episode',source_sha256=string.rep('a',64)}
        spent={manpower=200,[1]=90};gathered={manpower=500,fuel=100}
        function Player_GetID(p) return p.id end
        function Player_GetRaceName(p) return p.race end
        function Player_IsHuman(p) return p.human end
        function AI_IsAIPlayer(p) return p.ai end
        function AI_IsEnabled(p) return p.enabled end
        function World_GetGameTime() local result=clock;clock=clock+0.125;return result end
        function Stats_ResSpent(p) assert(p==model);reads=reads+1;return spent end
        function Stats_ResGathered(p) assert(p==model);reads=reads+1;return gathered end
    ''')
    lua.execute(SOURCE.read_text('utf-8'))
    return lua

def query(lua):
    g=lua.globals()
    return json.loads(g.PromoterProduction_OwnResourceCounterShape_v1(g.model,g.request))

class CounterShapeTests(unittest.TestCase):
    def test_load_is_unhooked_and_has_no_queries(self):
        lua=runtime();self.assertEqual(lua.globals().reads,0)
        self.assertIsNone(lua.globals().PromoterCapability_Execute)
        self.assertIsNone(lua.globals().PromoterCapability_ObserverAux)

    def test_raw_shapes_bound_role_token_source_and_sampling_brackets(self):
        lua=runtime();value=query(lua)
        self.assertEqual((value['owner'],value['token'],value['completed_sequence']),(1003,'fixture-episode',7))
        self.assertEqual(value['source_sha256'],'a'*64)
        self.assertEqual(value['spent']['shape']['return_type'],'table')
        self.assertEqual(len(value['spent']['shape']['fields']),2)
        self.assertLess(value['spent']['clock_before'],value['spent']['clock_after'])
        self.assertLess(value['spent']['clock_after'],value['gathered']['clock_before'])
        self.assertFalse(value['spent']['sampling_is_atomic'])
        self.assertEqual(value['command_specific_debit'],'UNKNOWN')
        self.assertEqual(value['component_semantics'],'UNKNOWN')
        self.assertFalse(value['native_capability_verified'])
        self.assertEqual(lua.globals().reads,2)

    def test_invalid_role_session_or_request_rejected_before_counter_reads(self):
        for mutation in ("model.id=1001","model.race='german'","model.ai=true","model.enabled=true",
                         "model.human=false","request.diagnostic_only=false","request.owner=1001",
                         "request.token='bad'","request.token='bad;token'","request.sequence=0",
                         "request.sequence=0/0","request.sequence=math.huge","request.sequence=2147483648",
                         "request.source_sha256='x'","PROMOTER_CAPABILITY_SESSION_CONFIG.read_only_observer=true"):
            with self.subTest(mutation=mutation):
                lua=runtime();lua.execute(mutation)
                with self.assertRaises(Exception):query(lua)
                self.assertEqual(lua.globals().reads,0)

    def test_missing_or_throwing_getter_retains_unknown_and_original_error(self):
        for definition in ('Stats_ResSpent=nil',"function Stats_ResSpent(p) error('getter unavailable') end"):
            lua=runtime();lua.execute(definition);value=query(lua)
            self.assertFalse(value['spent']['getter_ok'])
            self.assertIsNone(value['spent']['shape'])
            self.assertTrue(value['spent']['error'])
            self.assertTrue(value['gathered']['getter_ok'])
            self.assertEqual(value['command_specific_debit'],'UNKNOWN')

    def test_userdata_and_nested_values_never_index_or_execute(self):
        lua=runtime();lua.execute('spent=newproxy(true);getmetatable(spent).__index=function() error("no index") end; gathered={nested=setmetatable({}, {__index=function() error("no nested access") end}), fn=function() error("no call") end}')
        value=query(lua);self.assertEqual(value['spent']['shape']['fields'],[])
        self.assertTrue(value['spent']['shape']['opaque_return'])
        for field in value['gathered']['shape']['fields']:
            self.assertIsNone(field['value']);self.assertTrue(field['opaque_value'])

    def test_raw_strings_boolean_keys_negative_values_are_observations_only(self):
        lua=runtime();lua.execute("spent={['quoted\\\"key']='line\\nvalue',[true]=-12.5}")
        value=query(lua);fields=value['spent']['shape']['fields']
        self.assertTrue(any(f['key']=='quoted"key' and f['value']=='line\nvalue' for f in fields))
        self.assertTrue(any(f['key'] is True and f['value']==-12.5 for f in fields))
        self.assertEqual(value['spent']['shape']['component_semantics'],'UNKNOWN')

    def test_field_string_and_nonfinite_bounds_reject_publication(self):
        for mutation in ('spent={};for i=1,33 do spent[i]=i end',"spent={key=string.rep('x',513)}",
                         "spent={key=0/0}","spent={key=math.huge}","spent={[{}]=1}"):
            lua=runtime();lua.execute(mutation)
            with self.subTest(mutation=mutation),self.assertRaises(Exception):query(lua)

    def test_getter_episode_role_and_same_token_object_changes_refuse_publication(self):
        for body in ("model.id=1001", "PROMOTER_CAPABILITY_SESSION_CONFIG.token='changed'",
                     "PROMOTER_CAPABILITY_SESSION_CONFIG={token='fixture-episode',read_only_observer=false,trial_resource_owner_mode='trial_model_controlled'}"):
            lua=runtime();lua.execute('function Stats_ResSpent(p) reads=reads+1;'+body+';return spent end')
            with self.subTest(body=body),self.assertRaises(Exception):query(lua)
            self.assertEqual(lua.globals().reads,1)

    def test_clock_regression_and_nonfinite_refuse_publication(self):
        for body in ('clock=clock-10;return clock','return 0/0','return math.huge','return -1'):
            lua=runtime();lua.execute('function World_GetGameTime() '+body+' end')
            with self.subTest(body=body),self.assertRaises(Exception):query(lua)

if __name__=='__main__':unittest.main()
