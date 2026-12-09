"""Offline Lua fixtures for a private hook candidate, never native execution."""
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).parent))
import test_production_own_queue_census_v2 as census_fixture

HERE = Path(__file__).parent


def runtime():
    lua = census_fixture.runtime()
    lua.execute('''
        available=true;failed=false;base_calls=0
        function PromoterCapability_ObserverAux(p)
            if failed then error('fixture-error') end
            if available then return ';aux_resource_available=1;aux_observer_id=1003;' end
            return ';aux_resource_available=0;'
        end
        function PromoterCapability_Execute(fields)
            base_calls=base_calls+1
            if fields[2]=='GET_VISIBILITY' then return true,PromoterCapability_ObserverAux(model) end
            return true,'other'
        end
        original_execute=PromoterCapability_Execute;original_aux=PromoterCapability_ObserverAux
        fields={7,'GET_VISIBILITY',0,0,0,0,0,1003}
        options={diagnostic_only=true,source_sha256=string.rep('a',64)}
    ''')
    lua.execute((HERE/'production_own_queue_callback_v1.scar').read_text('utf-8'))
    return lua


def install(lua):
    lua.execute('restore=PromoterProduction_InstallOwnQueueCallback_v1(options)')


def query(lua):
    g = lua.globals()
    ok, message = g.PromoterCapability_Execute(g.fields)
    assert ok is True
    return message


class OwnQueueCallbackFixtures(unittest.TestCase):
    def test_load_install_restore_without_queries(self):
        lua=runtime(); self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute'))
        install(lua); self.assertEqual(lua.globals().reads,0)
        lua.execute('restore()')
        self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute and PromoterCapability_ObserverAux==original_aux'))

    def test_complete_payload_binding_and_unknowns(self):
        lua=runtime();install(lua)
        fields=dict(x.split('=',1) for x in query(lua).split(';') if x)
        payload=json.loads(bytes.fromhex(fields['production_own_queue_hex']))
        self.assertEqual((payload['owner'],payload['token'],payload['completed_sequence']),
                         (1003,'fixture-episode',7))
        self.assertEqual(payload['producer_spawn_causation'],'UNKNOWN')
        self.assertFalse(payload['availability_proven'])

    def test_other_command_and_unavailable_base_no_census(self):
        lua=runtime();install(lua);lua.execute("fields[2]='OTHER'")
        self.assertEqual(query(lua),'other');self.assertEqual(lua.globals().reads,0)
        lua.execute("fields[2]='GET_VISIBILITY';available=false")
        self.assertNotIn('production_own_queue_hex',query(lua));self.assertEqual(lua.globals().reads,0)

    def test_invalid_requests_fail_before_census(self):
        for mutation in ('fields[1]=0','fields[1]=2147483648','fields[8]=1001',
                         "PROMOTER_CAPABILITY_SESSION_CONFIG.token='bad;token'",
                         'PROMOTER_CAPABILITY_SESSION_CONFIG.read_only_observer=true',
                         "PROMOTER_CAPABILITY_SESSION_CONFIG.trial_resource_owner_mode='wrong'"):
            lua=runtime();install(lua);lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)
            self.assertEqual(lua.globals().reads,0);lua.execute('restore()')

    def test_foreign_actual_player_no_census(self):
        for mutation in ('model.id=1001','model.ai=true','model.enabled=true','model.human=false'):
            lua=runtime();install(lua);lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)
            self.assertEqual(lua.globals().reads,0)

    def test_base_error_preserved_bounded_hex_no_payload(self):
        lua=runtime();install(lua);lua.execute('failed=true')
        message=query(lua)
        self.assertIn('production_own_queue_error_hex=',message)
        self.assertNotIn('production_own_queue_hex=',message)
        self.assertEqual(lua.globals().reads,0);lua.execute('restore()')

    def test_census_failure_never_becomes_success(self):
        lua=runtime();install(lua);lua.execute('PITEM_Spawn=nil')
        message=query(lua)
        self.assertIn('production_own_queue_error_hex=',message)
        self.assertNotIn('production_own_queue_hex=',message)
        self.assertEqual(lua.globals().reads,0)

    def test_episode_changes_refuse_payload(self):
        lua=runtime();lua.execute("function PromoterProduction_OwnQueueCensus_v2(p,r) PROMOTER_CAPABILITY_SESSION_CONFIG.token='new';return '{}' end")
        install(lua)
        with self.assertRaises(Exception):query(lua)
        lua.execute('restore()')

    def test_oversized_payload_and_base_message_refused(self):
        for definition in ("function PromoterProduction_OwnQueueCensus_v2(p,r) return string.rep('x',262145) end",
                           "function PromoterCapability_ObserverAux(p) return string.rep('x',5*1024*1024+1) end"):
            lua=runtime();lua.execute(definition);install(lua)
            with self.assertRaises(Exception):query(lua)
            lua.execute('restore()')

    def test_reentrancy_and_restore_identity_guard(self):
        lua=runtime();lua.execute('function PromoterCapability_Execute(fields) return PromoterCapability_Execute(fields) end');install(lua)
        with self.assertRaises(Exception):query(lua)
        lua.execute('restore()')
        lua=runtime();install(lua);lua.execute('PromoterCapability_ObserverAux=function(p) return "changed" end')
        with self.assertRaises(Exception):lua.execute('restore()')

    def test_private_composition_with_retained_cost_hook(self):
        lua=runtime()
        lua.execute('''
            RT_Manpower=1;RT_Munition=2;RT_Fuel=3;CT_Personnel=1
            function Player_GetResource(p,r) return 100 end
            function Player_GetCurrentPopulation(p,c) return 5 end
            function Player_GetMaxPopulation(p,c) return 100 end
            function BP_GetSquadBlueprint(bp) return bp end
            function Player_GetSquadBPCost(p,bp) return {manpower=170,fuel=0} end
            cost_options={diagnostic_only=true,source_sha256=string.rep('a',64),blueprints={'combat_engineer_squad_mp'}}
        ''')
        lua.execute((HERE/'production_cost_shape_probe_v2.scar').read_text('utf-8'))
        lua.execute((HERE/'production_cost_shape_callback_candidate_v3.scar').read_text('utf-8'))
        lua.execute('cost_restore=PromoterProduction_InstallCostShapeCallbackCandidate_v3(cost_options)')
        install(lua);message=query(lua)
        self.assertIn('production_cost_shape_hex=',message);self.assertIn('production_own_queue_hex=',message)
        lua.execute('restore();cost_restore()')
        self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute and PromoterCapability_ObserverAux==original_aux'))


if __name__=='__main__':unittest.main()
