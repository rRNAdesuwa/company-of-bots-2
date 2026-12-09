"""Offline Lua wrapper fixtures, never native or full-runner tests."""
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).parent))
import test_production_own_resource_counter_shape_v1 as shape_fixture

HERE=Path(__file__).parent


def runtime():
    lua=shape_fixture.runtime()
    lua.execute('''
        available=true;base_failed=false;base_calls=0
        function PromoterCapability_ObserverAux(player)
            if base_failed then error('base fixture failure') end
            if available then return ';aux_resource_available=1;aux_observer_id=1003;' end
            return ';aux_resource_available=0;'
        end
        function PromoterCapability_Execute(fields)
            base_calls=base_calls+1
            if fields[2]=='GET_VISIBILITY' then return true,PromoterCapability_ObserverAux(model) end
            return false,'other'
        end
        original_execute=PromoterCapability_Execute;original_aux=PromoterCapability_ObserverAux
        fields={7,'GET_VISIBILITY',0,0,0,0,0,1003}
        options={diagnostic_only=true,source_sha256=string.rep('a',64)}
    ''')
    lua.execute((HERE/'production_own_resource_counter_callback_v1.scar').read_text('utf-8'))
    return lua


def install(lua):
    lua.execute('restore=PromoterProduction_InstallOwnResourceCounterCallback_v1(options)')


def query(lua):
    g=lua.globals();accepted,message=g.PromoterCapability_Execute(g.fields)
    assert accepted is True
    return message


class CounterCallbackTests(unittest.TestCase):
    def test_load_install_restore_no_counter_queries(self):
        lua=runtime();self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute'))
        install(lua);self.assertEqual(lua.globals().reads,0)
        lua.execute('restore()')
        self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute and PromoterCapability_ObserverAux==original_aux'))

    def test_exact_payload_and_owned_binding(self):
        lua=runtime();install(lua)
        fields=dict(x.split('=',1) for x in query(lua).split(';') if x)
        p=json.loads(bytes.fromhex(fields['production_own_resource_counter_hex']))
        self.assertEqual((p['owner'],p['completed_sequence'],p['token']),(1003,7,'fixture-episode'))
        self.assertEqual(p['command_specific_debit'],'UNKNOWN');self.assertFalse(p['native_capability_verified'])
        self.assertEqual(lua.globals().reads,2)

    def test_other_or_unavailable_command_no_counter_query(self):
        lua=runtime();install(lua);lua.execute("fields[2]='OTHER'")
        self.assertEqual(lua.globals().PromoterCapability_Execute(lua.globals().fields),(False,'other'))
        lua.execute("fields[2]='GET_VISIBILITY';available=false")
        self.assertNotIn('production_own_resource_counter_',query(lua));self.assertEqual(lua.globals().reads,0)

    def test_role_and_request_rejected_and_scope_released(self):
        for mutation in ('model.id=1001','model.enabled=true','model.ai=true','model.human=false',
                         "model.race='german'",'fields[1]=0','fields[1]=2147483648','fields[8]=1001',
                         "PROMOTER_CAPABILITY_SESSION_CONFIG.token='bad;token'",
                         'PROMOTER_CAPABILITY_SESSION_CONFIG.read_only_observer=true'):
            lua=runtime();install(lua);lua.execute(mutation)
            with self.assertRaises(Exception):query(lua)
            self.assertEqual(lua.globals().reads,0);lua.execute('restore()')

    def test_base_failure_preserved_and_mixed_success_prevented(self):
        lua=runtime();install(lua);lua.execute('base_failed=true')
        message=query(lua);self.assertIn('production_own_resource_counter_error_hex=',message)
        self.assertNotIn('production_own_resource_counter_hex=',message);self.assertEqual(lua.globals().reads,0)
        for marker in ('production_cost_probe_error_hex','production_own_queue_error_hex','production_future_error_hex'):
            lua=runtime()
            lua.execute("function PromoterCapability_ObserverAux(p) return ';aux_resource_available=1;"+marker+"=;' end")
            install(lua);message=query(lua)
            self.assertNotIn('production_own_resource_counter_hex=',message);self.assertEqual(lua.globals().reads,0)

    def test_original_config_identity_guard_before_and_after_base(self):
        for body in ("PROMOTER_CAPABILITY_SESSION_CONFIG={token='fixture-episode',trial_resource_owner_mode='trial_model_controlled',read_only_observer=false}",
                     "PROMOTER_CAPABILITY_SESSION_CONFIG.token='foreign'"):
            lua=runtime();lua.execute("function PromoterCapability_ObserverAux(p) "+body+";return ';aux_resource_available=1;' end")
            install(lua)
            with self.assertRaises(Exception):query(lua)
            self.assertEqual(lua.globals().reads,0);lua.execute('restore()')

    def test_counter_failure_and_duplicate_extension_not_success(self):
        lua=runtime();lua.execute("function PromoterProduction_OwnResourceCounterShape_v1(p,r) error('counter failed') end")
        install(lua);message=query(lua)
        self.assertIn('production_own_resource_counter_error_hex=',message)
        self.assertNotIn('production_own_resource_counter_hex=',message)
        lua=runtime();lua.execute("function PromoterCapability_ObserverAux(p) return ';aux_resource_available=1;production_own_resource_counter_hex=00;' end")
        install(lua)
        with self.assertRaises(Exception):query(lua)

    def test_payload_and_aggregate_ack_bounds(self):
        for value in ("string.rep('x',65537)","''",'{}'):
            lua=runtime();lua.execute('function PromoterProduction_OwnResourceCounterShape_v1(p,r) return '+value+' end')
            install(lua)
            with self.assertRaises(Exception):query(lua)
        lua=runtime();lua.execute("function PromoterCapability_ObserverAux(p) return ';aux_resource_available=1;'..string.rep('x',5*1024*1024-25) end")
        install(lua)
        with self.assertRaises(Exception):query(lua)

    def test_reentrant_request_and_restore_identity(self):
        lua=runtime();lua.execute('function PromoterCapability_ObserverAux(p) return PromoterCapability_Execute(fields) end')
        install(lua);message=query(lua)
        self.assertIn('production_own_resource_counter_error_hex=',message);lua.execute('restore()')
        lua=runtime();install(lua);lua.execute('PromoterCapability_ObserverAux=function() end')
        with self.assertRaises(Exception):lua.execute('restore()')

    def test_actual_queue_callback_stack_composes_and_restores(self):
        import test_production_own_queue_callback_v1 as queue_fixture
        lua=queue_fixture.runtime()
        lua.execute('function Stats_ResSpent(p) return {observed=5} end; function Stats_ResGathered(p) return {observed=8} end')
        lua.execute((HERE/'production_own_resource_counter_shape_v1.scar').read_text('utf-8'))
        queue_fixture.install(lua);lua.execute('queue_restore=restore')
        lua.execute((HERE/'production_own_resource_counter_callback_v1.scar').read_text('utf-8'));install(lua)
        message=query(lua)
        self.assertIn('production_own_queue_hex=',message);self.assertIn('production_own_resource_counter_hex=',message)
        lua.execute('restore();queue_restore()')
        self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute and PromoterCapability_ObserverAux==original_aux'))


if __name__=='__main__':unittest.main()
