"""Offline Lua 5.1 callback fixtures, not an engine or deployment test."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
from test_production_cost_shape_probe_v1 import runtime

SOURCE = Path(__file__).with_name('production_cost_shape_callback_candidate_v2.scar')


def callback_runtime():
    lua = runtime()
    lua.execute('''
        base_calls=0;fail_base=false;base_aux_available=true
        function PromoterCapability_ObserverAux(p)
            if base_aux_available then return ';aux_resource_available=1;aux_observer_id=1003;' end
            return ';aux_available=0;aux_resource_available=0;'
        end
        function PromoterCapability_Execute(fields)
            base_calls=base_calls+1
            if fail_base then error('fixture-base-error') end
            if fields[2]=='GET_VISIBILITY' then
                return true,PromoterCapability_ObserverAux(model)
            end
            return true,'unrelated'
        end
        original_execute=PromoterCapability_Execute;original_aux=PromoterCapability_ObserverAux
        fields={10,'GET_VISIBILITY',0,0,0,0,0,1003}
        options={diagnostic_only=true,source_sha256=string.rep('a',64),
            blueprints={'t_34_76_squad_mp'}}
    ''')
    lua.execute(SOURCE.read_text(encoding='utf-8'))
    return lua


def install(lua):
    lua.execute('restore=PromoterProduction_InstallCostShapeCallbackCandidate_v2(options)')


class CallbackTests(unittest.TestCase):
    def test_load_and_install_do_not_query_and_restore_original_identity(self):
        lua = callback_runtime()
        self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute'))
        install(lua)
        self.assertEqual(lua.globals().reads, 0)
        lua.execute('restore()')
        self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute and PromoterCapability_ObserverAux==original_aux'))

    def test_scoped_raw_hex_preserves_exact_owner_sequence_token_and_unknown(self):
        lua = callback_runtime(); install(lua)
        ok, message = lua.globals().PromoterCapability_Execute(lua.globals().fields)
        self.assertTrue(ok)
        fields = dict(x.split('=', 1) for x in message.split(';') if x)
        raw = bytes.fromhex(fields['production_cost_shape_hex'])
        value = json.loads(raw)
        self.assertEqual((value['owner'], value['completed_sequence'], value['token']), (1003, 10, 'fixture-episode'))
        self.assertFalse(value['availability_proven'])
        self.assertFalse(value['items'][0]['production_available'])
        self.assertEqual(lua.globals().cost_calls, 1)

    def test_other_command_and_unavailable_base_never_query(self):
        lua = callback_runtime(); install(lua)
        lua.execute("fields[2]='OTHER'")
        self.assertEqual(lua.globals().PromoterCapability_Execute(lua.globals().fields), (True, 'unrelated'))
        lua.execute("fields[2]='GET_VISIBILITY';base_aux_available=false")
        ok, message = lua.globals().PromoterCapability_Execute(lua.globals().fields)
        self.assertTrue(ok); self.assertNotIn('production_cost_shape_hex', message)
        self.assertEqual(lua.globals().reads, 0)

    def test_unscoped_and_invalid_request_fail_before_queries(self):
        for expression in ('fields[1]=0', 'fields[1]=0/0', 'fields[8]=math.huge', "PROMOTER_CAPABILITY_SESSION_CONFIG.token='bad;token'"):
            lua = callback_runtime(); install(lua); lua.execute(expression)
            with self.subTest(expression=expression), self.assertRaises(Exception):
                lua.globals().PromoterCapability_Execute(lua.globals().fields)
            self.assertEqual(lua.globals().reads, 0)
            lua.execute('restore()')
        lua = callback_runtime(); install(lua)
        with self.assertRaises(Exception): lua.globals().PromoterCapability_ObserverAux(lua.globals().model)
        self.assertEqual(lua.globals().reads, 0)

    def test_base_error_clears_scope_and_allows_exact_restore(self):
        lua = callback_runtime(); install(lua); lua.execute('fail_base=true')
        with self.assertRaises(Exception): lua.globals().PromoterCapability_Execute(lua.globals().fields)
        lua.execute('restore()')
        self.assertTrue(lua.eval('PromoterCapability_Execute==original_execute'))

    def test_foreign_owner_or_role_never_publishes_shape(self):
        for expression in ('fields[8]=1001', 'model.ai=true', 'model.enabled=true'):
            lua = callback_runtime(); install(lua); lua.execute(expression)
            with self.subTest(expression=expression), self.assertRaises(Exception):
                lua.globals().PromoterCapability_Execute(lua.globals().fields)
            self.assertEqual(lua.globals().cost_calls, 0)
            lua.execute('restore()')

    def test_frozen_options_and_double_install_guard(self):
        lua = callback_runtime(); install(lua)
        lua.execute("options.source_sha256='bad';options.blueprints[1]='enemy'")
        _, message = lua.globals().PromoterCapability_Execute(lua.globals().fields)
        fields = dict(x.split('=', 1) for x in message.split(';') if x)
        value = json.loads(bytes.fromhex(fields['production_cost_shape_hex']))
        self.assertEqual(value['source_sha256'], 'a' * 64)
        self.assertEqual(value['items'][0]['blueprint'], 't_34_76_squad_mp')
        lua.execute("options.source_sha256=string.rep('a',64)")
        with self.assertRaises(Exception): lua.globals().PromoterProduction_InstallCostShapeCallbackCandidate_v2(lua.globals().options)

    def test_restore_refuses_to_overwrite_another_installed_function(self):
        lua = callback_runtime(); install(lua)
        lua.execute('other=function() return false end;PromoterCapability_Execute=other')
        with self.assertRaises(Exception): lua.globals().restore()
        self.assertTrue(lua.eval('PromoterCapability_Execute==other'))


class FailureReceiptTests(unittest.TestCase):
    def test_probe_error_retains_exact_successful_base_without_publishing_shape(self):
        lua=callback_runtime()
        lua.execute("PromoterProduction_CostShapeProbe_v1=function() error('actual-own-getter-failure') end")
        install(lua);ok,message=lua.globals().PromoterCapability_Execute(lua.globals().fields)
        self.assertTrue(ok);self.assertTrue(message.startswith(';aux_resource_available=1;aux_observer_id=1003;'))
        self.assertNotIn('production_cost_shape_hex',message)
        fields=dict(x.split('=',1)for x in message.split(';')if x)
        self.assertIn('actual-own-getter-failure',bytes.fromhex(fields['production_cost_probe_error_hex']).decode())
        lua.execute('restore()')
    def test_base_error_stays_unavailable_and_cost_not_queried(self):
        lua=callback_runtime();lua.execute("PromoterCapability_ObserverAux=function() error('base-error') end")
        install(lua);ok,message=lua.globals().PromoterCapability_Execute(lua.globals().fields)
        self.assertTrue(ok);self.assertTrue(message.startswith(';aux_available=0;'))
        self.assertNotIn('production_cost_shape_hex',message);self.assertEqual(lua.globals().cost_calls,0)
        fields=dict(x.split('=',1)for x in message.split(';')if x)
        self.assertIn('base-error',bytes.fromhex(fields['production_cost_base_error_hex']).decode())
        lua.execute('restore()')
    def test_error_receipt_is_bounded(self):
        lua=callback_runtime();lua.execute("PromoterProduction_CostShapeProbe_v1=function() error(string.rep('x',10000)) end")
        install(lua);ok,message=lua.globals().PromoterCapability_Execute(lua.globals().fields)
        fields=dict(x.split('=',1)for x in message.split(';')if x)
        self.assertLessEqual(len(fields['production_cost_probe_error_hex']),1024)

if __name__ == '__main__':
    unittest.main()
