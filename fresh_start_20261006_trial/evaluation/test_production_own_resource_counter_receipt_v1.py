"""Offline consistency and hostile-payload fixtures; no native execution."""
import copy
import hashlib
import json
import unittest
from .production_own_resource_counter_receipt_v1 import decode_owned_resource_counter_payload


class CounterReceiptTests(unittest.TestCase):
    def payload(self):
        def sample(name, before, after):
            return dict(getter=name, getter_ok=True, clock_before=before, clock_after=after,
                        sampling_is_atomic=False, error=None,
                        shape=dict(return_type='table', opaque_return=False,
                                   component_semantics='UNKNOWN', fields=[
                                       dict(key_type='number', key=0, value_type='number',
                                            value=-3.5, opaque_value=False),
                                       dict(key_type='string', key='opaque', value_type='userdata',
                                            value=None, opaque_value=True)]))
        return dict(schema='owned_resource_counter_shape_v1', diagnostic_only=True,
                    owner=1003, token='fixture_token', completed_sequence=4,
                    source_sha256='a'*64, spent=sample('Stats_ResSpent', 1, 2),
                    gathered=sample('Stats_ResGathered', 2, 3), component_semantics='UNKNOWN',
                    command_specific_debit='UNKNOWN', refund_and_concurrent_spending_attribution='UNKNOWN',
                    native_capability_verified=False)

    def decode_raw(self, raw, **changes):
        bindings = dict(payload_sha256=hashlib.sha256(raw).hexdigest(), owner=1003,
                        token='fixture_token', source_sha256='a'*64, request_sequence=4)
        bindings.update(changes)
        return decode_owned_resource_counter_payload(raw, **bindings)

    def decode(self, value, **changes):
        return self.decode_raw(json.dumps(value, ensure_ascii=True).encode(), **changes)

    def reject(self, value):
        with self.assertRaises(ValueError):
            self.decode(value)

    def test_exact_raw_shape_preserved_unknown(self):
        p = self.payload(); r = self.decode(p)
        self.assertEqual(r['payload'], p)
        self.assertEqual(json.loads(bytes.fromhex(r['original_payload_hex'])), p)
        self.assertFalse(r['native_authentication_verified_by_codec'])
        self.assertEqual(r['command_specific_debit'], 'UNKNOWN')

    def test_getter_failure_and_opaque_returns(self):
        p = self.payload(); s = p['spent']; s.update(getter_ok=False, shape=None, error='missing')
        self.decode(p)
        for kind in ('nil', 'number', 'userdata', 'function', 'thread', 'boolean', 'string'):
            p = self.payload(); p['spent']['shape'].update(return_type=kind, fields=[], opaque_return=True)
            self.decode(p)

    def test_binding_and_typed_boolean_rejected(self):
        for name, value in [('owner', True), ('completed_sequence', 4.0), ('token', 'foreign'),
                            ('source_sha256', 'b'*64), ('diagnostic_only', 1),
                            ('native_capability_verified', True)]:
            p = self.payload(); p[name] = value; self.reject(p)
        with self.assertRaises(ValueError):
            self.decode(self.payload(), payload_sha256='0'*64)

    def test_schema_semantic_promotion_rejected(self):
        for name in ('component_semantics', 'command_specific_debit',
                     'refund_and_concurrent_spending_attribution'):
            p = self.payload(); p[name] = 'VERIFIED'; self.reject(p)
        for target in ('top', 'sample', 'shape', 'field'):
            p = self.payload()
            node = {'top':p, 'sample':p['spent'], 'shape':p['spent']['shape'],
                    'field':p['spent']['shape']['fields'][0]}[target]
            node['extra'] = 1; self.reject(p)

    def test_clock_and_atomicity_rejected(self):
        for value in (True, -1, float('inf'), float('nan'), '1'):
            p = self.payload(); p['spent']['clock_before'] = value; self.reject(p)
        p = self.payload(); p['spent']['clock_after'] = 0; self.reject(p)
        p = self.payload(); p['gathered']['clock_before'] = 1.9; self.reject(p)
        p = self.payload(); p['spent']['sampling_is_atomic'] = True; self.reject(p)

    def test_duplicate_and_nested_json_rejected(self):
        raw = json.dumps(self.payload()).encode()
        with self.assertRaises(ValueError): self.decode_raw(raw.replace(b'{', b'{"owner":1003,', 1))
        with self.assertRaises(ValueError): self.decode_raw(b'['*9 + b'0' + b']'*9)
        with self.assertRaises(ValueError): self.decode_raw(b'\xff')
        with self.assertRaises(ValueError): self.decode_raw(raw[:-1])

    def test_field_count_duplicate_type_and_opaque_guards(self):
        p = self.payload(); f = p['spent']['shape']['fields']; f.append(copy.deepcopy(f[0])); self.reject(p)
        p = self.payload(); p['spent']['shape']['fields'] *= 17; self.reject(p)
        for changes in ({'value':float('inf')}, {'key_type':'boolean','key':1},
                        {'value_type':'number','value':True}, {'opaque_value':True},
                        {'key_type':'table'}, {'value_type':'invalid'}):
            p = self.payload(); p['spent']['shape']['fields'][0].update(changes); self.reject(p)
        p = self.payload(); p['spent']['shape']['fields'][1]['value'] = {}; self.reject(p)
        p = self.payload(); p['spent']['shape']['opaque_return'] = True; self.reject(p)
        p = self.payload(); p['spent']['shape']['return_type'] = 'userdata'; self.reject(p)

    def test_typed_keys_are_distinct_but_numeric_alias_is_duplicate(self):
        p = self.payload(); f = p['spent']['shape']['fields']; f[0]['key'] = 1
        f.append(dict(key_type='boolean', key=True, value_type='boolean', value=False, opaque_value=False))
        self.decode(p)
        f.append(dict(key_type='number', key=1.0, value_type='number', value=0, opaque_value=False))
        self.reject(p)

    def test_string_error_and_byte_caps(self):
        p = self.payload(); p['spent']['shape']['fields'][1]['key'] = 'x'*513; self.reject(p)
        p = self.payload(); p['spent'].update(getter_ok=False, shape=None, error='x'*257); self.reject(p)
        p = self.payload(); p['spent']['shape']['fields'][1]['key'] = '\ud800'; self.reject(p)
        for raw in (b'', b' '*65537):
            with self.assertRaises(ValueError): self.decode_raw(raw)

    def test_actual_lua51_serialization_round_trip(self):
        from ..scar.test_production_own_resource_counter_shape_v1 import runtime
        for mutation in ('', 'Stats_ResSpent=nil',
                         'spent=newproxy(true); gathered={nested={}, fn=function() end}'):
            lua = runtime()
            if mutation:
                lua.execute(mutation)
            g = lua.globals()
            raw = g.PromoterProduction_OwnResourceCounterShape_v1(g.model, g.request).encode('utf-8')
            result = self.decode_raw(raw, token='fixture-episode', request_sequence=7)
            self.assertEqual(result['payload'], json.loads(raw))
            self.assertEqual(bytes.fromhex(result['original_payload_hex']), raw)


if __name__ == '__main__':
    unittest.main()
