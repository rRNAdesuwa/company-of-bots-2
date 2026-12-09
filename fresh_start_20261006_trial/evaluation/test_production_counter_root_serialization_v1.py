"""Offline aggregate byte-cap tests, including the composed three-ACK receipt."""
import copy
import hashlib
import json
import unittest
from .production_counter_root_serialization_v1 import (
    encode_bounded_json, encode_counter_diagnostic_root, MAX_ROOT_BYTES, MAX_ACK_BYTES)
from . import test_production_own_resource_counter_ack_receipt_v1 as fixtures


class RootSerializationTests(unittest.TestCase):
    def fixture(self):
        f=fixtures.CounterACKTests();f.setUp();return f

    def test_three_full_ack_repetitions_counted_and_original_bytes_retained(self):
        f=self.fixture();out=encode_counter_diagnostic_root(f.records,context={},**f.bindings)
        raw=out['serialized_root_bytes'];value=json.loads(raw)
        self.assertEqual(len(raw),out['serialized_root_byte_count'])
        self.assertEqual(hashlib.sha256(raw).hexdigest(),out['serialized_root_sha256'])
        self.assertLessEqual(len(raw),MAX_ROOT_BYTES)
        for row,cb in zip(f.records,value['complete_receipt']['callbacks']):
            cost=cb['complete_queue_ACK_receipt']['complete_cost_ACK_receipt']
            self.assertEqual(bytes.fromhex(cost['original_ack_file_hex']),row['raw'])
            self.assertGreaterEqual(raw.count(cost['original_ack_file_hex'].encode()),3)
        self.assertFalse(value['native_authentication_verified'])
        self.assertEqual(value['command_specific_debit'],'UNKNOWN')

    def test_exact_final_newline_boundary(self):
        raw=encode_bounded_json({'x':'abc'})
        self.assertEqual(encode_bounded_json({'x':'abc'},max_bytes=len(raw)),raw)
        with self.assertRaises(ValueError):encode_bounded_json({'x':'abc'},max_bytes=len(raw)-1)

    def test_escaped_unicode_count_is_serialized_ascii_bytes(self):
        value={'x':'\u4e2d\n"\\'};raw=encode_bounded_json(value)
        self.assertEqual(json.loads(raw),value);self.assertIn(b'\\u4e2d',raw)
        with self.assertRaises(ValueError):encode_bounded_json(value,max_bytes=len(raw)-1)

    def test_nonfinite_and_cycles_are_refused(self):
        for v in (float('nan'),float('inf'),float('-inf')):
            with self.assertRaises(ValueError):encode_bounded_json({'x':v})
        v=[];v.append(v)
        with self.assertRaises(ValueError):encode_bounded_json(v)

    def test_budget_cannot_be_relaxed(self):
        for cap in (MAX_ROOT_BYTES+1,True,0,-1):
            with self.assertRaises(ValueError):encode_bounded_json({},max_bytes=cap)

    def test_key_coercion_unsupported_types_and_deep_nesting_refused(self):
        for value in ({1:'a','1':'b'},{'x':b'opaque'},{'x':object()}):
            with self.assertRaises(ValueError):encode_bounded_json(value)
        value={}
        for unused in range(65):value={'next':value}
        with self.assertRaises(ValueError):encode_bounded_json(value)

    def test_all_three_original_input_caps_and_cardinality_enforced(self):
        f=self.fixture()
        for records in (f.records[:2],f.records+f.records[:1],tuple(f.records)):
            with self.assertRaises(ValueError):encode_counter_diagnostic_root(records,context={},**f.bindings)
        for index in range(3):
            rows=copy.deepcopy(f.records);rows[index]['raw']=b'x'*(MAX_ACK_BYTES+1)
            with self.assertRaises(ValueError):encode_counter_diagnostic_root(rows,context={},**f.bindings)

    def test_aggregate_64mib_overflow_from_context_is_refused(self):
        f=self.fixture()
        with self.assertRaises(ValueError):
            encode_counter_diagnostic_root(f.records,context={'bounded_failure_fixture':'x'*MAX_ROOT_BYTES},**f.bindings)

    def test_original_ack_failure_and_sha_guards_remain(self):
        f=self.fixture();rows=copy.deepcopy(f.records);rows[1]['original_ack_file_sha256']='f'*64
        with self.assertRaises(ValueError):encode_counter_diagnostic_root(rows,context={},**f.bindings)


if __name__=='__main__':unittest.main()
