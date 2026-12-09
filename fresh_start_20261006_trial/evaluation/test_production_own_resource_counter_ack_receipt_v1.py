"""Offline full ACK consistency fixtures; no OS or native identity proof."""
import copy
import hashlib
import json
import unittest
from . import test_production_own_queue_ack_receipt_v2 as queue_fixture
from .production_own_resource_counter_ack_receipt_v1 import (
    decode_owned_resource_counter_ack, decode_owned_resource_counter_sequence)


def add_counter(row, bindings):
    row=copy.deepcopy(row);seq=row['request_sequence'];start=13+seq-10
    def sample(name,before,after):
        return dict(getter=name,getter_ok=True,clock_before=before,clock_after=after,
                    sampling_is_atomic=False,error=None,shape=dict(return_type='table',fields=[],
                    component_semantics='UNKNOWN',opaque_return=False))
    p=dict(schema='owned_resource_counter_shape_v1',diagnostic_only=True,owner=1003,
           token=bindings['token'],source_sha256=bindings['source_sha256'],completed_sequence=seq,
           spent=sample('Stats_ResSpent',start,start+.1),gathered=sample('Stats_ResGathered',start+.1,start+.2),
           component_semantics='UNKNOWN',command_specific_debit='UNKNOWN',
           refund_and_concurrent_spending_attribution='UNKNOWN',native_capability_verified=False)
    raw=row['raw'].rstrip(b'\r\n')+b';production_own_resource_counter_schema=owned_resource_counter_shape_v1;production_own_resource_counter_hex='+json.dumps(p).encode().hex().encode()+b'\r\n'
    row.update(raw=raw,original_ack_file_sha256=hashlib.sha256(raw).hexdigest());return row


class CounterACKTests(unittest.TestCase):
    def setUp(self):
        q=queue_fixture.CompleteACKFixtures();q.setUp();self.bindings=q.bindings
        self.records=[add_counter(r,self.bindings) for r in q.records]

    def decode(self, records=None):
        return decode_owned_resource_counter_sequence(self.records if records is None else records,**self.bindings)

    def change(self,index,old,new):
        rows=copy.deepcopy(self.records);r=rows[index];r['raw']=r['raw'].replace(old,new)
        r['original_ack_file_sha256']=hashlib.sha256(r['raw']).hexdigest();return rows

    def payload_change(self,index,mutate):
        raw=self.records[index]['raw'];encoded=raw.split(b'production_own_resource_counter_hex=',1)[1].rstrip(b'\r\n')
        p=json.loads(bytes.fromhex(encoded.decode()));mutate(p)
        return self.change(index,encoded,json.dumps(p).encode().hex().encode())

    def test_original_ack_and_counter_bytes_preserved_unknown(self):
        value=self.decode()
        for cb,r in zip(value['callbacks'],self.records):
            cost=cb['complete_queue_ACK_receipt']['complete_cost_ACK_receipt']
            self.assertEqual(bytes.fromhex(cost['original_ack_file_hex']),r['raw'])
            self.assertFalse(cb['native_authentication_verified_by_codec'])
        self.assertEqual(value['command_specific_debit'],'UNKNOWN');self.assertFalse(value['atomic_snapshot'])
        self.assertIsNone(value['final_callback_later_clock_bound'])

    def test_counter_required_at_each_position(self):
        for index in range(3):
            rows=copy.deepcopy(self.records);r=rows[index];r['raw']=r['raw'].split(b';production_own_resource_counter_schema=')[0]
            r['original_ack_file_sha256']=hashlib.sha256(r['raw']).hexdigest()
            with self.assertRaises(ValueError):self.decode(rows)

    def test_binding_and_semantic_promotion_rejected(self):
        for field,value in [('owner',1001),('token','foreign'),('completed_sequence',99),
                            ('source_sha256','f'*64),('command_specific_debit','PROVEN'),
                            ('native_capability_verified',True)]:
            for index in (0,2):
                with self.assertRaises(ValueError):
                    self.decode(self.payload_change(index,lambda p:p.update({field:value})))

    def test_queue_before_spent_and_counter_before_next_callback(self):
        with self.assertRaises(ValueError):
            self.decode(self.payload_change(0,lambda p:p['spent'].update(clock_before=12.8)))
        with self.assertRaises(ValueError):
            self.decode(self.payload_change(0,lambda p:p['gathered'].update(clock_after=13.6)))

    def test_any_diagnostic_failure_marker_wins_even_empty(self):
        for index in range(3):
            for key in ('production_own_resource_counter_error_hex','production_future_error_hex',
                        'production_cost_future_error_hex','production_own_queue_future_error_hex'):
                for value in ('','626164'):
                    rows=copy.deepcopy(self.records);r=rows[index]
                    r['raw']=r['raw'].rstrip(b'\r\n')+(';'+key+'='+value+'\r\n').encode()
                    r['original_ack_file_sha256']=hashlib.sha256(r['raw']).hexdigest()
                    with self.assertRaises(ValueError):self.decode(rows)
                    with self.assertRaises(ValueError):decode_owned_resource_counter_ack(**r,**self.bindings)

    def test_duplicate_and_noncanonical_hex(self):
        raw=self.records[0]['raw'];encoded=raw.split(b'production_own_resource_counter_hex=')[1].rstrip(b'\r\n')
        for new in (b'0',b'FF',b'zz',b'00'*65537):
            with self.assertRaises(ValueError):self.decode(self.change(0,encoded,new))
        rows=copy.deepcopy(self.records);r=rows[0];r['raw']=raw.rstrip(b'\r\n')+b';production_own_resource_counter_hex=00'
        r['original_ack_file_sha256']=hashlib.sha256(r['raw']).hexdigest()
        with self.assertRaises(ValueError):self.decode(rows)

    def test_duplicate_payload_field_and_unknown_extension(self):
        raw=self.records[0]['raw'];encoded=raw.split(b'production_own_resource_counter_hex=')[1].rstrip(b'\r\n')
        p=bytes.fromhex(encoded.decode()).replace(b'{',b'{"owner":1003,',1)
        with self.assertRaises(ValueError):self.decode(self.change(0,encoded,p.hex().encode()))
        with self.assertRaises(ValueError):self.decode(self.payload_change(0,lambda p:p.update(extra=1)))

    def test_base_controlled_roles_and_original_sha_still_required(self):
        for index in range(3):
            with self.assertRaises(ValueError):
                self.decode(self.change(index,b'aux_resource_player_ai_enabled=0',b'aux_resource_player_ai_enabled=1'))
        rows=copy.deepcopy(self.records);rows[2]['original_ack_file_sha256']='f'*64
        with self.assertRaises(ValueError):self.decode(rows)

    def test_single_line_original_envelope_and_sequence_required(self):
        for rows in (self.change(0,b'10|ok|',b'10|error|'),self.change(0,b'\r\n',b'\r\nextra\n'),self.records[::-1]):
            with self.assertRaises(ValueError):self.decode(rows)

    def test_failed_getter_stays_unknown_full_ack(self):
        rows=self.payload_change(1,lambda p:p['spent'].update(getter_ok=False,shape=None,error='missing getter'))
        result=self.decode(rows)
        self.assertFalse(result['callbacks'][1]['resource_counter_payload_receipt']['payload']['spent']['getter_ok'])
        self.assertEqual(result['command_specific_debit'],'UNKNOWN')

    def test_actual_lua_callback_hex_inside_original_full_ack(self):
        from ..scar import test_production_own_resource_counter_callback_v1 as callback_fixture
        lua=callback_fixture.runtime();g=lua.globals();g.clock=13
        g.PROMOTER_CAPABILITY_SESSION_CONFIG.token=self.bindings['token']
        g.options.source_sha256=self.bindings['source_sha256'];g.fields[1]=self.records[0]['request_sequence']
        callback_fixture.install(lua);message=callback_fixture.query(lua)
        fields=dict(x.split('=',1) for x in message.split(';') if x)
        generated=fields['production_own_resource_counter_hex'].encode()
        old=self.records[0]['raw'].split(b'production_own_resource_counter_hex=')[1].rstrip(b'\r\n')
        rows=self.change(0,old,generated);result=self.decode(rows)
        receipt=result['callbacks'][0]['resource_counter_payload_receipt']
        self.assertEqual(receipt['original_payload_hex'].encode(),generated)
        self.assertEqual(bytes.fromhex(result['callbacks'][0]['complete_queue_ACK_receipt']['complete_cost_ACK_receipt']['original_ack_file_hex']),rows[0]['raw'])
        lua.execute('restore()')


if __name__=='__main__':unittest.main()
