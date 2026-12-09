"""Offline full ACK integration fixtures; no OS or native identity proof."""
import copy
import hashlib
import json
import unittest
from . import test_production_cost_diagnostic_receipt_v4 as cost_fixture
from .production_own_queue_ack_receipt_v2 import decode_owned_queue_ack, decode_owned_queue_sequence


def add_queue(record, bindings, **changes):
    row=copy.deepcopy(record)
    value=dict(schema='owned_production_queue_census_v2',diagnostic_only=True,atomic_snapshot=False,
        availability_proven=False,producer_spawn_causation='UNKNOWN',new_id_is_birth_proof=False,
        absence_is_loss_proof=False,owner=1003,token=bindings['token'],source_sha256=bindings['source_sha256'],
        completed_sequence=row['request_sequence'],sample_start_game_seconds=12.8+row['request_sequence']-10,
        sample_complete_game_seconds=12.9+row['request_sequence']-10,entity_count=0,squad_count=0,
        producers=[],own_squads=[])
    value.update(changes)
    raw=row['raw'].rstrip(b'\r\n')+b';production_own_queue_schema=owned_production_queue_census_v2;production_own_queue_hex='+json.dumps(value).encode().hex().encode()+b'\r\n'
    row.update(raw=raw,original_ack_file_sha256=hashlib.sha256(raw).hexdigest())
    return row


class CompleteACKFixtures(unittest.TestCase):
    def setUp(self):
        fixture=cost_fixture.CallbackSequenceTests();fixture.setUp()
        self.bindings=fixture.bindings
        self.records=[add_queue(row,self.bindings) for row in fixture.records]

    def decode(self,records=None):
        return decode_owned_queue_sequence(self.records if records is None else records,**self.bindings)

    def changed(self,index,old,new):
        rows=copy.deepcopy(self.records);row=rows[index]
        row['raw']=row['raw'].replace(old,new);row['original_ack_file_sha256']=hashlib.sha256(row['raw']).hexdigest()
        return rows

    def payload_changed(self,index,**changes):
        rows=copy.deepcopy(self.records);row=rows[index]
        encoded=row['raw'].split(b'production_own_queue_hex=',1)[1].rstrip(b'\r\n')
        payload=json.loads(bytes.fromhex(encoded.decode()));payload.update(changes)
        return self.changed(index,encoded,json.dumps(payload).encode().hex().encode())

    def test_all_original_ACK_and_queue_bytes_preserved_unknowns(self):
        value=self.decode()
        for callback,record in zip(value['callbacks'],self.records):
            self.assertEqual(bytes.fromhex(callback['complete_cost_ACK_receipt']['original_ack_file_hex']),record['raw'])
            self.assertFalse(callback['native_authentication_verified_by_codec'])
            self.assertEqual(callback['availability'],'UNKNOWN')
        self.assertFalse(value['atomic_snapshot']);self.assertIsNone(value['external_query_clock'])
        self.assertIsNone(value['final_callback_later_clock_bound'])

    def test_missing_census_cannot_be_validated(self):
        row=self.records[0].copy();row['raw']=row['raw'].split(b';production_own_queue_schema=',1)[0]
        row['original_ack_file_sha256']=hashlib.sha256(row['raw']).hexdigest()
        with self.assertRaises(ValueError):decode_owned_queue_ack(**row,**self.bindings)

    def test_every_outer_queue_token_source_owner_sequence(self):
        for index in (0,2):
            for change in (dict(owner=1001),dict(token='foreign'),dict(source_sha256='f'*64),dict(completed_sequence=99)):
                with self.subTest(index=index,change=change),self.assertRaises(ValueError):
                    self.decode(self.payload_changed(index,**change))

    def test_cost_before_queue_interval_and_next_base_after_completion(self):
        for change in (dict(sample_start_game_seconds=12.6),dict(sample_complete_game_seconds=13.6)):
            with self.assertRaises(ValueError):self.decode(self.payload_changed(0,**change))

    def test_no_semantic_promotion(self):
        for change in (dict(availability_proven=True),dict(atomic_snapshot=True),dict(producer_spawn_causation='PROVEN'),dict(new_id_is_birth_proof=True)):
            with self.assertRaises(ValueError):self.decode(self.payload_changed(1,**change))

    def test_base_controlled_roles_still_required(self):
        for index in (0,1,2):
            with self.assertRaises(ValueError):
                self.decode(self.changed(index,b'aux_resource_player_ai_enabled=0',b'aux_resource_player_ai_enabled=1'))

    def test_original_envelope_whole_SHA_and_single_line_required(self):
        for changed in (self.changed(0,b'10|ok|',b'10|error|'),self.changed(0,b'\r\n',b'\r\nextra\n')):
            with self.assertRaises(ValueError):self.decode(changed)
        rows=copy.deepcopy(self.records);rows[2]['original_ack_file_sha256']='f'*64
        with self.assertRaises(ValueError):self.decode(rows)

    def test_duplicate_hex_key_and_oversize_payload_rejected(self):
        raw=self.records[0]['raw']
        for suffix in (b';production_own_queue_hex=00',b';production_own_queue_hex='+b'00'*262145):
            rows=copy.deepcopy(self.records);rows[0]['raw']=raw.rstrip(b'\r\n')+suffix
            rows[0]['original_ack_file_sha256']=hashlib.sha256(rows[0]['raw']).hexdigest()
            with self.assertRaises(ValueError):self.decode(rows)

    def test_noncanonical_odd_or_upper_hex_rejected(self):
        encoded=self.records[0]['raw'].split(b'production_own_queue_hex=',1)[1].rstrip(b'\r\n')
        for value in (b'0',b'FF',b'zz'):
            with self.assertRaises(ValueError):self.decode(self.changed(0,encoded,value))


    def test_failure_markers_win_at_every_ACK_position_including_empty_hex(self):
        keys=(b'production_own_queue_error_hex',b'production_cost_base_error_hex',
              b'production_cost_probe_error_hex',b'production_own_queue_future_error_hex',
              b'production_cost_future_error_hex')
        for index in range(3):
            for key in keys:
                for encoded in (b'',b'626164'):
                    rows=copy.deepcopy(self.records);row=rows[index]
                    row['raw']=row['raw'].rstrip(b'\r\n')+b';'+key+b'='+encoded+b'\r\n'
                    row['original_ack_file_sha256']=hashlib.sha256(row['raw']).hexdigest()
                    with self.subTest(index=index,key=key,encoded=encoded),self.assertRaises(ValueError):
                        self.decode(rows)
                    with self.assertRaises(ValueError):decode_owned_queue_ack(**row,**self.bindings)

if __name__=='__main__':unittest.main()
