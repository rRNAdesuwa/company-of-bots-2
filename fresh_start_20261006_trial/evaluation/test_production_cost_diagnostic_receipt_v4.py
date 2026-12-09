"""Root offline callback fixtures; no native/game authentication proof."""
import copy
import hashlib
import json
import unittest
from .test_production_cost_diagnostic_receipt_v3 import DiagnosticEnvelopeTests
from .production_cost_diagnostic_receipt_v4 import decode_callback_sequence


class CallbackSequenceTests(unittest.TestCase):
    def setUp(self):
        fixture=DiagnosticEnvelopeTests();fixture.setUp()
        self.bindings={key:fixture.bindings[key] for key in
            ('source_sha256','owner','token','blueprints','native_pid','native_create_time')}
        self.records=[]
        for index in range(3):
            fields=dict(item.split(b'=',1) for item in fixture.message.split(b';') if item)
            payload=json.loads(bytes.fromhex(fields[b'production_cost_shape_hex'].decode()))
            payload['game_time']=12.75+index
            payload['completed_sequence']=10+index
            fields[b'production_cost_shape_hex']=json.dumps(payload).encode().hex().encode()
            fields[b'aux_resource_callback_sequence']=str(10+index).encode()
            fields[b'aux_game_time']=fields[b'aux_resource_callback_game_time']=str(12.5+index).encode()
            raw=str(10+index).encode()+b'|ok|'+b';'.join(k+b'='+v for k,v in fields.items())+b'\r\n'
            self.records.append(dict(raw=raw,original_ack_file_sha256=hashlib.sha256(raw).hexdigest(),
                request_sequence=10+index,query_started_tick=100+index*2,
                query_completed_tick=101+index*2))

    def decode(self, records=None, **bindings):
        return decode_callback_sequence(self.records if records is None else records,
                                        **dict(self.bindings,**bindings))

    def changed(self,index,old,new):
        records=copy.deepcopy(self.records)
        records[index]['raw']=records[index]['raw'].replace(old,new)
        records[index]['original_ack_file_sha256']=hashlib.sha256(records[index]['raw']).hexdigest()
        return records

    def test_every_complete_ack_preserved_and_no_external_clock_claim(self):
        r=self.decode()
        for row, original in zip(r['callbacks'],self.records):
            self.assertEqual(bytes.fromhex(row['original_ack_file_hex']),original['raw'])
            self.assertIsNone(row['external_query_start_game_time'])
            self.assertIsNone(row['external_query_complete_game_time'])
            self.assertFalse(row['native_authentication_verified_by_codec'])
        self.assertEqual(r['selected_native_callback_clock_window'],[12.75,14.5])
        self.assertIsNone(r['last_callback_later_clock_bound'])
        self.assertFalse(r['training_eligible']);self.assertFalse(r['availability_proven'])
        self.assertIsNone(r['action_tick'])

    def test_every_outer_callback_token_validated(self):
        token=self.bindings['token'].encode()
        for index in (0,2):
            with self.subTest(index=index),self.assertRaises(ValueError):
                self.decode(self.changed(index,b'aux_resource_callback_token='+token,
                                         b'aux_resource_callback_token=foreign'))

    def test_every_outer_source_shape_validated(self):
        for index in (0,2):
            records=copy.deepcopy(self.records)
            raw=records[index]['raw'];fields=dict(x.split(b'=',1) for x in raw.split(b'|',2)[2].strip().split(b';'))
            old=fields[b'production_cost_shape_hex']
            payload=json.loads(bytes.fromhex(old.decode()));payload['source_sha256']='f'*64
            with self.subTest(index=index),self.assertRaises(ValueError):
                self.decode(self.changed(index,old,json.dumps(payload).encode().hex().encode()))

    def test_every_outer_role_validated(self):
        for index in (0,2):
            with self.subTest(index=index),self.assertRaises(ValueError):
                self.decode(self.changed(index,b'aux_resource_player_ai_enabled=0',
                                         b'aux_resource_player_ai_enabled=1'))

    def test_middle_clock_not_bracketed_by_unvalidated_ack(self):
        with self.assertRaises(ValueError):
            self.decode(self.changed(2,b'aux_game_time=14.5',b'aux_game_time=13.5'))

    def test_consecutive_sequences_and_external_tick_windows_required(self):
        for change in ('sequence','tick'):
            records=copy.deepcopy(self.records)
            if change=='sequence':records[1]['request_sequence']=13
            else:records[1]['query_started_tick']=100
            with self.subTest(change=change),self.assertRaises(ValueError):self.decode(records)

    def test_whole_file_sha_rechecked(self):
        records=copy.deepcopy(self.records);records[0]['original_ack_file_sha256']='f'*64
        with self.assertRaises(ValueError):self.decode(records)

    def test_outer_envelope_rejected_status_and_multiple_lines(self):
        for old,new in ((b'10|ok|',b'10|error|'),(b'\r\n',b'\r\nextra\n')):
            with self.subTest(new=new),self.assertRaises(ValueError):self.decode(self.changed(0,old,new))

    def test_native_callback_clocks_reject_regression(self):
        with self.assertRaises(ValueError):
            self.decode(self.changed(1,b'13.5',b'12.5'))

    def test_zero_or_nonfinite_external_identity_rejected(self):
        for bindings in (dict(native_pid=True),dict(native_create_time=float('inf'))):
            with self.subTest(bindings=bindings),self.assertRaises(ValueError):self.decode(**bindings)

    def test_no_fourth_or_missing_callback_or_unknown_fields(self):
        for records in (self.records[:2],self.records+self.records[:1]):
            with self.assertRaises(ValueError):self.decode(records)
        records=copy.deepcopy(self.records);records[1]['authenticated_native_clock']=True
        with self.assertRaises(ValueError):self.decode(records)

    def test_bounds_and_original_BOM_preservation(self):
        records=self.changed(0,b'10|ok|',b'\xef\xbb\xbf10|ok|')
        r=self.decode(records)
        self.assertEqual(bytes.fromhex(r['callbacks'][0]['original_ack_file_hex']),records[0]['raw'])
        records=copy.deepcopy(self.records);records[0]['raw']=b'x'*(5*1024**2+1)
        records[0]['original_ack_file_sha256']=hashlib.sha256(records[0]['raw']).hexdigest()
        with self.assertRaises(ValueError):self.decode(records)


if __name__=='__main__':unittest.main()
