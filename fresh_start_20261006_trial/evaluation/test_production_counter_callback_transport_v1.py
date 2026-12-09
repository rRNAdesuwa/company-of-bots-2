"""Offline channel integration with actual Windows exclusive root publication."""
import copy
import hashlib
import json
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch
from . import production_counter_callback_transport_v1 as t
from . import test_production_diagnostic_callback_transport_v6 as old_fixture
from . import test_production_own_resource_counter_ack_receipt_v1 as counter_fixture
from .production_cost_isolated_runtime_v12 import metadata, DATA
from .production_diagnostic_isolation_v1 import diagnostic_paths


class CounterTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.k=metadata()
        t.PRIVATE_ROOT.mkdir(parents=True,exist_ok=True)
        cls.m.safe_path(t.PRIVATE_ROOT,DATA)

    def setUp(self):
        self.f=old_fixture.TransportSequenceTests();self.f.setUp()
        wire=counter_fixture.CounterACKTests();wire.setUp();self.f.wire=wire
        self.identifier=uuid.uuid4().hex
        self.run=t.PRIVATE_ROOT/self.identifier;self.run.mkdir()
        self.paths=diagnostic_paths(self.identifier,DATA/'diagnostics/production_cost_native_v1'/self.identifier/'run')
        self.f.paths=self.paths
        # Rebind the existing bounded MRO fixture to this private UUID. No game
        # or native process is present; identity and role values are fixture data.
        self.channel=self.f.channel
        self.channel.command_path=self.paths['command'];self.channel.ack_path=self.paths['ack']
        self.channel.runtime_dir=self.paths['command'].parent

    def args(self,**changes):
        stamps=iter([(0,tick)for row in self.f.wire.records for tick in
                     (row['query_started_tick'],row['query_completed_tick'])])
        b=self.f.wire.bindings
        value=dict(token=b['token'],source_sha256=b['source_sha256'],blueprints=b['blueprints'],
            authenticate=lambda:copy.deepcopy(self.f.identity),
            observe_roles=lambda:dict(evidence=SimpleNamespace(players=copy.deepcopy(self.f.rows)),
                registered_token=b['token'],original_observer_file=dict(original_same_FD_SHARE7_stable=True)),
            scalar_stamp=lambda:next(stamps),deadline=20.,monotonic=lambda:10.,raw_reader=self.f.raw_reader)
        value.update(changes);return value

    def publish(self,**changes):
        return t.capture_and_publish_counter_receipt(self.m,self.k,self.run,self.paths,self.channel,**self.args(**changes))

    def test_complete_three_counter_queries_to_exact_actual_root(self):
        result=self.publish();raw=(self.run/'COUNTER_RECEIPT.json').read_bytes()
        self.assertEqual(len(self.f.events),3)
        self.assertEqual(hashlib.sha256(raw).hexdigest(),result['reference']['sha256'])
        value=json.loads(raw)
        for callback,row in zip(value['complete_receipt']['callbacks'],self.f.wire.records):
            self.assertEqual(bytes.fromhex(callback['complete_queue_ACK_receipt']['complete_cost_ACK_receipt']['original_ack_file_hex']),row['raw'])
        self.assertFalse(value['native_authentication_verified'])
        self.assertFalse(value['full_runner_source_closure_verified'])
        self.assertEqual(value['producer_spawn_causation'],'UNKNOWN')
        self.assertTrue(result['reference']['original_same_FD_SHARE7_stable'])

    def test_missing_counter_on_first_ack_stops_before_later_send(self):
        row=self.f.wire.records[0];row['raw']=row['raw'].split(b';production_own_resource_counter_schema=')[0]
        with self.assertRaises(ValueError):self.publish()
        self.assertEqual(len(self.f.events),1)
        self.assertFalse((self.run/'COUNTER_RECEIPT.json').exists())

    def test_foreign_counter_on_last_ack_never_published(self):
        self.f.wire.records=self.f.wire.payload_change(2,lambda p:p.update(owner=1001))
        with self.assertRaises(ValueError):self.publish()
        self.assertEqual(len(self.f.events),3)
        self.assertFalse((self.run/'COUNTER_RECEIPT.json').exists())

    def test_existing_partial_preserved_and_no_query_repeated(self):
        target=self.run/'COUNTER_RECEIPT.json';target.write_bytes(b'partial-preserve')
        with self.assertRaises(ValueError):self.publish()
        self.assertEqual(self.f.events,[]);self.assertEqual(target.read_bytes(),b'partial-preserve')

    def test_foreign_publication_uuid_rejected_before_query(self):
        other=t.PRIVATE_ROOT/uuid.uuid4().hex;other.mkdir()
        with self.assertRaises(ValueError):
            t.capture_and_publish_counter_receipt(self.m,self.k,other,self.paths,self.channel,**self.args())
        self.assertEqual(self.f.events,[])

    def test_root_encoding_budget_consumption_refuses_publication(self):
        clock=[10.];encode=t.encode_counter_diagnostic_root
        def consumed(*args,**kwargs):
            result=encode(*args,**kwargs);clock[0]=20.;return result
        with patch.object(t,'encode_counter_diagnostic_root',side_effect=consumed):
            with self.assertRaises(ValueError):self.publish(monotonic=lambda:clock[0])
        self.assertEqual(len(self.f.events),3)
        self.assertFalse((self.run/'COUNTER_RECEIPT.json').exists())

    def test_original_matched_ack_sha_changed_refused(self):
        def changed(path,*,cap):
            raw,ref=self.f.raw_reader(path,cap=cap);ref['sha256']='f'*64;return raw,ref
        with self.assertRaises(ValueError):self.publish(raw_reader=changed)
        self.assertEqual(len(self.f.events),1)
        self.assertFalse((self.run/'COUNTER_RECEIPT.json').exists())


if __name__=='__main__':unittest.main()
