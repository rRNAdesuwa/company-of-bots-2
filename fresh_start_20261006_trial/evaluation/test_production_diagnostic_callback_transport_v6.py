"""Root offline transport fixtures. No live game or original ACK capture."""
import copy
import hashlib
from types import SimpleNamespace
import unittest
from . import production_diagnostic_callback_transport_v6 as t
from .production_diagnostic_isolation_v1 import diagnostic_paths,DATA
from .test_production_cost_diagnostic_receipt_v4 import CallbackSequenceTests


class TransportSequenceTests(unittest.TestCase):
    def setUp(self):
        self.wire=CallbackSequenceTests();self.wire.setUp()
        self.paths=diagnostic_paths('e'*32,DATA/'diagnostics/production_cost_native_v1'/('e'*32)/'run')
        self.events=[];self.identity=dict(pid=123,create_time=123.5)
        self.rows=[dict(player_id=1003,team_zero_based=0,race='soviet',human=True,
                       ai_is_ai_player=False,ai_enabled=False,ai_difficulty=None),
                   dict(player_id=1001,team_zero_based=1,race='german',human=False,
                       ai_is_ai_player=True,ai_enabled=True,ai_difficulty=0)]
        owner=self
        class Base:
            def __init__(this,root,*,runtime_dir,ack_path,session_token):
                this.runtime_dir=runtime_dir;this.command_path=runtime_dir/'command.txt'
                this.ack_path=ack_path;this.expected_session_token=session_token;this._sequence=9
            def read_ack(this):
                raise AssertionError('retained unbounded ACK reader was reached')
            def send(this,command,**kwargs):
                owner.events.append((command,kwargs));this._sequence+=1
                return this.read_ack()
        self.channel=t.make_channel(self.paths,SimpleNamespace(CapabilityScarChannel=Base),
                                   token=self.wire.bindings['token'],raw_reader=self.raw_reader)

    def raw_reader(self,path,*,cap):
        raw=self.wire.records[self.channel._sequence-10]['raw']
        self.assertLessEqual(len(raw),cap)
        return raw,dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),
                        original_same_FD_SHARE7_stable=True)

    def query(self,**changes):
        stamps=iter([(0,tick)for row in self.wire.records for tick in
                     (row['query_started_tick'],row['query_completed_tick'])])
        bindings=self.wire.bindings
        args=dict(token=bindings['token'],source_sha256=bindings['source_sha256'],
            blueprints=bindings['blueprints'],authenticate=lambda:copy.deepcopy(self.identity),
            observe_roles=lambda:dict(evidence=SimpleNamespace(players=copy.deepcopy(self.rows)),
                registered_token=bindings['token'],original_observer_file=dict(original_same_FD_SHARE7_stable=True)),
            scalar_stamp=lambda:next(stamps),deadline=20.,monotonic=lambda:10.,raw_reader=self.raw_reader)
        args.update(changes)
        return t.query_sequence(self.paths,self.channel,**args)

    def test_bounded_mro_used_before_first_send_and_three_complete_callbacks(self):
        r=self.query()
        self.assertEqual(len(self.events),3)
        self.assertFalse(r['native_authentication_verified_by_component'])
        self.assertFalse(r['native_started_by_component'])
        self.assertEqual(len(r['original_ACK_files']),3)
        for row,original in zip(r['decoded_diagnostic_receipt']['callbacks'],self.wire.records):
            self.assertEqual(bytes.fromhex(row['original_ack_file_hex']),original['raw'])

    def test_foreign_outer_callback_stops_before_later_send(self):
        raw=self.wire.records[0]['raw'].replace(b'aux_resource_player_ai_enabled=0',b'aux_resource_player_ai_enabled=1')
        self.wire.records[0]['raw']=raw
        with self.assertRaises(ValueError):self.query()
        self.assertEqual(len(self.events),1)

    def test_no_production_or_any_other_opcode_allowed(self):
        for command in ('BUILD_SQUAD','PING','GET_RESOURCE'):
            with self.subTest(command=command),self.assertRaises(ValueError):
                self.channel.send(command,target_id=1003,blueprint='0.0,0.0,0.0',timeout=1.)
        self.assertEqual(self.events,[])

    def test_wrong_own_or_missing_argument_rejected_before_send(self):
        for kwargs in (dict(target_id=1001,blueprint='0.0,0.0,0.0',timeout=1.),
                       dict(target_id=1003,blueprint='0.0,0.0,0.0')):
            with self.assertRaises(ValueError):self.channel.send('GET_VISIBILITY',**kwargs)
        self.assertEqual(self.events,[])

    def test_original_matched_ack_changed_after_send_fails(self):
        def changed(path,*,cap):
            raw,ref=self.raw_reader(path,cap=cap);ref['sha256']='f'*64
            return raw,ref
        with self.assertRaises(ValueError):self.query(raw_reader=changed)

    def test_unavailable_or_foreign_original_roster_stops_before_send(self):
        for role in (None,dict(registered_token='foreign',original_observer_file={})):
            with self.assertRaises(ValueError):self.query(observe_roles=lambda:role)
        self.assertEqual(self.events,[])

    def test_actual_native_scalar_state_unknown_or_boolean_tick_rejected(self):
        for stamp in ((1,100),(0,True),(0,-1),(0,100,12.5)):
            with self.subTest(stamp=stamp),self.assertRaises(ValueError):self.query(scalar_stamp=lambda:stamp)
        self.assertEqual(self.events,[])

    def test_expired_private_query_budget_stops_before_send(self):
        with self.assertRaises(ValueError):self.query(deadline=10.)
        self.assertEqual(self.events,[])

    def test_mutated_identity_dictionary_not_accepted_as_same_snapshot(self):
        calls=[0]
        def auth():
            calls[0]+=1
            if calls[0]>1:self.identity['create_time']=999.
            return self.identity
        with self.assertRaises(ValueError):self.query(authenticate=auth)
        self.assertEqual(self.events,[])

    def test_canonical_training_ack_path_and_path_escape_rejected(self):
        for path in (DATA/'instances/lane_06/user/__promoter_capability_ack.txt',
                     self.paths['root']/'user/__promoter_capability_ack.txt'):
            paths=dict(self.paths,ack=path)
            with self.assertRaises(ValueError):t.make_channel(paths,SimpleNamespace(),token='token')

    def test_stale_reads_have_cumulative_byte_and_attempt_caps(self):
        self.channel._sequence=10
        self.channel.begin_ack_query();self.channel._ack_query_remaining=1
        self.channel._raw_reader=lambda path,cap:(b'10|ok|oversized',dict(
            original_same_FD_SHARE7_stable=True,sha256=hashlib.sha256(b'10|ok|oversized').hexdigest()))
        with self.assertRaises(ValueError):self.channel.read_ack()
        self.channel.begin_ack_query();self.channel._ack_query_attempts=256
        with self.assertRaises(ValueError):self.channel.read_ack()

    def test_last_individual_decode_crosses_budget_and_is_rejected(self):
        from unittest.mock import patch
        clock=[10.];count=[0];decode=t.decode_original_ack_file
        def consumed(**kwargs):
            result=decode(**kwargs);count[0]+=1
            if count[0]==3:clock[0]=20.
            return result
        with patch.object(t,'decode_original_ack_file',side_effect=consumed):
            with self.assertRaises(ValueError):self.query(monotonic=lambda:clock[0])
        self.assertEqual(count[0],3)

    def test_final_sequence_reparse_crosses_budget_and_is_rejected(self):
        from unittest.mock import patch
        clock=[10.];decode=t.decode_callback_sequence
        def consumed(*args,**kwargs):
            result=decode(*args,**kwargs);clock[0]=20.;return result
        with patch.object(t,'decode_callback_sequence',side_effect=consumed):
            with self.assertRaises(ValueError):self.query(monotonic=lambda:clock[0])
        self.assertEqual(len(self.events),3)

    def test_sampler_is_private_clone_and_poll_cannot_collect(self):
        class Adapter:
            def bootstrap(self):return EventStateSampler
            def poll(self):return 'collector'
        global EventStateSampler
        EventStateSampler=object()
        a=Adapter();previous=Adapter.bootstrap.__globals__['EventStateSampler']
        t.isolate_sampler(a)
        self.assertIs(Adapter.bootstrap.__globals__['EventStateSampler'],previous)
        self.assertIs(a.bootstrap(),t.NoCollectionSampler)
        with self.assertRaises(RuntimeError):a.poll()


if __name__=='__main__':unittest.main()
