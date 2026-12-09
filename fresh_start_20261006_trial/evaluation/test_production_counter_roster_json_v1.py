"""Actual parsed roster representation through strict encoder and exact publisher."""
import copy,json,math,unittest
from dataclasses import asdict,replace
from promoter_coh2.session_observer import SessionObserverEvidence
from .production_counter_roster_json_v1 import observer_evidence_json
from .production_counter_root_serialization_v1 import _validate_json
from . import test_production_counter_callback_transport_v1 as original

def evidence(players=()):
    return SessionObserverEvidence(token='fixture-token',sequence=78,mode='trial',mode_ready=True,
        ticket_target=500,initial_tickers=(500,500,None),tickers=(500,497,None),winner_zero_based=None,
        starting_resources='standard',starting_positions='fixed',fog_of_war='on',players=tuple(players),
        read_only_observer=False,outbound_query_commands=0,outbound_game_command_attempts=0,
        outbound_game_commands_executed=0,status_path='offline roster',mtime=1.)

class RosterJSONTests(unittest.TestCase):
    def test_actual_asdict_tuple_refusal_then_exact_json_equivalence(self):
        row=evidence([dict(player_id=1003)])
        with self.assertRaisesRegex(ValueError,'root JSON primitive/list/object only'):_validate_json(asdict(row))
        normalized=observer_evidence_json(row)
        self.assertEqual(normalized,json.loads(json.dumps(asdict(row))))
        self.assertEqual(set(normalized),set(asdict(row)))
        self.assertTrue(all(type(normalized[n]) is list for n in ('players','initial_tickers','tickers')))
        self.assertTrue(all(type(getattr(row,n)) is tuple for n in ('players','initial_tickers','tickers')))
    def test_unknown_nested_tuple_rejected(self):
        with self.assertRaises(ValueError):observer_evidence_json(evidence([dict(unknown_tuple=(1,2))]))
    def test_nonfinite_scalar_rejected(self):
        with self.assertRaises(ValueError):json.dumps(observer_evidence_json(replace(evidence(),mtime=math.nan)),allow_nan=False)
    def test_nonoriginal_object_rejected(self):
        with self.assertRaises(ValueError):observer_evidence_json(asdict(evidence()))
    def test_eight_slot_bound_and_exact_collection_types(self):
        for row in (replace(evidence(),players=tuple({} for _ in range(9))),replace(evidence(),tickers=[500])):
            with self.assertRaises(ValueError):observer_evidence_json(row)
    def test_deep_or_nonstring_player_fields_rejected(self):
        for player in ({1:'foreign'},dict(opaque=object())):
            with self.assertRaises(ValueError):observer_evidence_json(evidence([player]))
    def test_actual_dataclass_roster_to_complete_exact_three_ack_root(self):
        fixture=original.CounterTransportTests();fixture.setUpClass();fixture.setUp()
        row=evidence(copy.deepcopy(fixture.f.rows))
        def roles():
            return dict(evidence=row,registered_token=fixture.f.wire.bindings['token'],
                parsed_evidence=observer_evidence_json(row),original_observer_file=dict(original_same_FD_SHARE7_stable=True))
        result=fixture.publish(observe_roles=roles)
        raw=(fixture.run/'COUNTER_RECEIPT.json').read_bytes();root=json.loads(raw)
        self.assertEqual(len(fixture.f.events),3)
        for roster in root['context']['original_rosters']:
            self.assertEqual(roster['parsed_evidence'],json.loads(json.dumps(asdict(row))))
        import hashlib
        self.assertEqual(hashlib.sha256(raw).hexdigest(),result['reference']['sha256'])
        self.assertFalse(root['native_authentication_verified'])
        self.assertEqual(root['producer_spawn_causation'],'UNKNOWN')
        for callback,wire in zip(root['complete_receipt']['callbacks'],fixture.f.wire.records):
            self.assertEqual(bytes.fromhex(callback['complete_queue_ACK_receipt']['complete_cost_ACK_receipt']['original_ack_file_hex']),wire['raw'])
