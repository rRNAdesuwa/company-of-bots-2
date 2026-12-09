"""Offline private sequence regression with the real shared channel class.

ACK/roster identities are fixtures, not native admissions or authentication.
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid
from . import production_counter_private_sequence_v2 as s
from . import production_diagnostic_callback_transport_v6 as t
from promoter_coh2 import scar_channel


class PrivateSequenceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Path(__file__).resolve().parents[1] / 'audit/private_sequence_offline_fixtures' / uuid.uuid4().hex
        self.fixture.mkdir(parents=True)
        self.data_patch = patch.object(t, 'DATA', self.fixture)
        self.data_patch.start(); self.addCleanup(self.data_patch.stop)
        root = self.fixture / 'diagnostics/production_cost_native_v1' / uuid.uuid4().hex
        self.paths = t.bound_paths(dict(root=root, run=root/'run', instance=root/'instance',
            engine=root/'instance/engine', user=root/'instance/user',
            command=root/'instance/engine/promoter_capability_runtime/command.txt',
            ack=root/'instance/user/__promoter_capability_ack.txt'))
        self.paths['user'].mkdir(parents=True)
        self.paths['engine'].mkdir(parents=True)
        self.identity = dict(pid=123, create_time=123.5)
        self.players = [dict(player_id=1003,team_zero_based=0,race='soviet',human=True,
            ai_is_ai_player=False,ai_enabled=False,ai_difficulty=None),
            dict(player_id=1001,team_zero_based=1,race='german',human=False,
            ai_is_ai_player=True,ai_enabled=True,ai_difficulty=0)]
        self.evidence = SimpleNamespace(players=self.players,token='fixture-token',mode_ready=True,
            sequence=5,read_only_observer=False,outbound_query_commands=0,
            outbound_game_command_attempts=0,outbound_game_commands_executed=0)
        self.seq = s.FreshPrivateSequence(self.paths)
        self.seq.before_bootstrap()
        self.paths['ack'].write_bytes(b'0|ready|Promoter Capability SCAR command bridge v3\n')

    def role(self):
        return dict(evidence=self.evidence,registered_token='fixture-token',
            original_observer_file=dict(original_same_FD_SHARE7_stable=True,fixture_only=True))

    def reader(self,path,*,cap):
        if self.paths['command'].exists():
            # Real base.send has atomically published the actual Lua command.
            command=self.paths['command'].read_text()
            import re
            number=re.search(r'\{\s*(\d+)',command).group(1)
            raw=(number+'|ok|offline fixture\n').encode()
        else:raw=Path(path).read_bytes()
        self.assertLessEqual(len(raw),cap)
        return raw,dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),
            file=dict(bytes=len(raw)),original_same_FD_SHARE7_stable=True,fixture_only=True)

    def bind(self):
        return self.seq.bind(scar_channel,token='fixture-token',authenticate=lambda:dict(self.identity),
            observe_roles=self.role,raw_reader=self.reader)

    def test_real_constructor_epoch_seed_and_private_three_actual_sends(self):
        shared=scar_channel.CapabilityScarChannel(self.paths['engine'],session_token='fixture-token')
        self.assertGreater(shared._sequence,s.MAX_SEQUENCE)
        ch=self.bind();self.assertEqual(ch._sequence,0)
        self.assertGreater(ch.private_sequence_binding['original_constructor_seed'],s.MAX_SEQUENCE)
        for number in (1,2,3):
            ch.begin_ack_query()
            ack=ch.send('GET_VISIBILITY',target_id=1003,blueprint='0.0,0.0,0.0',timeout=.2)
            self.assertEqual(ack.sequence,number);self.assertEqual(ch._sequence,number)
        another=scar_channel.CapabilityScarChannel(self.paths['engine'],session_token='fixture-token')
        self.assertGreater(another._sequence,s.MAX_SEQUENCE)

    def test_positive_ack_refused_without_reset(self):
        raw=b'42|ok|used\n';self.paths['ack'].write_bytes(raw)
        with self.assertRaises(ValueError):self.bind()
        self.assertEqual(self.paths['ack'].read_bytes(),raw)

    def test_used_command_refused_without_removal(self):
        self.paths['command'].parent.mkdir();self.paths['command'].write_bytes(b'used')
        with self.assertRaises(ValueError):self.bind()
        self.assertEqual(self.paths['command'].read_bytes(),b'used')

    def test_duplicate_factory_and_binding_refused(self):
        self.bind()
        with self.assertRaises(ValueError):self.bind()
        with self.assertRaises(ValueError):s.FreshPrivateSequence(self.paths)

    def test_nonzero_original_roster_counters_refused(self):
        self.evidence.outbound_query_commands=1
        with self.assertRaises(ValueError):self.bind()

    def test_registered_token_mismatch_refused(self):
        self.evidence.token='foreign'
        with self.assertRaises(ValueError):self.bind()

    def test_sequence_exhaustion_refused_before_command_creation(self):
        ch=self.bind();ch._sequence=s.MAX_SEQUENCE
        with self.assertRaises(ValueError):ch.send('GET_VISIBILITY',target_id=1003,blueprint='0.0,0.0,0.0',timeout=.2)
        self.assertFalse(self.paths['command'].exists())

    def test_original_get_visibility_only_guard_retained(self):
        ch=self.bind()
        with self.assertRaises(ValueError):ch.send('BUILD_SQUAD',target_id=1003,blueprint='0.0,0.0,0.0',timeout=.2)
        self.assertFalse(self.paths['command'].exists())

    def test_foreign_private_path_refused(self):
        foreign=dict(self.paths,ack=self.fixture/'foreign.txt')
        with self.assertRaises(ValueError):s.FreshPrivateSequence(foreign)

    def test_embedded_readonly_observer_role_refused(self):
        self.evidence.read_only_observer=True
        with self.assertRaises(ValueError):self.bind()
