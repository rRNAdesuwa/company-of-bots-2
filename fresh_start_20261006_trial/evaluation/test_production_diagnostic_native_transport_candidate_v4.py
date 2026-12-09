"""Root component fixtures. No game launch, native callback or independent QA."""
import copy
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import uuid

from . import production_diagnostic_native_transport_candidate_v4 as transport
from .production_diagnostic_backend_plan_candidate_v2 import prepare_backend_plan
from . import test_production_diagnostic_backend_plan_candidate_v1 as plan_fixture
from . import test_production_cost_diagnostic_receipt_v3 as wire_fixture

OLD = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')
sys.path.insert(0, str(OLD/'src'))
from promoter_coh2 import native_adapter, lobby
from scar.render_trial_config import render_trial_session_config_lua


class TransportTests(unittest.TestCase):
    def setUp(self):
        fixture = plan_fixture.PlanTests(); fixture.setUp()
        self.plan = prepare_backend_plan(fixture.bundle, fixture.staging)
        self.bundle = copy.deepcopy(fixture.bundle)
        self.bundle['blueprints'] = ['t_34_76_squad_mp']
        self.plan['source_callback_binding_sha256'] = 'a'*64
        self.bundle['diagnostic_sources_sha256'] = 'a'*64
        wire = wire_fixture.DiagnosticEnvelopeTests(); wire.setUp()
        self.raw = wire.raw
        self.identity = dict(pid=123, create_time=123.5, executable=self.plan['instance']['executable'],
            argv=[self.plan['instance']['executable'], '-multiple_instances', '-userdir', self.plan['instance']['user_data']],
            loaded_DLLs_verified=True, OS_process_HANDLE_verified=True)
        self.rows = [dict(player_id=1003, team_zero_based=0, race='soviet', human=True,
                         ai_is_ai_player=False, ai_enabled=False, ai_difficulty=None),
                     dict(player_id=1001, team_zero_based=1, race='german', human=False,
                         ai_is_ai_player=True, ai_enabled=True, ai_difficulty=0)]
        self.events = []
        paths = self.plan['instance']

        class FixtureChannel(transport.BoundedDiagnosticAckReader):
            command_path, ack_path = paths['command'], paths['ack']
            runtime_dir = str(Path(paths['command']).parent)
            _raw_reader = None
            _matched_original_ack_sha256 = None
            expected_session_token = 'fixture-episode'
            _sequence = 9
            def send(this, command, **kwargs):
                self.events.append((command, kwargs)); this._sequence += 1
                this._matched_original_ack_sha256 = hashlib.sha256(self.raw).hexdigest()
                return SimpleNamespace(sequence=this._sequence, message='NOT_ORIGINAL_BYTES')
        self.channel = FixtureChannel()

    def query(self, **changes):
        stamps = iter([(0, 100, 12.), (0, 101, 13.)])
        args = dict(channel=self.channel, token='fixture-episode', authenticate=lambda: copy.deepcopy(self.identity),
            world_stamp=lambda: next(stamps), deadline=20.0, monotonic=lambda: 10.0,
            observe_roles=lambda: dict(actual_roles=transport.normalize_roles(SimpleNamespace(players=self.rows)),
                registered_token='fixture-episode', original_observer_file=dict(original_same_FD_SHARE7_stable=True)),
            raw_reader=lambda path, cap: (self.raw, dict(path=path, sha256=hashlib.sha256(self.raw).hexdigest(),
                original_same_FD_SHARE7_stable=True)))
        args.update(changes)
        return transport.query_OWN_cost_callback(self.plan, self.bundle, **args)

    def test_actual_typed_request_has_only_two_roles_no_replay_or_restart(self):
        r = transport.build_request(self.plan, lobby)
        self.assertEqual(r.validate(), [])
        self.assertEqual([s.controller for s in r.lobby.slots], ['player', 'computer']+['closed']*6)
        self.assertTrue(r.lobby.slots[0].human_control_enabled)
        self.assertEqual(r.lobby.slots[1].difficulty, 'easy')
        self.assertFalse(r.runtime.save_replays)
        self.assertFalse(r.runtime.restart_between_episodes)
        self.assertFalse(r.runtime.show_status_console)

    def test_real_adapter_constructed_but_launch_explicitly_blocked(self):
        a = transport.make_unlaunched_adapter(self.plan, native_adapter, render_trial_session_config_lua)
        self.assertTrue(a.configuration.isolate_game_desktop)
        self.assertFalse(a.configuration.hide_game_window)
        self.assertEqual(a._sessions, {})
        with self.assertRaisesRegex(RuntimeError, 'BLOCKED'): a.launch(None, None)
        with self.assertRaisesRegex(RuntimeError, 'polling'): a.poll(None)

    def test_no_mutation_of_frozen_adapter_renderer_or_sampler_globals(self):
        base = native_adapter.PinnedNativeRuntimeAdapter
        renderer = base._deploy_session_config.__globals__['render_session_config_lua']
        sampler = base.bootstrap.__globals__['EventStateSampler']
        a = transport.make_unlaunched_adapter(self.plan, native_adapter, render_trial_session_config_lua)
        self.assertIs(base._deploy_session_config.__globals__['render_session_config_lua'], renderer)
        self.assertIs(base.bootstrap.__globals__['EventStateSampler'], sampler)
        self.assertIs(a.bootstrap.__globals__['EventStateSampler'], transport.NoCollectionSampler)
        r = transport.build_request(self.plan, lobby)
        transformed = a._deploy_session_config.__globals__['render_session_config_lua'](r, observer_token='fixture-episode')
        self.assertIn('config.trial_model_player_id = 1003', transformed)
        self.assertIn('config.read_only_observer = false', transformed)
        self.assertTrue(renderer(r, observer_token='fixture-episode').startswith('return '))

    def test_no_collection_sampler_creates_nothing_and_rejects_poll(self):
        destination = transport.CODE/'audit'/('NEVER_CREATED_'+uuid.uuid4().hex)
        sampler = transport.NoCollectionSampler(123, destination, scalar_probe=lambda: self.fail('hidden scalar read'))
        self.assertFalse(destination.exists())
        with self.assertRaises(RuntimeError): sampler.poll()

    def test_None_and_legacy_roster_never_resolved_to_default_observer(self):
        for evidence in (None, SimpleNamespace(players=[]), SimpleNamespace(players=[dict(self.rows[0], ai_is_ai_player=None)])):
            with self.subTest(evidence=evidence), self.assertRaises(ValueError): transport.normalize_roles(evidence)

    def test_actual_field_names_normalize_and_wrong_AI_owner_difficulty_fail(self):
        self.assertEqual(transport.normalize_roles(SimpleNamespace(players=self.rows))['players'][0]['id'], 1003)
        for idx, key, value in [(0, 'ai_enabled', True), (0, 'player_id', 1004), (1, 'ai_difficulty', 1), (0, 'human', 1)]:
            rows = copy.deepcopy(self.rows); rows[idx][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): transport.normalize_roles(SimpleNamespace(players=rows))

    def test_interactive_hider_Steam_or_aliased_paths_fail_before_any_query(self):
        for key, value in [('hide_game_window', True), ('launch_via_steam', True), ('user_data_root', str(transport.DATA/'reward_v1'))]:
            p = copy.deepcopy(self.plan); p['adapter_configuration'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): transport.build_request(p, lobby)
        self.assertFalse(self.events)

    def test_explicit_private_ACK_required_before_command(self):
        self.channel.ack_path = str(transport.DATA/'reward_v1'/'ACK.txt')
        with self.assertRaises(ValueError): self.query()
        self.assertFalse(self.events)

    def test_original_wire_not_reconstructed_from_channel_ACK_message(self):
        r = self.query()
        self.assertEqual(r['original_ack_bytes'], self.raw)
        self.assertEqual(bytes.fromhex(r['decoded_diagnostic_receipt']['original_ack_file_hex']), self.raw)
        self.assertFalse(r['decoded_diagnostic_receipt']['availability_proven'])
        self.assertIsNone(r['decoded_diagnostic_receipt']['action_tick'])
        self.assertFalse(r['native_authentication_by_component'])
        self.assertEqual(self.events[0][0], 'GET_VISIBILITY')
        self.assertEqual(self.events[0][1]['target_id'], 1003)
        self.assertLessEqual(self.events[0][1]['timeout'], 5)

    def test_foreign_episode_fails_before_command(self):
        with self.assertRaises(ValueError): self.query(token='another-episode')
        self.assertFalse(self.events)

    def test_unreadable_original_roster_or_enemy_AI_disabled_stops_before_query(self):
        for record in (None, dict(actual_roles={}, registered_token='fixture-episode', original_observer_file={})):
            with self.assertRaises(ValueError): self.query(observe_roles=lambda: record)
        self.rows[1]['ai_enabled'] = False
        with self.assertRaises(ValueError): self.query()
        self.assertFalse(self.events)

    def test_bounded_roster_parser_requires_actual_registered_live_episode(self):
        record = dict(sha256='c'*64, original_same_FD_SHARE7_stable=True,
                      file=dict(last_write_filetime=int((200+11644473600)*10000000)))
        evidence = SimpleNamespace(players=self.rows, token='fixture-episode', sequence=5, mode_ready=True)
        args = dict(token='fixture-episode', minimum_write_time=199, parser=lambda *a, **kw: evidence,
                    raw_reader=lambda path, cap: (b'FIXTURE_ORIGINAL_OBSERVER', record))
        r = transport.read_original_roles(self.plan, **args)
        self.assertEqual(r['actual_roles']['players'][0]['id'], 1003)
        with self.assertRaises(ValueError): transport.read_original_roles(self.plan, **dict(args, minimum_write_time=201))
        evidence.token = 'foreign'
        with self.assertRaises(ValueError): transport.read_original_roles(self.plan, **args)

    def test_native_PID_birth_change_during_ACK_read_rejected(self):
        later = dict(self.identity, create_time=124.0)
        identities = iter([self.identity, later])
        with self.assertRaises(ValueError): self.query(authenticate=lambda: next(identities))

    def test_unknown_HANDLE_or_DLL_proof_rejected_before_query(self):
        for key in ('OS_process_HANDLE_verified', 'loaded_DLLs_verified'):
            identity = dict(self.identity); identity[key] = False
            with self.assertRaises(ValueError): self.query(authenticate=lambda: identity)
        self.assertFalse(self.events)

    def test_unknown_or_ended_native_tick_does_not_submit(self):
        for stamp in [(1, 100, 12.), (0, None, 12.), (0, True, 12.)]:
            with self.assertRaises(ValueError): self.query(world_stamp=lambda: stamp)
        self.assertFalse(self.events)

    def test_regressed_completion_tick_and_expired_budget_fail(self):
        stamps = iter([(0, 100, 12.), (0, 99, 13.)])
        with self.assertRaises(ValueError): self.query(world_stamp=lambda: next(stamps))
        with self.assertRaises(ValueError): self.query(deadline=10)

    def test_unknown_start_clock_rejected_before_command(self):
        for clock in (None, True, -1., float('nan'), float('inf')):
            with self.subTest(clock=clock), self.assertRaises(ValueError):
                self.query(world_stamp=lambda: (0, 100, clock))
        self.assertFalse(self.events)

    def test_completion_clock_regression_and_unknown_fail(self):
        for clock in (11., None, True, float('inf')):
            self.channel._sequence = 9
            stamps = iter([(0, 100, 12.), (0, 101, clock)])
            with self.subTest(clock=clock), self.assertRaises(ValueError):
                self.query(world_stamp=lambda: next(stamps))

    def test_native_callback_outside_observed_clock_window_fails(self):
        for start, end in ((12.6, 13.), (12., 12.4)):
            self.channel._sequence = 9
            stamps = iter([(0, 100, start), (0, 101, end)])
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                self.query(world_stamp=lambda: next(stamps))

    def test_callback_clock_alias_and_provenance_not_taken_from_request(self):
        for old, new in ((b'aux_game_time=12.5', b'aux_game_time=12.6'),
                         (b'aux_resource_clock_units=game_seconds', b'aux_resource_clock_units=ticks'),
                         (b'aux_resource_clock_getter=World_GetGameTime', b'aux_resource_clock_getter=other')):
            self.channel._sequence = 9
            raw = self.raw.replace(old, new)
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.query(raw_reader=lambda path, cap: (raw, dict(path=path,
                    sha256=hashlib.sha256(raw).hexdigest(), original_same_FD_SHARE7_stable=True)))

    def test_observed_clock_preserved_with_exact_original_callback_no_action(self):
        r = self.query()
        receipt = r['decoded_diagnostic_receipt']
        self.assertEqual((r['query_started_game_time'], r['query_completed_game_time']), (12., 13.))
        self.assertEqual(receipt['callback_game_time'], 12.5)
        self.assertEqual(receipt['cost_query_game_time'], 12.5)
        self.assertEqual(receipt['schema'], 'production_cost_diagnostic_receipt_v3')
        self.assertEqual(bytes.fromhex(receipt['original_ack_file_hex']), self.raw)
        self.assertIsNone(receipt['action_tick'])
        self.assertFalse(receipt['availability_proven'])
        self.assertFalse(receipt['native_authentication_verified_by_codec'])

    def bounded_channel(self, raw=None, reader=None):
        wire = self.raw if raw is None else raw
        reader = reader or (lambda path, cap: (wire, dict(sha256=hashlib.sha256(wire).hexdigest(),
                              original_same_FD_SHARE7_stable=True)))
        # Constructor and read_ack only: no real channel send or file write.
        import promoter_coh2.scar_channel as retained
        channel = transport.make_bounded_cost_channel(self.plan, retained,
            token='fixture-episode', raw_reader=reader)
        channel._sequence = 10
        return channel

    def test_real_channel_MRO_replaces_unbounded_parent_reader(self):
        import promoter_coh2.scar_channel as retained
        from unittest.mock import patch
        original = retained.CapabilityScarChannel.read_ack
        channel = self.bounded_channel()
        self.assertIs(channel.read_ack.__func__, transport.BoundedDiagnosticAckReader.read_ack)
        with patch.object(Path, 'read_text', side_effect=AssertionError('unbounded read forbidden')):
            ack = channel.read_ack()
        self.assertEqual(ack.sequence, 10)
        self.assertEqual(channel._matched_original_ack_sha256, hashlib.sha256(self.raw).hexdigest())
        self.assertIs(retained.CapabilityScarChannel.read_ack, original)

    def test_unbounded_foreign_channel_rejected_before_send(self):
        from types import SimpleNamespace
        foreign = SimpleNamespace(**self.channel.__dict__)
        foreign.send = lambda *a, **kw: self.fail('foreign send invoked')
        with self.assertRaises(ValueError): self.query(channel=foreign)
        self.assertFalse(self.events)

    def test_bounded_reader_rejects_multiline_invalid_sequence_and_status(self):
        for raw in (b'9|ok|stale\n'+self.raw, b'01|ok|x', b'0|ok|x', b'1|unexpected|x'):
            with self.subTest(raw=raw[:20]), self.assertRaises(ValueError):
                self.bounded_channel(raw).read_ack()

    def test_stale_ACK_charges_cumulative_bytes_and_never_matches(self):
        raw = b'9|ok|'+b'x'*(4*1024*1024-5)
        channel = self.bounded_channel(raw)
        for _ in range(4):
            self.assertEqual(channel.read_ack().sequence, 9)
        self.assertIsNone(channel._matched_original_ack_sha256)
        self.assertEqual(channel._ack_query_remaining, 0)
        with self.assertRaises(ValueError): channel.read_ack()

    def test_missing_ACK_cannot_poll_beyond_finite_attempts(self):
        def missing(*a, **kw): raise FileNotFoundError('fixture only')
        channel = self.bounded_channel(reader=missing)
        for _ in range(256): self.assertIsNone(channel.read_ack())
        with self.assertRaises(ValueError): channel.read_ack()

    def test_retained_native_initialization_ready_is_stale_not_cost_or_match(self):
        raw = b'0|ready|Promoter Capability SCAR command bridge ready\n'
        channel = self.bounded_channel(raw)
        ack = channel.read_ack()
        self.assertEqual((ack.sequence, ack.status, ack.ok), (0,'ready',False))
        self.assertIsNone(channel._matched_original_ack_sha256)
        self.assertEqual(channel._ack_query_remaining, 16*1024*1024-len(raw))

    def test_stale_initial_ready_can_be_followed_by_exact_requested_ACK(self):
        wires = iter([b'0|ready|fixture native initialization\n', self.raw])
        def read_fixture(path, cap):
            raw = next(wires)
            return raw, dict(sha256=hashlib.sha256(raw).hexdigest(),original_same_FD_SHARE7_stable=True)
        channel = self.bounded_channel(reader=read_fixture)
        self.assertEqual(channel.read_ack().sequence, 0)
        self.assertIsNone(channel._matched_original_ack_sha256)
        self.assertEqual(channel.read_ack().sequence, 10)
        self.assertEqual(channel._matched_original_ack_sha256, hashlib.sha256(self.raw).hexdigest())

    def test_zero_sequence_request_and_positive_ready_are_not_valid_protocol(self):
        for raw in (b'0|ok|x', b'0|error|x', b'10|ready|x'):
            with self.subTest(raw=raw), self.assertRaises(ValueError): self.bounded_channel(raw).read_ack()

    def test_oversized_changed_unbounded_or_unreadable_ACK_fails_closed(self):
        raw = self.raw
        for ref in (dict(sha256='f'*64, original_same_FD_SHARE7_stable=True),
                    dict(sha256=hashlib.sha256(raw).hexdigest(), original_same_FD_SHARE7_stable=False)):
            with self.assertRaises(ValueError):
                self.bounded_channel(reader=lambda path, cap: (raw, ref)).read_ack()
        with self.assertRaises(ValueError): self.bounded_channel(b'x'*(5*1024*1024+1)).read_ack()
        def denied(*a, **kw): raise PermissionError('fixture only')
        with self.assertRaises(PermissionError): self.bounded_channel(reader=denied).read_ack()

    def test_constructed_private_channel_forbids_any_production_or_other_owner(self):
        channel = self.bounded_channel()
        for command, fields in (('BUILD_SQUAD', {}),
                                ('GET_VISIBILITY', dict(target_id=1001,blueprint='0.0,0.0,0.0',timeout=1.)),
                                ('GET_VISIBILITY', dict(target_id=1003,blueprint='other',timeout=1.))):
            with self.assertRaises(ValueError): channel.send(command, **fields)

    def test_file_envelope_failed_SHA_or_missing_same_FD_proof_never_accepted(self):
        for changes in [dict(sha256='f'*64), dict(original_same_FD_SHARE7_stable=False)]:
            self.channel._sequence = 9
            ref = dict(sha256=hashlib.sha256(self.raw).hexdigest(), original_same_FD_SHARE7_stable=True, **{})
            ref.update(changes)
            with self.assertRaises(ValueError): self.query(raw_reader=lambda path, cap: (self.raw, ref))

    def test_actual_Windows_same_FD_SHARE7_fixture_read_keeps_exact_bytes(self):
        # This new fixture namespace is separate from both real diagnostic
        # instance and every game/collector channel. It is permanently retained.
        directory = transport.DATA/'production_diagnostics'/('transport_reader_fixture_'+uuid.uuid4().hex)
        directory.mkdir()
        path = directory/'fixture_ack.bin'
        with path.open('xb') as f: f.write(self.raw)
        raw, ref = transport.read_raw_shared(path, cap=5*1024*1024)
        self.assertEqual(raw, self.raw)
        self.assertEqual(ref['sha256'], hashlib.sha256(self.raw).hexdigest())
        self.assertTrue(ref['original_same_FD_SHARE7_stable'])
        self.assertEqual(ref['file']['links'], 1)

    def test_OS_reader_cannot_access_reward_rollouts_or_oversized_object(self):
        with self.assertRaises((ValueError, AssertionError, OSError)):
            transport.read_raw_shared(transport.DATA/'reward_v1'/'SERVICE_STATUS.json', cap=5*1024*1024)
        directory = transport.DATA/'production_diagnostics'/('transport_reader_fixture_'+uuid.uuid4().hex)
        directory.mkdir(); path = directory/'fixture_ack.bin'; path.write_bytes(b'1234')
        with self.assertRaises(ValueError): transport.read_raw_shared(path, cap=3)


if __name__ == '__main__': unittest.main()
