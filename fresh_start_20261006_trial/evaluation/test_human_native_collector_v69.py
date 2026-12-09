import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace

from .human_native_collector_v69 import NativeTraceTail, OwnMenuCensus, NativeCollector
from .human_native_facts_v68 import NativeFactMemory, NativeIdentityMemory
from .human_identity_v66 import WorldScope


class TailTests(unittest.TestCase):
    def test_sample_uses_typed_terminal_only_for_explicit_completed_boundary(self):
        from .human_terminal_boundary_v79 import CollectorTerminalBoundary
        collector = NativeCollector.__new__(NativeCollector)
        collector.lock = threading.RLock()
        collector.remember_row = lambda row: self.fail('terminal must not reuse or persist a stale row')
        for event, pending, state, terminal in (
            ('non_match_boundary_pending', {'attempt': 'actual'}, 1, True),
            ('match_ended', None, 1, True),
            ('non_match_boundary_pending', None, 1, False),
            ('match_ended', None, 0, False),
            ('visibility_failed', {'attempt': 'actual'}, 1, False),
        ):
            observation = SimpleNamespace(last_event=event)
            collector.sampler = SimpleNamespace(sample=lambda: observation,
                last_completed_state_row=None, pending_non_match_boundary=pending, last_game_state=state)
            with self.subTest(event=event, pending=pending, state=state):
                expected = CollectorTerminalBoundary if terminal else ValueError
                with self.assertRaises(expected): collector.sample()
        def input_failure(): raise ValueError('native trace sequence missing/repeated')
        collector.sampler.sample = input_failure
        with self.assertRaisesRegex(ValueError, 'sequence missing/repeated'): collector.sample()

    def test_native_writer_failure_marker_is_immediate_and_does_not_move_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            tail = NativeTraceTail(Path(tmp)/'native.jsonl',pid=77)
            marker = Path(tmp)/'TRACE_IO_FAILURE_V80.json'
            marker.write_text(json.dumps(dict(schema='reliable_native_trace_io_v80',pid=77,poisoned=True,
                last_committed_sequence=2217,last_attempted_sequence=2218,last_error=32)))
            with self.assertRaisesRegex(ValueError,'writer failed.*2217.*2218.*32'):tail.read()
            self.assertEqual(tail.offset,0);self.assertEqual(tail.sequence,0)
            self.assertFalse(tail.last_failure['cursor_advanced'])
            marker.write_text(json.dumps(dict(schema='reliable_native_trace_io_v80',pid=88,poisoned=True)))
            with self.assertRaisesRegex(ValueError,'identity/schema'):tail.read()

    def test_gap_does_not_commit_valid_prefix_or_hide_failure_on_next_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'native.jsonl'; tail = NativeTraceTail(path, pid=77)
            def record(sequence):
                return json.dumps(dict(pid=77,sequence=sequence,filetime=116444736010000000)).encode()+b'\n'
            path.write_bytes(record(1));tail.read()
            original = (tail.offset,tail.sequence,tail.buffer,tail.digest.hexdigest())
            with path.open('ab') as stream:stream.write(record(2)+record(4))
            for _ in range(2):
                with self.assertRaisesRegex(ValueError,'expected 3, observed 4'):tail.read()
                self.assertEqual((tail.offset,tail.sequence,tail.buffer,tail.digest.hexdigest()),original)
                self.assertFalse(tail.last_failure['cursor_advanced'])
                self.assertEqual(tail.last_failure['expected_sequence'],3)

    def test_partial_record_retained_and_no_sequence_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'native.jsonl'; tail = NativeTraceTail(path, pid=77)
            first = dict(pid=77, sequence=1, filetime=116444736010000000)
            second = dict(pid=77, sequence=2, filetime=116444736020000000)
            payload = json.dumps(first).encode() + b'\n' + json.dumps(second).encode()
            path.write_bytes(payload[:-5]); self.assertEqual(tail.read(), [first])
            with path.open('ab') as stream:
                stream.write(payload[-5:] + b'\n')
            self.assertEqual(tail.read(), [second]); self.assertEqual(tail.read(), [])
            with path.open('ab') as stream:
                stream.write(json.dumps(dict(second, sequence=4)).encode() + b'\n')
            with self.assertRaisesRegex(ValueError, 'sequence'):
                tail.read()

    def test_pid_change_and_truncation_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'native.jsonl'; tail = NativeTraceTail(path, pid=77)
            path.write_text(json.dumps(dict(pid=78, sequence=1, filetime=116444736010000000)) + '\n')
            with self.assertRaisesRegex(ValueError, 'PID'):
                tail.read()
            self.assertEqual(tail.offset, 0)
            path.write_text(json.dumps(dict(pid=77, sequence=1, filetime=116444736010000000)) + '\n')
            tail.read()
            path.write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'truncated'):
                tail.read()


def fake_source(sequence, *, at=10., actors=(7,), selected=7):
    # Explicit synthetic state-machine fixture, never native evidence.
    scope = WorldScope('fixture', 1, 1., sequence, frozenset(actors), frozenset(), frozenset(), frozenset(),
                       {i: () for i in actors}, {}, 'fixture_ack')
    facts = {}
    def insert(fact):
        facts[fact['domain'], fact['subject'], fact['field'], fact['knowledge']] = fact
    if selected is not None:
        insert(dict(domain='abilities', subject='ui_command:node:selection.commandCardIssuables:0', field='cooldown',
            value=3., precision='display_decimal', unit=None, observed_at=at, knowledge='current', access='normal_menu',
            evidence={'fixture': True}))
    menus = [dict(actor_subject='squad:' + str(selected), node='node', route=r) for r in OwnMenuCensus.ROUTES] if selected else []
    return SimpleNamespace(episode='fixture', observer=1, frame=dict(sequence=sequence), frame_sha256='fixture_frame',
        ui_at=at, decision_time=at, scope=scope, _facts=facts, _coverage_proofs={}, _insert=insert,
        menu_bindings=lambda: menus, correlation=dict(auxiliary=dict(player_information=dict(domains=dict(
        player_view_v23=dict(own_squads=[dict(id=i, blueprint='engineer_squad') for i in actors], own_buildings=[]))))))


class MemoryTests(unittest.TestCase):
    def test_retained_v77_restore_census_requests_the_new_victory_point(self):
        from .human_native_facts_v68 import _at_filetime, scope_from_auxiliary
        base = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial')
        path = base/'human_input_v68/diagnostics/worker_v77_full'
        replay_path = base/'human_input_v66_audit/SURFACE_CLOSURE_WORKER_V77_FULL.json'
        if not replay_path.exists(): self.skipTest('retained V77 census replay unavailable')
        replay = json.loads(replay_path.read_text())
        correlations = list(map(json.loads, (path/'LIVE_OBSERVER_UI_CORRELATION.jsonl').read_text().splitlines()))
        previous = json.loads((path/'LIVE_INPUT_SOURCE_RECEIPTS.jsonl').read_text().splitlines()[-1])['own_menus']
        with next(path.glob('native_logs/*semantic*.jsonl')).open() as stream:
            frames = {f['sequence']:f for line in stream if (f := json.loads(line))['sequence'] in (336, 344)}
        collector = NativeCollector.__new__(NativeCollector)
        collector.clock = lambda: 10.
        collector._append = lambda *_: None
        collector.menus = OwnMenuCensus(episode=correlations[0]['auxiliary']['resource_callback_token'], observer=1003)
        def restore_census(sequence, receipt):
            frame = frames[sequence]
            after = next(c for c in correlations if c['after'] >= _at_filetime(frame))
            scope = scope_from_auxiliary(after['auxiliary'], episode=collector.menus.episode, observer=1003)
            collector.latest = SimpleNamespace(frame=frame, scope=scope, decision_time=after['after'], collector_receipt={})
            native = after['auxiliary']['player_information']['domains']['player_view_v23']
            from .player_display_v23 import selectable_entity
            collector.menus.active = {'squad:'+str(s['id']):('squad', s['id'], s['blueprint']) for s in native['own_squads']}
            collector.menus.active.update({'entity:'+str(b['actor_id']):('entity',b['actor_id'],b['blueprint'])
                for b in native['own_buildings'] if selectable_entity(b)})
            collector.menus.inspected = copy.deepcopy(receipt['inspected'])
            collector.menus._dirty = copy.deepcopy(next(p for p in replay['progress'] if p['sequence']==sequence)['dirty'])
        restore_census(336, previous)
        requested = []
        class CaptureEnded(Exception): pass
        def retained_sweep(current):
            requested.append([p['subject'] for p in current.menus.pending(decision_time=current.latest.decision_time)])
            if len(requested) == 1:
                restore_census(344, replay['final_menus'])
            else:
                # The retained capture ended here. Do not fabricate the new
                # point's menu; this proves the next real request is reached.
                raise CaptureEnded()
        collector.selection_sweep = retained_sweep
        with self.assertRaises(CaptureEnded):
            collector.reconcile_pending_menus()
        self.assertEqual(requested, [['squad:50001'], ['entity:11318']])
        self.assertFalse(replay['admission']['input_complete'])
        self.assertEqual(collector.menus.receipt(collector.latest.decision_time)['missing_subjects'], ['entity:11318'])

    def test_actor_gained_during_restore_is_inspected_in_an_incremental_second_round(self):
        collector = NativeCollector.__new__(NativeCollector)
        collector.clock = lambda: 10.
        collector.menus = OwnMenuCensus(episode='fixture', observer=1)
        collector.latest = fake_source(1, selected=None)
        collector.latest.collector_receipt = {}
        collector.menus.update(collector.latest)
        attempts = []; records = []
        collector._append = lambda name, value: records.append((name, value))
        def sweep(current):
            requested = [p['runtime_id'] for p in current.menus.pending(decision_time=current.latest.decision_time)]
            attempts.append(requested)
            if len(attempts) == 1:
                inspected = fake_source(2, at=11., selected=7)
                current.menus.update(inspected)
                # Actual V77 failure shape: restoration succeeds, but a newly
                # owned actor first appears in its completed callback.
                current.latest = fake_source(3, at=12., actors=(7, 8), selected=None)
            else:
                current.latest = fake_source(4, at=13., actors=(7, 8), selected=8)
            current.latest.collector_receipt = {}
            current.menus.update(current.latest)
        collector.selection_sweep = sweep
        result = collector.reconcile_pending_menus()
        self.assertEqual(attempts, [[7], [8]])
        self.assertTrue(result['complete'])
        self.assertEqual(result['final_native_sequence'], 4)
        self.assertEqual(collector.latest.collector_receipt['own_menus']['missing_subjects'], [])
        self.assertEqual(collector.menus.inspected['squad:7']['observed_at'], 11.)
        self.assertEqual(collector.menus.inspected['squad:8']['observed_at'], 13.)

    def test_unclosed_incremental_sweeps_remain_pending_and_stop_at_budget(self):
        collector = NativeCollector.__new__(NativeCollector)
        collector.clock = lambda: 10.
        collector.menus = OwnMenuCensus(episode='fixture', observer=1)
        collector.latest = fake_source(1, selected=None)
        collector.latest.collector_receipt = {}
        collector.menus.update(collector.latest)
        records = []; attempts = []
        collector._append = lambda name, value: records.append(value)
        def sweep(current):
            attempts.append(current.latest.frame['sequence'])
            current.latest = fake_source(current.latest.frame['sequence'] + 1, selected=None)
            current.latest.collector_receipt = {}
            current.menus.update(current.latest)
        collector.selection_sweep = sweep
        with self.assertRaisesRegex(ValueError, 'budget exhausted.*squad:7'):
            collector.reconcile_pending_menus(max_rounds=2)
        self.assertEqual(len(attempts), 2)
        self.assertFalse(records[-1]['complete'])
        self.assertEqual(collector.menus.receipt(10.)['missing_subjects'], ['squad:7'])

    def test_unseen_equipment_and_local_menu_changes_do_not_invalidate_known_actor(self):
        ledger=OwnMenuCensus(episode='fixture',observer=1)
        def value(source,domain,subject,field,value):
            source._insert(dict(domain=domain,subject=subject,field=field,value=value,knowledge='current',
                access='normal_selection',observed_at=source.ui_at,unit=None,precision='display_text',evidence={'fixture':True}))
        first=fake_source(1)
        value(first,'unit_equipment','squad:7','weapon_icon','rifle')
        value(first,'technology_commander','own_commander','guards_unlocked',False)
        value(first,'technology_commander','ui_command:local','description','first menu')
        ledger.update(first)
        second=fake_source(2,at=11.,selected=None)
        value(second,'technology_commander','ui_command:local','description','another selected menu')
        self.assertEqual(ledger.update(second)['missing_subjects'],[])
        third=fake_source(3,at=12.,selected=None)
        value(third,'unit_equipment','squad:7','weapon_icon','rifle')
        self.assertEqual(ledger.update(third)['missing_subjects'],[])
        fourth=fake_source(4,at=13.,selected=None)
        value(fourth,'unit_equipment','squad:7','weapon_icon','flamethrower')
        self.assertEqual(ledger.update(fourth)['missing_subjects'],['squad:7'])

    def test_global_observed_unlock_change_invalidates_retained_menus(self):
        ledger=OwnMenuCensus(episode='fixture',observer=1)
        first=fake_source(1);second=fake_source(2,at=11.,selected=None)
        for source,value in ((first,False),(second,True)):
            source._insert(dict(domain='technology_commander',subject='own_commander',field='guards_unlocked',
                value=value,knowledge='current',access='normal_selection',observed_at=source.ui_at,unit=None,
                precision='display_category',evidence={'fixture':True}))
        ledger.update(first)
        self.assertEqual(ledger.update(second)['missing_subjects'],['squad:7'])

    def test_hidden_queue_needs_observed_normal_selection_and_static_no_spawner(self):
        cap=dict(spawner_extension_present=False,standard_upgrades_field_exists=True,standard_upgrades_present=False)
        ledger=OwnMenuCensus(episode='fixture',observer=1,static_catalogue=SimpleNamespace(capabilities_for=lambda _:cap))
        def fixture(sequence,selected,queue=0):
            source=fake_source(sequence,at=10.+sequence,actors=(),selected=None)
            source.frame['tree_complete']=True
            source.correlation['auxiliary']['player_information']['domains']['player_view_v23']['own_buildings']=[
                dict(actor_id=8,blueprint='machine_gun_nest_mp',has_production_queue=True,queue_size=queue)]
            source.menu_bindings=lambda:[dict(actor_subject='entity:8',node='node',route=route) for route in (
                'selection.commandCardIssuables','selection.upgradeCardIssuables')] if selected else []
            return source
        self.assertEqual(ledger.update(fixture(1,False))['missing_subjects'],['entity:8'])
        receipt=ledger.update(fixture(2,True))
        self.assertEqual(receipt['missing_subjects'],[])
        self.assertTrue(receipt['not_applicable_routes']['entity:8']['runtime_has_production_queue'])
        self.assertEqual(receipt['not_applicable_routes']['entity:8']['routes'],['selection.buildQueueInProductionItems'])
        self.assertEqual(ledger.update(fixture(3,False))['missing_subjects'],[])
        # When the actual conditions cease to hold, reinspection is necessary.
        self.assertEqual(ledger.update(fixture(4,False,queue=1))['missing_subjects'],['entity:8'])

    def test_native_speed_needs_real_setting_fields_and_retains_whole_run_summary(self):
        collector = NativeCollector.__new__(NativeCollector)
        collector.requested_native_speed = 16
        collector._speed_first = None; collector._speed_latest = None; collector._speed_count = 0
        collector._speed_monotonic = True; collector._speed_settings = []; collector._speed_missing = []
        def sample(wall, game, text):
            return dict(after=wall, auxiliary=dict(game_time=game, resource_source=dict(ack_message=text)))
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        collector.output = Path(temporary.name); collector.tail = SimpleNamespace(pid=77)
        def control(at, value, token='speed-proof'):
            return dict(at=at, request=dict(cmd='speed',value=value,control_receipt_token=token),
                ack=dict(cmd='speed',pid=77,protocol='native-control-receipt-v2',token=token,applied=True))
        path=collector.output/'control_receipts.jsonl'
        path.write_text('\n'.join(json.dumps(c) for c in (control(50.,1),control(99.,16),control(120.,1))))
        setting = 'aux_human_sim_multiplier=1;aux_human_engine_rate=8;aux_human_rate_applied=1'
        collector._record_speed(sample(100., 10., setting)); collector._record_speed(sample(110., 35., setting))
        receipt = collector.speed_observation
        self.assertTrue(receipt['native_setting_verified']); self.assertEqual(receipt['game_to_wall_ratio'], 2.5)
        self.assertEqual(receipt['observed_callbacks'], 2)
        path.write_text(json.dumps(control(99.,8)))
        self.assertFalse(collector.speed_observation['native_setting_verified'])
        wrong=control(99.,16);wrong['ack']['token']='unmatched'
        path.write_text(json.dumps(wrong))
        self.assertFalse(collector.speed_observation['native_setting_verified'])
        path.write_text(json.dumps(control(99.,16)))
        collector._record_speed(sample(111., 36., 'other=16'))
        self.assertFalse(collector.speed_observation['native_setting_verified'])
        collector._record_speed(sample(112., 1., setting))
        self.assertFalse(collector.speed_observation['game_time_monotonic'])

    def test_multiple_native_frames_share_real_callback_time(self):
        history = NativeFactMemory(episode='fixture', observer=1)
        one = fake_source(1); two = fake_source(2)
        history.apply(one); receipt = history.apply(two)
        self.assertEqual(receipt['observed_sources'], 2)
        self.assertEqual(two.decision_time, 10.)
        with self.assertRaisesRegex(ValueError, 'regression'):
            history.apply(two)

    def test_new_actor_requires_menu_and_old_facts_keep_age(self):
        ledger = OwnMenuCensus(episode='fixture', observer=1)
        first = fake_source(1); ledger.update(first)
        second = fake_source(2, at=12., actors=(7, 8), selected=None)
        receipt = ledger.update(second)
        self.assertEqual(receipt['missing_subjects'], ['squad:8'])
        self.assertEqual(ledger.emit_to(second), 1)
        saved = next(iter(second._facts.values()))
        self.assertEqual(saved['subject'], 'squad:7')
        self.assertEqual(saved['field'], 'menu:selection.commandCardIssuables:0.cooldown')
        self.assertEqual(saved['observed_at'], 10.)
        self.assertEqual(saved['knowledge'], 'last_seen')
        self.assertEqual(saved['value'], 3.)
        self.assertEqual([x['runtime_id'] for x in ledger.pending(decision_time=12., max_age_seconds=1.)], [7, 8])
        disappeared = fake_source(3, at=13., actors=(8,), selected=8); ledger.update(disappeared)
        returned = fake_source(4, at=14., actors=(7, 8), selected=None)
        self.assertEqual(ledger.update(returned)['missing_subjects'], ['squad:7'])

    def test_rejected_identity_proof_cannot_mutate_ledger(self):
        scope = fake_source(1).scope
        frame = dict(pid=9, sequence=1, filetime=116444736010000000, tree_complete=True, nodes=[dict(ui_roster=dict(
            complete=True, providers=[dict(route='unitDataProvider', complete=True, length=1, items=[dict(
                provider_index=0, ui_object_identity_not_policy='p', constructor='[class Squad]', fields={})])]))])
        ledger = NativeIdentityMemory(episode='fixture', observer=1)
        proof = dict(kind='squad', runtime_id=7, relation='own', basis='stable_native_normal_selection_bracket',
                     ui_at=1., callback_sha256=['other'])
        with self.assertRaisesRegex(ValueError, 'frame/callback'):
            ledger.bind(frame, scope, {'p': proof})
        proof['callback_sha256'] = ['fixture_ack']
        joined, receipt = ledger.bind(frame, scope, {'p': proof})
        self.assertEqual(joined['p']['runtime_id'], 7)
        self.assertEqual(receipt['freshly_proved'], 1)


if __name__ == '__main__':
    unittest.main()
