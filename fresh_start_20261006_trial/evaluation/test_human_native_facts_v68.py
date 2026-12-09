import copy
import json
from pathlib import Path
import unittest

from .human_native_facts_v68 import NativeFactSource, NativeFactMemory, NativeIdentityMemory, gated_dto_values
from .human_identity_v66 import WorldScope
from .human_accessible_input_v65 import admit, compile_facts


ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / 'audit/player_view_20261011/provider_span_runtime_v64/recovery_v13/diagnostics/player_view_v23_26344e4ffe6641d7a7f5ad3f53f58ca1'


class DisplayGateTests(unittest.TestCase):
    def test_actual_captured_strategic_point_keeps_identity_without_hidden_health(self):
        from .human_native_facts_v68 import _at_filetime
        path = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/worker_v76_full')
        if not path.exists(): self.skipTest('retained strategic point capture unavailable')
        correlations = list(map(json.loads, (path/'LIVE_OBSERVER_UI_CORRELATION.jsonl').read_text().splitlines()))
        rows = list(map(json.loads, (path/'episode_0001/states.jsonl').read_text().splitlines()))
        with next(path.glob('native_logs/*semantic*.jsonl')).open() as stream:
            frames = [frame for line in stream if (frame := json.loads(line))['sequence'] in (277, 278)]
        self.assertEqual(len(frames), 2)
        first = frames[0]
        before = next(c for c in reversed(correlations) if c['after'] < _at_filetime(first))
        after = next(c for c in correlations if c['after'] >= _at_filetime(first))
        row = next(r for r in rows if r['own_auxiliary'] == after['auxiliary'])
        args = dict(episode=after['auxiliary']['resource_callback_token'], observer=after['auxiliary']['observer_player_id'])
        memory = NativeIdentityMemory(**args)
        source = NativeFactSource.from_bracket(first, before, after, row=row, identity_memory=memory, **args)
        point = next(proof for proof in source.ui_identity_bindings().values() if proof['runtime_id'] == 11332)
        self.assertEqual(point['kind'], 'entity')
        self.assertTrue(any(f['subject'] == 'entity:11332' and f['field'] == 'display_name'
                            and f['value'] == 'Standard Territory Point' for f in source._facts.values()))
        self.assertNotIn(('unit_health', 'entity:11332', 'health_fraction', 'current'), source._facts)
        unknown = source._facts['unit_health', 'entity:11332', 'health_fraction', 'unknown']
        self.assertIsNone(unknown['value'])
        # The next complete provider still holds the same proved object. It
        # must work without a fresh selection proof and without leaking the
        # DTO payload or generic callback's zero behind healthVisible=false.
        second = copy.deepcopy(frames[1])
        for node in second['nodes']:
            for provider in (node.get('ui_roster') or {}).get('providers', []):
                for item in provider.get('items', []):
                    if item.get('constructor') == '[class StrategicPoint]':
                        self.assertFalse(item['fields']['healthVisible'])
                        item['fields']['health'] = .875
        correlation = dict(before=before['after'], after=after['after'], auxiliary=after['auxiliary'])
        retained = NativeFactSource(second, correlation, row=row, identity_memory=memory, **args)
        self.assertGreater(retained._identity_receipt['retained_proven_identities'], 0)
        self.assertNotIn(('unit_health', 'entity:11332', 'health_fraction', 'current'), retained._facts)
        self.assertIsNone(retained._facts['unit_health', 'entity:11332', 'health_fraction', 'unknown']['value'])

    def test_later_own_retreat_observation_overrides_stale_false_portrait(self):
        source = NativeFactSource.__new__(NativeFactSource); source._facts = {}
        fact = dict(domain='unit_status',subject='squad:1',field='retreating',knowledge='current',value=False,
                    observed_at=1.,evidence=dict(kind='native_ui_dto_v68'))
        source._insert(fact)
        source._insert(dict(fact,value=True,observed_at=2.,evidence=dict(kind='authenticated_player_callback_v68')))
        self.assertTrue(next(iter(source._facts.values()))['value'])

    def test_actual_worker_short_blueprint_and_world_path_reconcile_without_losing_sources(self):
        from .human_native_facts_v68 import _at_filetime
        path=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/worker_v74_second')
        if not path.exists(): self.skipTest('retained native worker capture unavailable')
        cs=list(map(json.loads,(path/'LIVE_OBSERVER_UI_CORRELATION.jsonl').read_text().splitlines()))
        rows=list(map(json.loads,(path/'episode_0001/states.jsonl').read_text().splitlines()))
        with next(path.glob('native_logs/*semantic*.jsonl')).open() as stream:frame=json.loads(stream.readline())
        before=next(c for c in reversed(cs) if c['after']<_at_filetime(frame))
        after=next(c for c in cs if c['after']>=_at_filetime(frame))
        row=next(r for r in rows if r['own_auxiliary']==after['auxiliary'])
        args=dict(episode=after['auxiliary']['resource_callback_token'],observer=after['auxiliary']['observer_player_id'])
        source=NativeFactSource.from_bracket(frame,before,after,row=row,**args)
        fact=source._facts['unit_identity_body','entity:180346','blueprint','current']
        self.assertEqual(fact['value'],'races/soviet/buildings/base_building/hq/hq_mp')
        self.assertEqual(fact['evidence']['corroborating_sources'][0]['blueprint_normalization']['raw_value'],'hq_mp')
        self.assertEqual(len(source._world_unit_receipt['subjects']),1)
        broken=copy.deepcopy(row)
        next(e for e in broken['entities'] if e['id']==180346)['blueprint']='races/soviet/buildings/another_building'
        with self.assertRaisesRegex(ValueError,'blueprint alias disagrees'):
            NativeFactSource.from_bracket(frame,before,after,row=broken,**args)

    def test_closed_gates_discard_payload_even_if_it_contains_real_numbers(self):
        fields = dict(healthVisible=False, health=.125, rankVisible=False, rank=3, rankProgress=.9,
                      teamWeaponHealthVisible=False, teamWeaponHealth=.6, hasDriver=False,
                      driverHealth=1., driverSize=8, driverRank=3, showFreezing=False,
                      freezingProgress=.2, showOrderProgress=False, orderProgress=.8,
                      showWeaponSetup=False, weaponSetupProgress=.75)
        values, withheld = gated_dto_values(fields, relation='own')
        self.assertEqual(values, [])
        self.assertGreater(len(withheld), 8)
        fields['freezingProgress'] = 99999.
        self.assertEqual(gated_dto_values(fields, relation='own')[0], [])

    def test_gates_open_only_their_own_fields(self):
        fields = dict(healthVisible=True, health=.625, rankVisible=True, rank=2, rankProgress=.5,
                      showFreezing=True, freezingProgress=.2, hasDriver=False, driverSize=4,
                      size=3, inSelection=True)
        values, _ = gated_dto_values(fields, relation='own')
        by_key = {v['field']: v['value'] for v in values}
        self.assertEqual(by_key['health_fraction'], .625)
        self.assertEqual(by_key['remaining_models'], 3)
        self.assertEqual(by_key['freezing_fraction'], .2)
        foreign, _ = gated_dto_values(fields, relation='visible_foreign')
        self.assertFalse(any(v['property'] == 'rankProgress' for v in foreign))
        with self.assertRaisesRegex(ValueError, 'fraction'):
            gated_dto_values(dict(healthVisible=True, health=2.), relation='own')

    def test_identity_continuity_forgets_disappeared_or_skipped_handles(self):
        scope = WorldScope('e', 1, 1., 1, frozenset([7, 8]), frozenset(), frozenset(), frozenset(),
                           {7: (), 8: ()}, {}, 'fixture_ack')
        def frame(sequence, handles):
            return dict(pid=9, sequence=sequence, filetime=116444736010000000, tree_complete=True, nodes=[dict(ui_roster=dict(complete=True,
                providers=[dict(route='unitDataProvider', complete=True, length=len(handles), items=[
                    dict(provider_index=i, ui_object_identity_not_policy=h, constructor='[class Squad]', fields={})
                    for i, h in enumerate(handles)])]))])
        proof = dict(kind='squad', runtime_id=7, relation='own', basis='stable_native_normal_selection_bracket',
                     ui_at=1., callback_sha256=['fixture_ack'])
        ledger = NativeIdentityMemory(episode='e', observer=1)
        first, _ = ledger.bind(frame(1, ['pointer-a', 'pointer-b']), scope, {'pointer-a': proof})
        second, receipt = ledger.bind(frame(2, ['pointer-a', 'pointer-b']), scope, {})
        self.assertEqual(second['pointer-a']['runtime_id'], 7)
        self.assertEqual(second['pointer-a']['basis'], 'continuous_native_ui_identity_v69')
        self.assertEqual(receipt['retained_proven_identities'], 1)
        self.assertNotIn('pointer-b', second)  # Similar-looking row/order is not an identity join.
        ledger.bind(frame(3, ['pointer-b']), scope, {})
        fourth, _ = ledger.bind(frame(4, ['pointer-a', 'pointer-b']), scope, {})
        self.assertNotIn('pointer-a', fourth)  # Returning pointer could have been reused.
        ledger.bind(frame(5, ['pointer-a']), scope, {'pointer-a': proof})
        skipped, receipt = ledger.bind(frame(7, ['pointer-a']), scope, {})
        self.assertEqual(skipped, {})
        self.assertTrue(receipt['capture_gap_invalidated_old_bindings'])


@unittest.skipUnless(CAPTURE.exists(), 'retained V67 native capture not present')
class RetainedNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (CAPTURE / 'native_logs/coh2_player_render_semantic_32228.jsonl').open(encoding='utf8') as stream:
            cls.frame = json.loads(next(stream))
        cls.correlation = json.loads((CAPTURE / 'OBSERVER_UI_CORRELATION.jsonl').read_text(encoding='utf8').splitlines()[0])
        cls.episode = cls.correlation['auxiliary']['resource_callback_token']

    def source(self, frame=None, correlation=None):
        return NativeFactSource(frame or self.frame, correlation or self.correlation,
                                episode=self.episode, observer=1003)

    def admitted(self, source):
        snapshot, receipt = source.snapshot()
        facts, qa = admit(snapshot, episode=source.episode, observer=1003,
                          decision_time=receipt['decision_time'], verify_evidence=source.verify_evidence)
        return facts, qa

    def test_actual_first_frame_reaches_structured_facts_with_closed_gates(self):
        source = self.source(); facts, qa = self.admitted(source)
        fields = {(f['subject'], f['field']): f['value'] for f in facts}
        self.assertEqual(fields['squad:50001', 'remaining_models'], 4)
        self.assertEqual(fields['squad:50001', 'health_fraction'], 1)
        self.assertEqual(fields['squad:50001', 'display_name'], 'Combat Engineer Squad')
        self.assertIsNone(fields['squad:50001', 'freezing_fraction'])
        self.assertFalse(any('/driver' in f['subject'] for f in facts))
        self.assertEqual(fields['own_hud', 'manpower'], 393)
        self.assertEqual(sum(f['field'] == 'victory_points' for f in facts), 2)
        self.assertFalse(qa['formal_training_allowed'])

    def test_hidden_dto_mutation_is_input_invariant_and_visible_health_is_not(self):
        original, original_receipt = self.admitted(self.source())
        frame = copy.deepcopy(self.frame)
        item = next(n['ui_roster']['providers'][0]['items'][0] for n in frame['nodes']
                    if n.get('ui_roster') and n['ui_roster']['providers'][0]['items'])
        item['fields']['freezingProgress'] = .99
        item['fields']['driverHealth'] = .1
        hidden, hidden_receipt = self.admitted(self.source(frame=frame))
        self.assertEqual(original_receipt['admitted_sha256'], hidden_receipt['admitted_sha256'])
        item['fields']['health'] = .5
        visible, visible_receipt = self.admitted(self.source(frame=frame))
        self.assertNotEqual(original_receipt['admitted_sha256'], visible_receipt['admitted_sha256'])
        self.assertEqual(next(f['value'] for f in visible if f['subject'] == 'squad:50001' and f['field'] == 'health_fraction'), .5)

    def test_forged_or_future_binding_and_fact_mutation_fail(self):
        source = self.source(); snapshot, _ = source.snapshot()
        fact = copy.deepcopy(snapshot['facts'][0]); fact['value'] = 'forged'
        self.assertFalse(source.verify_evidence(fact, snapshot))
        correlation = dict(self.correlation, after=self.correlation['before'])
        with self.assertRaisesRegex(ValueError, 'bracket'):
            self.source(correlation=correlation)
        frame = dict(self.frame, tree_complete=False)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.source(frame=frame)

    def test_full_terrain_enters_compiled_input_and_actor_position_is_accessible(self):
        source = self.source(); facts, _ = self.admitted(source)
        compiled, _ = compile_facts(facts)
        merged, receipt = source.merge_terrain(compiled)
        self.assertEqual(len(merged['terrain_cover']['features']) - len(compiled['terrain_cover']['features']), 25853)
        self.assertEqual(receipt['sources']['public_height_static']['encoded_source_samples'], 230337)
        self.assertEqual(receipt['sources']['public_regions_static']['encoded_source_samples'], 57344)
        self.assertEqual(receipt['dropped_source_samples'], 0)
        actors = [b for b in source.candidate_bindings() if b['kind'] == 'squad']
        self.assertEqual(actors[0]['position'], [159.5, -100.])
        self.assertEqual(actors[0]['subject'], 'squad:50001')

    def test_hidden_own_helpers_never_become_policy_units(self):
        source = self.source(); facts, _ = self.admitted(source)
        forbidden = {'starting_territory_team', 'map_entry_point', 'retreat_point_actual_mp'}
        self.assertFalse(any(f['value'] in forbidden for f in facts if isinstance(f['value'], str)))
        self.assertFalse(any(b.get('blueprint') in forbidden for b in source.candidate_bindings()))

    def test_true_episode_empty_history_passes_new_admission_without_dummy_fact(self):
        from .human_accessible_admission_v69 import admit as admit_v69
        source = self.source(); memory = NativeFactMemory(episode=source.episode, observer=1003)
        receipt = memory.apply(source)
        self.assertTrue(receipt['closed_from_native_sequence_one'])
        snapshot, source_receipt = source.snapshot()
        facts, qa = admit_v69(snapshot, episode=source.episode, observer=1003,
                             decision_time=source_receipt['decision_time'], verify_evidence=source.verify_evidence)
        self.assertEqual(qa['verified_empty_domains'], ['history'])
        self.assertFalse(any(f['domain'] == 'history' for f in facts))
        snapshot['coverage']['history']['evidence']['observed_sources'] = 999
        with self.assertRaisesRegex(ValueError, 'unverified'):
            admit_v69(snapshot, episode=source.episode, observer=1003,
                      decision_time=source_receipt['decision_time'], verify_evidence=source.verify_evidence)


if __name__ == '__main__':
    unittest.main()
