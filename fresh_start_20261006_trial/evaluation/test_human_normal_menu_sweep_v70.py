"""Control-flow QA only. These do not replace live input/ACK validation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .human_identity_v66 import WorldScope
from .human_normal_menu_sweep_v70 import normal_menu_sweep, native_roster_targets


class Scene:
    def __init__(self, selected=(('squad', 7),), tactical=False):
        self.selected = tuple(sorted(selected)); self.tactical = tactical
        self.at = 100.; self.sequence = 0; self.actions = []; self.last_auxiliary = None

    def key(self, key):
        self.actions.append(('key', key))
        if key == 0x70:
            self.selected = (('entity', 70),)
        elif key == 0xbe:
            self.selected = (('squad', 8 if self.selected == (('squad', 7),) else 7),)
        elif key == 0x1b:
            self.selected = ()
        elif key == 0x2d:
            self.tactical = not self.tactical
        return dict(kind='normal_key', virtual_key=key, issued_at=self.at)

    def click(self, target, shift=False):
        actor = ('squad', int(target['ui_identity_not_policy'].split(':')[-1]))
        current = set(self.selected) if shift else set()
        if actor in current:
            current.remove(actor)
        else:
            current.add(actor)
        self.selected = tuple(sorted(current)); self.actions.append(('click', actor, shift))
        return dict(kind='normal_roster_click', target=target, shift=shift, issued_at=self.at)

    def capture(self, label):
        self.at += .1
        self.last_auxiliary = dict(selected=self.selected, resource_callback_token='e', resource_callback_sequence=self.sequence,
            player_information=dict(domains=dict(player_view_v23=dict(own_buildings=[
                dict(actor_id=70,blueprint='machine_gun_nest_mp')]))))
        return dict(before=self.at, after=self.at + .01, auxiliary=self.last_auxiliary)

    def frame(self, after, timeout):
        self.at = max(after + .02, self.at + .02); self.sequence += 1
        items = [dict(provider_index=i, constructor='[class Squad]', ui_object_identity_not_policy='ui:' + str(sid),
                      fields=dict(inSelection=('squad', sid) in self.selected)) for i, sid in enumerate((7, 8))]
        nodes = [dict(path='stage/roster', visible_chain=True, gate_read_complete=True,
                      ui_roster=dict(complete=True, providers=[dict(route='unitDataProvider', complete=True, length=2, items=items)]),
                      ui_roster_targets=dict(schema='ordinary_roster_targets_v70', complete=True,
                          author_binding_method=4480, author_click_method=4481, provider_length=2,
                          targets=[dict(provider_index=i, constructor='[class Squad]', ui_object_identity_not_policy='ui:' + str(sid),
                                        bounds_stage=dict(x=100 + i * 100, y=100, width=80, height=100)) for i, sid in enumerate((7, 8))]))]
        if ('entity', 70) in self.selected:
            nodes.append(dict(path='stage/selection', visible_chain=True, gate_read_complete=True,
                ui_roster=dict(complete=True, providers=[dict(route='selectionDataProvider', complete=True, length=1,
                    items=[dict(provider_index=0, constructor='[class Entity]', ui_object_identity_not_policy='ui:70',
                                fields=dict(inSelection=True))])])))
        if self.tactical:
            nodes.append(dict(path='stage/map', visible_chain=True, ui_map={'constructor': '[class _TacticalMapContent]'}))
        return dict(sequence=self.sequence, filetime=116444736000000000 + round(self.at * 1e7),
                    stage_width=2560., stage_height=1440., nodes=nodes)


def decode(aux, **kwargs):
    return (WorldScope('e', 1003, 1, 1, frozenset({7, 8}), frozenset({70}), frozenset(), frozenset(),
                       {7: (), 8: ()}, {}, 'test'),
            [dict(kind=k, runtime_id=i, relation='own') for k, i in aux['selected']])


class SweepTests(unittest.TestCase):
    def test_terminal_during_menu_or_restoration_stays_typed_without_false_restore(self):
        from .human_terminal_boundary_v79 import CollectorTerminalBoundary
        for phase in ('needed_roster_after', 'restore_first_roster_before'):
            scene = Scene(); real_capture = scene.capture
            def terminal(label):
                if label == phase:
                    raise CollectorTerminalBoundary(SimpleNamespace(last_event='non_match_boundary_pending'),pending={'fixture': True})
                return real_capture(label)
            scene.capture = terminal
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(CollectorTerminalBoundary):
                    self.run_sweep(scene, folder, expected={('squad',8)},known_bindings={
                        'ui:7':dict(kind='squad',runtime_id=7,relation='own'),
                        'ui:8':dict(kind='squad',runtime_id=8,relation='own')})
                last = json.loads(next(Path(folder).glob('*.jsonl')).read_text().splitlines()[-1])
            self.assertTrue(last['terminal_boundary']['observed'])
            self.assertFalse(last['terminal_boundary']['qualification_granted'])
            self.assertFalse(last['selection_restored'])

    def run_sweep(self, scene, folder, expected=None, **kwargs):
        with patch('evaluation.human_normal_menu_sweep_v70.selection_from_auxiliary', decode), \
             patch('evaluation.human_selection_restore_v76.selection_from_auxiliary', decode):
            return list(normal_menu_sweep(None, SimpleNamespace(pid=12), scene, 1003,
                capture_callback=scene.capture, next_frame=scene.frame, create_time=1, output=folder,
                expected_actors=expected if expected is not None else {('squad', 7), ('squad', 8), ('entity', 70)},
                transport=scene, **kwargs))

    def test_incremental_single_actor_does_not_scan_unrelated_menus(self):
        scene = Scene()
        with tempfile.TemporaryDirectory() as folder:
            rows = self.run_sweep(scene, folder, expected={('squad', 8)}, known_bindings={
                'ui:7': dict(kind='squad', runtime_id=7, relation='own'),
                'ui:8': dict(kind='squad', runtime_id=8, relation='own')})
        self.assertEqual(scene.selected, (('squad', 7),))
        self.assertEqual([a for a in scene.actions if a[0] == 'key'], [])
        self.assertEqual(len(scene.actions), 2)  # Pending actor click and original selection restore.
        self.assertEqual(rows[-1]['stable_bracket_count'], 3)
        self.assertEqual(rows[-1]['actual_callback_count'], 6)

    def test_already_selected_pending_actor_requires_no_input(self):
        scene = Scene()
        with tempfile.TemporaryDirectory() as folder:
            rows = self.run_sweep(scene, folder, expected={('squad', 7)})
        self.assertEqual(scene.actions, [])
        self.assertEqual(rows[-1]['actual_callback_count'], 2)
        self.assertTrue(rows[-1]['selection_restored'])

    def test_original_hq_restore_path_is_not_overwritten_by_ineffective_fkeys(self):
        scene = Scene((('entity', 70),))
        with tempfile.TemporaryDirectory() as folder:
            rows = self.run_sweep(scene, folder)
        self.assertEqual(scene.selected, (('entity', 70),))
        self.assertTrue(rows[-1]['selection_restored'])

    def test_complete_census_and_original_selection_restored(self):
        scene = Scene()
        with tempfile.TemporaryDirectory() as folder:
            rows = self.run_sweep(scene, folder)
        self.assertEqual(set(tuple(r['actor']) for r in rows if r['event'] == 'actor_menu_bracket'),
                         {('squad', 7), ('squad', 8), ('entity', 70)})
        self.assertTrue(rows[-1]['selection_restored'])
        self.assertTrue(rows[-1]['channel_reused'])
        self.assertEqual(scene.selected, (('squad', 7),))
        times = [r['observed_at'] for r in rows if r['event'] == 'actor_menu_bracket']
        self.assertGreater(max(times), min(times))
        self.assertFalse(rows[-1]['samples_are_simultaneous'])

    def test_multi_selection_and_tactical_map_restore(self):
        original = (('squad', 7), ('squad', 8)); scene = Scene(original, tactical=True)
        with tempfile.TemporaryDirectory() as folder:
            rows = self.run_sweep(scene, folder)
        self.assertEqual(scene.selected, original)
        self.assertTrue(scene.tactical)
        self.assertTrue(rows[-1]['selection_restored'])
        self.assertTrue(any(row[0] == 'click' and row[-1] is True for row in scene.actions))

    def test_incomplete_census_is_failure_and_still_restores(self):
        scene = Scene()
        with tempfile.TemporaryDirectory() as folder:
            # Actor 8 exists in the actual census but this transport fails to
            # cycle to it and its UI target is deliberately removed.
            original_frame = scene.frame
            def no_second(after, timeout):
                frame = original_frame(after, timeout)
                node = frame['nodes'][0]
                node['ui_roster']['providers'][0]['items'] = node['ui_roster']['providers'][0]['items'][:1]
                node['ui_roster']['providers'][0]['length'] = 1
                node['ui_roster_targets']['targets'] = node['ui_roster_targets']['targets'][:1]
                node['ui_roster_targets']['provider_length'] = 1
                return frame
            scene.frame = no_second
            original_key = scene.key
            def one_infantry(key):
                result = original_key(key)
                if key == 0xbe: scene.selected = (('squad', 7),)
                return result
            scene.key = one_infantry
            with self.assertRaisesRegex(ValueError, 'unobserved'):
                self.run_sweep(scene, folder)
            last = json.loads(next(Path(folder).glob('*.jsonl')).read_text().splitlines()[-1])
        self.assertFalse(last['all_requested_menus_observed'])
        self.assertTrue(last['selection_restored'])

    def test_roster_target_identity_cannot_be_inferred_from_slot(self):
        scene = Scene(); frame = scene.frame(100, 1)
        frame['nodes'][0]['ui_roster_targets']['targets'][0]['ui_object_identity_not_policy'] = 'other'
        with self.assertRaisesRegex(ValueError, 'identity/index'):
            native_roster_targets(frame)

    def test_failed_after_capture_reacquires_selection_before_restoring(self):
        scene = Scene(); real_capture = scene.capture
        def fail_after_dispatch(label):
            result = real_capture(label)
            if label == 'needed_roster_after':
                raise ValueError('collector source failed after ordinary dispatch')
            return result
        scene.capture = fail_after_dispatch
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'source failed'):
                self.run_sweep(scene, folder, expected={('squad', 8)}, known_bindings={
                    'ui:7': dict(kind='squad', runtime_id=7, relation='own'),
                    'ui:8': dict(kind='squad', runtime_id=8, relation='own')})
            last = json.loads(next(Path(folder).glob('*.jsonl')).read_text().splitlines()[-1])
        self.assertEqual(scene.selected, (('squad', 7),))
        self.assertTrue(last['selection_restored'])
        self.assertGreater(last['restoration']['native_sequence'], 2)
        self.assertEqual(len(scene.actions), 2)

    def test_persistent_capture_failure_cannot_certify_old_selection_restored(self):
        scene = Scene(); real_capture = scene.capture
        def fail_after_dispatch(label):
            result = real_capture(label)
            if label == 'needed_roster_after' or label.startswith('restore_after_failure'):
                raise ValueError('collector source still unavailable')
            return result
        scene.capture = fail_after_dispatch
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'still unavailable'):
                self.run_sweep(scene, folder, expected={('squad', 8)}, known_bindings={
                    'ui:7': dict(kind='squad', runtime_id=7, relation='own'),
                    'ui:8': dict(kind='squad', runtime_id=8, relation='own')})
            last = json.loads(next(Path(folder).glob('*.jsonl')).read_text().splitlines()[-1])
        self.assertEqual(scene.selected, (('squad', 8),))
        self.assertFalse(last['selection_restored'])
        self.assertFalse(last['original_selection_exact_restored'])
        self.assertIsNone(last['restoration'])


if __name__ == '__main__':
    unittest.main()
