import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from .terminal_archive_wait_20261025 import install
from . import collect_standard_20261025_v5 as collector

class Checks(unittest.TestCase):
    def test_archive_scope_and_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();calls=[]
            adapter=NS(configuration=NS(replay_root=root/'physical_instance/user/playback'),
                _archive_latest_replay_after=lambda *a,**k:calls.append((a,k)) or 'verified.rec')
            install(dict(adapter=adapter,output=root))
            self.assertEqual(adapter._archive_latest_replay_after(123,root/'episode_0001/terminal.rec'),'verified.rec')
            self.assertEqual(calls[0][0][0],123)
            self.assertEqual(calls[0][1]['timeout'],60)
            with self.assertRaises(ValueError):adapter._archive_latest_replay_after(123,root/'other.rec')
            adapter.configuration.replay_root=root/'foreign'
            with self.assertRaises(ValueError):install(dict(adapter=adapter,output=root))

    def exercise(self,error=None):
        method=collector.Capture.sweep;actor=('squad',1);events=[];records=[]
        sample=dict(auxiliary=dict(game_time=1))
        def dispatch(value=None,**kwargs):
            events.append(value)
            if value is not None and error:raise error
        fake=NS(sample=lambda _:sample,last_sample=sample,episode=1,observer=1,
            verified_menu_visits={},dispatch_selection=dispatch,record=lambda name,row:records.append(row),
            bracket=lambda *a,**k:({'sequence':1},{'row':{'sample_completed_world_ticks':1}},
                {'row':{'sample_completed_world_ticks':2},'auxiliary':{'game_time':1}}),drain=lambda:None)
        with patch.dict(method.__globals__,selection=lambda *a,**k:(),own_actors=lambda _: {actor:'unit'}):
            if error:
                with self.assertRaises(type(error)) as caught:method(fake,None)
                self.assertIs(caught.exception,error)
            else:method(fake,None)
        return events,records[-1]

    def test_primary_failure_never_causes_second_selection_or_poll(self):
        events,row=self.exercise(ValueError('natural terminal raw REC missing'))
        self.assertEqual(events,[('squad',1)])
        self.assertIn('natural terminal raw REC missing',row['restore_skipped_after_primary_failure'])
        self.assertFalse(row['selection_restored'])

    def test_natural_terminal_still_propagates(self):
        terminal=collector.Capture.sweep.__globals__['NaturalTerminal']({})
        events,row=self.exercise(terminal)
        self.assertEqual(len(events),1);self.assertTrue(row['terminal_ended_before_restore'])

    def test_successful_sweep_still_restores_selection(self):
        events,row=self.exercise()
        self.assertEqual(events,[('squad',1),None]);self.assertTrue(row['selection_restored'])

if __name__=='__main__':unittest.main()
