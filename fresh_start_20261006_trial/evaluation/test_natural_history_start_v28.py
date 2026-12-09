"""Guard natural startup/cleanup causality and actual recorder compatibility."""
from pathlib import Path
import ast
import unittest

T=Path(__file__).resolve().parents[1]

class NaturalHistory(unittest.TestCase):
    def test_capture_starts_before_account_sync_and_bootstrap(self):
        source=(T/'ops/player_natural_history_entry_v28.py').read_text(encoding='utf8')
        self.assertLess(source.index('render_history=RenderHistoryProcess('),source.index("report['capture_enable_receipt']="))
        self.assertLess(source.index("report['capture_enable_receipt']="),source.index("report['account_sync']="))
        self.assertLess(source.index("report['capture_enable_receipt']="),source.index('adapter.bootstrap('))
        self.assertIn("binding['render_history']=render_history.take()",source)
        self.assertLess(source.index("report['capture_stop_receipt']="),source.index('render_history.close()'))
        self.assertLess(source.index('render_history.close()'),source.index('adapter.shutdown(session)'))

    def test_natural_recorder_uses_complete_history_journal(self):
        from .player_observation_journal_v24 import PlayerObservationJournal
        from . import native_match_player_history_v28 as recorder
        import inspect
        source=inspect.getsource(recorder.run_match)
        self.assertIn('player_observation_journal_v24 import PlayerObservationJournal',source)
        self.assertIn('isinstance(player_journal,PlayerObservationJournal)',source)
        self.assertTrue(callable(PlayerObservationJournal.add))
        entry=(T/'ops/player_natural_history_entry_v28.py').read_text(encoding='utf8')
        self.assertIn('wall_budget_seconds=None',entry)
        self.assertIn('predict_player_history_v27 import',entry)
        ast.parse(entry)

if __name__=='__main__':unittest.main()
