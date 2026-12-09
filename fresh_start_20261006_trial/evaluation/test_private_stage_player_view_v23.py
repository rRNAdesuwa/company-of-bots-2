from pathlib import Path
import tempfile
import unittest
from .private_stage_player_view_v23 import runtime_files,_clone,_Iterator,_AdapterImport


class PrivateStageTests(unittest.TestCase):
    def test_only_top_level_nonruntime_audit_is_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('audit/unpacked_all/unused.rgd','Data/audit/actual.bin','CoH2/Archives/assets.sga','steam_api64.dll'):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'unchanged')
            self.assertEqual({p.relative_to(root).as_posix() for p in runtime_files(root)},
                {'Data/audit/actual.bin','CoH2/Archives/assets.sga','steam_api64.dll'})
            self.assertTrue((root/'audit/unpacked_all/unused.rgd').exists())

    def test_reviewed_original_functions_are_still_clonable_without_global_mutation(self):
        import sys
        toolchain=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')
        sys.path[:0]=[str(toolchain/'src'),str(toolchain/'tools')]
        from promoter_coh2.battle_runtime import stage_battle_instance
        from collect_spectator_loop import make_adapter
        original=dict(stage_battle_instance.__globals__)
        _clone(stage_battle_instance,_Iterator(),{'_private_runtime_files':runtime_files})
        _clone(make_adapter,_AdapterImport())
        self.assertEqual(original,stage_battle_instance.__globals__)
