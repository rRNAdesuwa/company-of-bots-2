"""Root isolation fixtures; never stage or launch a native game."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from . import production_counter_isolated_runtime_v4 as rt
from . import run_production_counter_isolated_v4 as run
from .production_diagnostic_owned_job_candidate_v3 import windows_api
from .production_diagnostic_callback_transport_v6 import normalize_roles

class PathsAndInterfaceTests(unittest.TestCase):
    def test_fresh_identifier_rejects_traversal(self):
        with self.assertRaises(ValueError):run.fixed_paths('../lane_06')
    def test_admitted_paths_allow_receipts_without_reuse_staging(self):
        paths=run.fixed_paths('b'*32,admitted=True)
        self.assertEqual(paths['ack'],run.PARENT/('b'*32)/'instance/user/__promoter_capability_ack.txt')
    def test_admitted_paths_still_reject_non_uuid(self):
        with self.assertRaises(ValueError):run.fixed_paths('abc',admitted=True)
    def test_required_closure_contains_real_tools_and_bridge(self):
        sources=set(rt.required_sources())
        for p in (rt.TOOLCHAIN/'tools/collect_spectator_batch.py',rt.TOOLCHAIN/'tools/spectator_probe.py',
            rt.TOOLCHAIN/'native_hook/build_loop/bin/Release/coh2_player_bridge.dll',
            rt.RETAIL/'RelicCoH2.exe',rt.RETAIL/'steam_api64.dll',rt.RETAIL/'RelicCoH2.module'):
            self.assertIn(p,sources);self.assertTrue(p.is_file())
    def test_all_required_sources_present_and_file_bounded(self):
        sources=rt.required_sources();self.assertGreater(len(sources),100)
        self.assertTrue(all(p.is_file() and p.stat().st_size<=64*1024**2 for p in sources))
    def test_unreviewed_ready_cannot_start_parent(self):
        with patch.object(run,'run_owned_python_budget',side_effect=AssertionError('forbidden launch')) as launch:
            with self.assertRaises((FileNotFoundError,OSError,ValueError,AssertionError)):
                run.run('c'*32,'0'*64,execute=True)
            launch.assert_not_called()
    def test_unreviewed_ready_cannot_start_worker(self):
        with patch.object(run,'identity',side_effect=AssertionError('no native observation')) as observe:
            with self.assertRaises((FileNotFoundError,OSError,ValueError,AssertionError)):
                run.worker('c'*32,'0'*64,'0'*64)
            observe.assert_not_called()
    def test_real_current_process_handle_is_valid(self):
        k=windows_api();flag=ctypes.c_long()
        self.assertTrue(k.IsProcessInJob(ctypes.c_void_p(-1).value,None,ctypes.byref(flag)))
    def test_real_reader_owns_no_persistent_handle_and_has_stamp(self):
        import sys
        with patch.object(sys,'path',[str(rt.TOOLCHAIN/'src'),*sys.path]):
            from promoter_coh2.event_sampler import WorldStateReader
        reader=WorldStateReader(1,'Coh2Battle.exe')
        self.assertTrue(callable(reader.stamp));self.assertFalse(hasattr(reader,'close'))
        self.assertEqual(set(reader.__dict__),{'pid','module_name','module_address'})
    def test_real_role_normalizer_requires_observer_object(self):
        with self.assertRaises(ValueError):normalize_roles([])
    def test_source_root_rejects_external_or_relative_paths(self):
        for path in (Path('C:/Windows/not_approved.py'),Path('relative.py')):
            with self.assertRaises(ValueError):rt.allowed_source(path)

class OriginalFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.k=rt.metadata()
        # All receipts/files stay under audit fixture directory, outside private
        # diagnostic admissions and every game/learner lane.
        cls.root=Path(tempfile.mkdtemp(prefix='counter_v4_os_fixture_',dir=rt.CODE/'audit'))
    def file(self,label,data=b'original source bytes'):
        p=self.root/label;p.write_bytes(data);return p
    def test_original_source_hold_blocks_write_and_delete(self):
        p=self.file('held.py');hold=rt.StagedSourceHold(self.m,self.k,[p])
        try:
            hold.check()
            with self.assertRaises(PermissionError):p.write_bytes(b'changed')
            with self.assertRaises(PermissionError):p.unlink()
            self.assertEqual(hold.refs[0]['sha256'],hashlib.sha256(p.read_bytes()).hexdigest())
        finally:hold.close()
        self.assertTrue(hold.closed)
    def test_closed_source_hold_cannot_be_authenticated_again(self):
        hold=rt.StagedSourceHold(self.m,self.k,[self.file('closed.py')]);hold.close();hold.close()
        with self.assertRaises(ValueError):hold.check()
    def test_failed_hold_closes_previously_open_original_sources(self):
        first=self.file('partial.py');missing=self.root/'missing.py'
        with self.assertRaises((ValueError,OSError)):rt.StagedSourceHold(self.m,self.k,[first,missing])
        first.write_bytes(b'fixture verifies no residual read-only HANDLE')
    def test_raw_file_cap_precedes_content_hash(self):
        p=self.file('too_large.bin',b'123456')
        with patch.object(self.m,'handle_hash',side_effect=AssertionError('must not hash')) as hashing:
            with self.assertRaises(ValueError):rt.raw_file(self.m,self.k,p,5)
            hashing.assert_not_called()
    def test_byte_locked_file_identity_can_be_queried_without_read(self):
        p=self.file('exclusive.lock',b'0');stream=p.open('r+b')
        import msvcrt
        h=msvcrt.get_osfhandle(stream.fileno());over=self.m.Overlapped()
        self.assertTrue(self.k.LockFileEx(h,3,0,1,0,ctypes.byref(over)))
        try:
            other=self.m.open_shared(self.k,p)
            try:self.assertEqual(self.m.file_info(self.k,h,p),self.m.file_info(self.k,other,p))
            finally:self.m.checked(self.k.CloseHandle(other))
            with self.assertRaises((OSError,AssertionError)):rt.raw_file(self.m,self.k,p,1024)
        finally:self.m.checked(self.k.UnlockFileEx(h,0,1,0,ctypes.byref(over)));stream.close()

class CanonicalSourceTests(unittest.TestCase):
    def test_all_actual_pins_pass_real_strict_safe_path(self):
        m,k=rt.metadata()
        for path in rt.required_sources():
            self.assertEqual(path.resolve(),path.absolute())
            m.safe_path(path,rt.allowed_source(path))
    def test_retail_source_is_exact_physical_game_root(self):
        self.assertEqual(rt.RETAIL,Path('F:/Programs/Promoter_Game_training/E_work/game'))
        self.assertNotIn(rt.CODE.parent/'game/RelicCoH2.exe',rt.required_sources())
    def test_historical_junction_is_not_approved_root(self):
        with self.assertRaises(ValueError):
            rt.allowed_source(rt.CODE.parent/'game/RelicCoH2.exe')
    def test_private_reparse_guard_remains_strict(self):
        from .production_diagnostic_isolation_v1 import reject_reparse_ancestors
        with self.assertRaises(ValueError):
            reject_reparse_ancestors(rt.CODE.parent/'game')

class FrontendSettleTests(unittest.TestCase):
    def fixture(self,deadline=170,changed=False,late=False):
        now=[10.];calls=[];sleeps=[]
        def auth():
            calls.append(now[0]);return dict(pid=1,birth=2 if changed and len(calls)>1 else 1)
        def sleep(seconds):sleeps.append(seconds);now[0]+=200 if late else seconds
        return now,calls,sleeps,auth,sleep
    def test_fixed_settle_authenticates_same_lifetime_before_and_after(self):
        now,calls,sleeps,auth,sleep=self.fixture()
        proof=run.settle_frontend(auth,170,monotonic=lambda:now[0],sleep=sleep)
        self.assertEqual(calls,[10.,40.]);self.assertEqual(sleeps,[30.])
        self.assertTrue(proof['native_identity_unchanged']);self.assertTrue(proof['no_native_command_sent'])
    def test_settle_budget_shortage_never_sleeps_or_extends(self):
        now,calls,sleeps,auth,sleep=self.fixture()
        with self.assertRaises(ValueError):run.settle_frontend(auth,40.,monotonic=lambda:now[0],sleep=sleep)
        self.assertEqual(sleeps,[])
    def test_changed_original_native_lifetime_fails_before_bootstrap(self):
        now,calls,sleeps,auth,sleep=self.fixture(changed=True)
        with self.assertRaises(ValueError):run.settle_frontend(auth,170,monotonic=lambda:now[0],sleep=sleep)
    def test_slow_OS_wait_exhausting_original_budget_fails(self):
        now,calls,sleeps,auth,sleep=self.fixture(late=True)
        with self.assertRaises(ValueError):run.settle_frontend(auth,170,monotonic=lambda:now[0],sleep=sleep)

class ExactNetworkBindingTests(unittest.TestCase):
    def test_real_existing_deployed_bridge_binding_and_all_sources_pinned(self):
        receipt=rt.network_binding();self.assertEqual(receipt['hook_sha256'],rt.NETWORK_DLL_SHA)
        self.assertIn(rt.NETWORK_DLL,set(rt.required_sources()))
        for p in (rt.NETWORK/'source').rglob('*'):
            if p.is_file():self.assertIn(p,set(rt.required_sources()))
    def test_changed_ready_binding_refused(self):
        with patch.object(Path,'read_bytes',return_value=b'changed original'):
            with self.assertRaises(ValueError):rt.network_binding()
    def test_no_global_environment_mutation_during_source_binding(self):
        before=dict(os.environ);rt.network_binding();self.assertEqual(dict(os.environ),before)

if __name__=='__main__':unittest.main()
