"""Offline entry failure tests; actual Windows diagnostic lock, no game launch."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import ctypes
import msvcrt
import tempfile
import unittest
from . import run_production_cost_isolated_v1 as entry
from . import production_diagnostic_isolation_v1 as isolation
from . import trial_backend_cost_diagnostic_v1 as backend

class AckTests(unittest.TestCase):
    def test_exact_optional_bom_and_terminator(self):
        for prefix in (b"",b"\xef\xbb\xbf"):
            for suffix in (b"",b"\n",b"\r\n"):
                self.assertEqual(entry.acknowledgement_line(prefix+b"12|ok|x=1"+suffix,12,"x=1"),b"x=1")
    def test_extra_lines_and_terminators_rejected(self):
        for raw in (b"12|ok|x=1\n\n",b"12|ok|x=1\r",b"12|ok|x=1\nother",b"12|ok|x=1\r\n\r\n"):
            with self.subTest(raw=raw),self.assertRaises(ValueError):entry.acknowledgement_line(raw,12,"x=1")
    def test_partial_bom_rejected(self):
        for prefix in (b"\xef",b"\xbb\xbf",b"\xef\xef\xbb\xbf"):
            with self.subTest(prefix=prefix),self.assertRaises(ValueError):entry.acknowledgement_line(prefix+b"12|ok|x=1",12,"x=1")
    def test_wrong_sequence_status_message_rejected(self):
        for raw in (b"13|ok|x=1",b"12|error|x=1",b"12|ok|x=2",b"12|ok"):
            with self.subTest(raw=raw),self.assertRaises(ValueError):entry.acknowledgement_line(raw,12,"x=1")

class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.data=Path(self.tmp.name);self.identifier="f"*32
        self.parent=self.data/"diagnostics/production_cost_native_v1"
        self.output=self.parent/self.identifier/"run"
        self.m,self.k=entry.load_metadata()
        real_paths=isolation.diagnostic_paths
        self.patches=[patch.object(entry,"DATA",self.data),
            patch.object(entry,"verify_ready",return_value=({},dict(sha256="a"*64))),
            patch.object(isolation,"diagnostic_paths",side_effect=lambda i,o:real_paths(i,o,data=self.data)),
            patch("psutil.process_iter",return_value=[])]
        for p in self.patches:p.start();self.addCleanup(p.stop)
    def assert_lock_released(self):
        path=self.parent/"diagnostic_instance_v1.lock"
        with path.open("r+b") as f:
            h=msvcrt.get_osfhandle(f.fileno());over=self.m.Overlapped()
            self.assertTrue(self.k.LockFileEx(h,3,0,1,0,ctypes.byref(over)))
            self.m.checked(self.k.UnlockFileEx(h,0,1,0,ctypes.byref(over)))
    def test_plan_does_not_create_lock_paths_or_stage(self):
        with patch.object(backend,"make_backend")as stage:
            result=entry.run(self.identifier,"a"*64,False)
        self.assertFalse(result["staging"]);self.assertFalse(self.parent.exists());stage.assert_not_called()
    def test_staging_failure_closes_actual_os_lock_and_records_failure(self):
        with patch.object(backend,"make_backend",side_effect=ValueError("fixture staging fail")):
            result=entry.run(self.identifier,"a"*64,True)
        self.assertIn("fixture staging fail",result["failure"]);self.assert_lock_released()
        import json
        report=json.loads((self.output/"REPORT.json").read_text())
        self.assertTrue(report["all_original_native_and_diagnostic_lock_closed"])
        self.assertFalse(report["training_eligible"]);self.assertTrue((self.output/"FAILED.json").exists())
    def test_old_unclosed_directory_blocks_before_stage_and_releases_lock(self):
        (self.parent/("e"*32)/"run").mkdir(parents=True)
        with patch.object(backend,"make_backend")as stage,self.assertRaisesRegex(RuntimeError,"no closure report"):
            entry.run(self.identifier,"a"*64,True)
        stage.assert_not_called();self.assert_lock_released();self.assertFalse(self.output.exists())
    def test_launch_exception_is_not_native_closure_proof(self):
        fake=SimpleNamespace(configuration=None,launch=lambda *a:(_ for _ in()).throw(ValueError("fixture launch fail")))
        with patch.object(backend,"make_backend",return_value=(fake,None,None,{})), \
             patch.object(isolation,"verify_staged_paths",return_value={}):
            result=entry.run(self.identifier,"a"*64,True)
        self.assertIn("fixture launch fail",result["failure"]);self.assert_lock_released()
        import json
        report=json.loads((self.output/"REPORT.json").read_text())
        self.assertFalse(report["all_original_native_and_diagnostic_lock_closed"])
    def test_existing_report_incomplete_closure_blocks_new_game(self):
        old=self.parent/("e"*32)/"run";old.mkdir(parents=True)
        (old/"REPORT.json").write_text('{"all_original_native_and_diagnostic_lock_closed":false}')
        with patch.object(backend,"make_backend")as stage,self.assertRaisesRegex(RuntimeError,"not completely closed"):
            entry.run(self.identifier,"a"*64,True)
        stage.assert_not_called();self.assert_lock_released()

if __name__=="__main__":unittest.main()
