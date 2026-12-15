"""Offline dispatcher and junction lifecycle regressions. No live game required."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import isolated_stage as stage

ROOT=Path(__file__).resolve().parent


@unittest.skipUnless(sys.platform=="win32", "Windows game bridge")
class HomeTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "requires WinLibs")
    def test_soviet_dispatch_observations_and_return(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            env={k:v for k,v in os.environ.items() if not k.startswith("COH2_GYM_")}
            env.update(TEMP=work,TMP=work)
            test=Path(work)/"test_home.exe"
            subprocess.run(["g++","-std=c++20","-O1",str(ROOT/"base_audit/test_home.cpp"),"-o",str(test)],
                           check=True,env=env)
            subprocess.run([str(test)],check=True,env=env,cwd=work)

    def test_archive_junction_cleanup_after_failure(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            source=Path(work)/"seed"
            source.mkdir()
            data=source/"Data.sga"
            data.write_bytes(b"source")
            old=os.environ.get("COH2_GYM_ARCHIVES")
            with patch.object(stage,"ARCHIVES",source), self.assertRaisesRegex(RuntimeError,"test exit"):
                with stage.private_archive_pool():
                    link=Path(os.environ["COH2_GYM_ARCHIVES"])
                    self.assertTrue(link.is_junction())
                    self.assertTrue(data.samefile(link/"Data.sga"))
                    raise RuntimeError("test exit")
            self.assertFalse(link.parent.exists())
            self.assertEqual(data.read_bytes(),b"source")
            self.assertEqual(os.environ.get("COH2_GYM_ARCHIVES"),old)

    def test_cleanup_rejects_source(self):
        with self.assertRaises(ValueError):
            stage._checked_root(stage.ARCHIVES)


if __name__=="__main__":
    unittest.main()
