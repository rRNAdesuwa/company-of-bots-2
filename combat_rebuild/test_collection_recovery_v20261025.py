import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import psutil
from .collection_recovery_v20261025 import snapshot_native_lifetimes,recovery_permission,available_launches
from .startup_lease_v2 import StartupLease


class Checks(unittest.TestCase):
    def test_process_exit_during_inventory(self):
        class Vanished:
            def name(self):raise psutil.NoSuchProcess(123)
        class Native:
            pid=456
            def name(self):return 'RelicCOH2.exe'
            def create_time(self):return 42
        self.assertEqual(snapshot_native_lifetimes([Vanished(),Native()]),{456:42})

    def test_null_cleanup_no_secondary_failure(self):
        with tempfile.TemporaryDirectory() as d:
            r=recovery_permission(dict(failure='NoSuchProcess: gone',cleanup=None),d)
            self.assertTrue(r['allowed'])

    def test_started_native_unknown_cleanup_not_retryable(self):
        with tempfile.TemporaryDirectory() as d:
            r=recovery_permission(dict(failure='NoSuchProcess: gone',session=dict(pid=12,create_time=1),cleanup=None),d)
            self.assertFalse(r['allowed'])

    def test_staging_does_not_consume_lock_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);lease=StartupLease(p/'lease',p/'receipt.json',lane=0,timeout_seconds=.1)
            lease._started=time.monotonic()-8000
            lease.acquire();self.assertTrue(lease.held)
            self.assertGreater(lease.receipt['pre_acquire_preparation_seconds'],7999)
            self.assertLess(lease.receipt['wait_wall_seconds'],.1)
            lease.release('test')

    def test_target_reservation(self):
        self.assertEqual(available_launches(2000,501,0),8)
        self.assertEqual(available_launches(2000,1995,4),1)
        self.assertEqual(available_launches(2000,1995,5),0)
        self.assertEqual(available_launches(2000,2000,0),0)

    def test_unclassified_integrity_error_stays_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            with patch('psutil.Process',side_effect=psutil.NoSuchProcess(123)):
                r=recovery_permission(dict(failure='ValueError: source identity differs',session=dict(pid=123,create_time=1),
                    cleanup=dict(private_native_gone=True,ports_released=True,loose_files_restored=True)),d)
            self.assertFalse(r['allowed'])


if __name__=='__main__':unittest.main()
