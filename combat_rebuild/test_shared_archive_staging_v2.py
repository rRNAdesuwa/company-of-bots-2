from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib,os,unittest
from . import shared_archive_staging_v2 as staging

class Sharing(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(dir=Path(__file__).parent)
        self.root=Path(self.tmp.name).resolve();self.source=self.root/'source';self.pool=self.root/'pool'
        self.source.mkdir();self.pool.mkdir();self.original=self.source/'unit.sga';self.original.write_bytes(b'immutable archive fixture'*100)
        self.base=self.pool/'fixture.sga';__import__('shutil').copy2(self.original,self.base)
        stat=self.original.stat();self.plan=dict(source_root=str(self.source),pool_root=str(self.pool),archives={'unit.sga':dict(
            cache=str(self.base),sha256=hashlib.sha256(self.base.read_bytes()).hexdigest(),bytes=stat.st_size,
            source_mtime_ns=stat.st_mtime_ns,source_file_id=stat.st_ino,cache_mtime_ns=self.base.stat().st_mtime_ns)})
        self.mock=patch.object(staging,'plan',return_value=self.plan);self.mock.start()

    def tearDown(self):
        self.mock.stop();self.tmp.cleanup()

    def test_shared_content_no_per_game_copy(self):
        target=self.root/'one.sga';staging.archive_link(self.original,target)
        self.assertTrue(target.samefile(self.base));self.assertEqual(target.read_bytes(),self.original.read_bytes())

    def test_link_failure_never_degrades_to_full_copy(self):
        target=self.root/'failed.sga'
        with patch.object(staging.os,'link',side_effect=OSError(1142,'hard link limit')):
            with self.assertRaisesRegex(RuntimeError,'full-copy fallback prohibited'):
                staging.archive_link(self.original,target)
        self.assertFalse(target.exists())

    def test_rotates_before_ntfs_limit_into_one_shared_replica(self):
        for i in range(899):os.link(self.base,self.pool/f'count_{i}')
        self.assertEqual(self.base.stat().st_nlink,900)
        first=self.root/'one.sga';second=self.root/'two.sga'
        staging.archive_link(self.original,first);staging.archive_link(self.original,second)
        replica=self.pool/'fixture_replica_0001.sga'
        self.assertTrue(first.samefile(replica) and second.samefile(replica))
        self.assertFalse(first.samefile(self.base));self.assertEqual(first.read_bytes(),self.original.read_bytes())

    def test_existing_replica_does_not_read_contended_global_lock(self):
        import msvcrt
        from . import shared_archive_staging_v1 as old
        with (self.pool/'replica.lock').open('w+b') as f:
            f.write(b'0');f.flush();f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
            try:
                with patch.object(old,'plan',return_value=self.plan):
                    with self.assertRaises(RuntimeError) as error:
                        old.archive_link(self.original,self.root/'old.sga')
                self.assertIsInstance(error.exception.__cause__,OSError)
                staging.archive_link(self.original,self.root/'new.sga')
                self.assertTrue((self.root/'new.sga').samefile(self.base))
            finally:
                f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

    def test_changed_source_is_rejected(self):
        self.original.write_bytes(b'changed')
        with self.assertRaises(AssertionError):staging.archive_link(self.original,self.root/'bad.sga')

if __name__=='__main__':unittest.main()
