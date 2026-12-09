"""Actual Windows files/handles only; no game, service or storage-lock control."""
import copy
import json
import unittest
import uuid
from pathlib import Path
from .production_counter_root_serialization_v1 import encode_counter_diagnostic_root
from .production_counter_root_publisher_v1 import publish_exact_counter_root, PRIVATE_ROOT
from .production_cost_isolated_runtime_v12 import metadata, DATA
from . import test_production_own_resource_counter_ack_receipt_v1 as fixtures


class ExactPublisherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.k=metadata()
        cls.m.safe_path(DATA,DATA)
        PRIVATE_ROOT.mkdir(parents=True,exist_ok=True)
        cls.m.safe_path(PRIVATE_ROOT,DATA)

    def setUp(self):
        fixture=fixtures.CounterACKTests();fixture.setUp()
        self.encoded=encode_counter_diagnostic_root(fixture.records,context={'offline_fixture':True},**fixture.bindings)
        self.run=PRIVATE_ROOT/uuid.uuid4().hex;self.run.mkdir()

    def publish(self,encoded=None,directory=None):
        return publish_exact_counter_root(self.m,self.k,self.run if directory is None else directory,
                                          self.encoded if encoded is None else encoded)

    def test_actual_exact_bytes_sha_and_original_file_readback(self):
        result=self.publish();path=Path(result['reference']['path'])
        self.assertEqual(path.read_bytes(),self.encoded['serialized_root_bytes'])
        self.assertEqual(result['reference']['sha256'],self.encoded['serialized_root_sha256'])
        self.assertTrue(result['reference']['original_same_FD_SHARE7_stable'])
        self.assertFalse(result['rewrapped_or_appended']);self.assertFalse(result['native_execution'])
        self.assertFalse(json.loads(path.read_bytes())['full_runner_source_closure_verified'])

    def test_existing_complete_or_partial_file_never_rewritten(self):
        path=self.run/'COUNTER_RECEIPT.json';path.write_bytes(b'partial-preserve')
        with self.assertRaises(FileExistsError):self.publish()
        self.assertEqual(path.read_bytes(),b'partial-preserve')

    def test_changed_sha_count_and_flags_fail_before_creation(self):
        for key,value in [('serialized_root_sha256','f'*64),('serialized_root_byte_count',True),
                          ('fixed_root_byte_cap',65*1024**2),('native_execution',True),
                          ('full_runner_source_closure_verified',True)]:
            encoded=copy.copy(self.encoded);encoded[key]=value
            with self.assertRaises(ValueError):self.publish(encoded)
            self.assertFalse((self.run/'COUNTER_RECEIPT.json').exists())

    def test_foreign_nonuuid_and_relative_directories_refused(self):
        for directory in (DATA,self.run/'child',PRIVATE_ROOT/'not-a-uuid',Path('relative')):
            with self.assertRaises(ValueError):self.publish(directory=directory)

    def test_extra_wrapper_package_key_refused(self):
        encoded=copy.copy(self.encoded);encoded['duplicate_receipt']=self.encoded
        with self.assertRaises(ValueError):self.publish(encoded)
        self.assertFalse((self.run/'COUNTER_RECEIPT.json').exists())

    def test_closed_original_reader_handles_allow_exclusive_readback(self):
        result=self.publish();path=Path(result['reference']['path'])
        h=self.k.CreateFileW(str(path),0x80000000,0,None,3,0x08000000,None)
        import ctypes
        self.assertNotEqual(h,ctypes.c_void_p(-1).value)
        self.m.checked(self.k.CloseHandle(h))


if __name__=='__main__':unittest.main()
