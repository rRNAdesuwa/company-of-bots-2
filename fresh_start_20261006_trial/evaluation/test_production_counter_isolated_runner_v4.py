"""Offline admission/staging-assembly checks; no native instance or admission."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import ctypes
import json
import unittest
import uuid
from . import run_production_counter_isolated_v4 as run
from . import trial_backend_counter_diagnostic_v4 as backend
from . import production_counter_isolated_runtime_v4 as runtime

class WorkerAdmissionTests(unittest.TestCase):
    def fixture(self,*,sha='a'*64,parent_changed=False,wrong_worker=False,in_job=True,wrong_lock=False,wrong_publication=False,used_publication=False):
        identifier='d'*32;ready='f'*64
        reference=dict(path='offline fixture READY',sha256=ready)
        parent=dict(pid=999,exe=str(run.PY.resolve()),create_time=1.,argv=
            [str(run.PY.resolve()),'-B',str(run.ENTRY),'--identifier',identifier,
             '--source-ready-sha256',ready,'--execute'])
        publication=run.PRIVATE_ROOT/identifier
        admitted=dict(identifier=identifier,source_ready=reference,parent_identity=parent,
            diagnostic_lock_file=dict(volume=1,file_id='fixture original FileID'),
            counter_publication_directory=str(run.PRIVATE_ROOT/('e'*32) if wrong_publication else publication))
        def membership(process,job,flag):
            self.assertEqual(process,ctypes.c_void_p(-1).value)
            ctypes.cast(flag,ctypes.POINTER(ctypes.c_long)).contents.value=int(in_job);return True
        k=SimpleNamespace(CloseHandle=lambda h:True,IsProcessInJob=membership)
        m=SimpleNamespace(open_shared=lambda k,p:1,checked=lambda x:x,
            file_info=lambda k,h,p:dict(volume=2 if wrong_lock else 1,file_id='fixture original FileID'))
        gate=SimpleNamespace(m=m,k=k,reference=reference,check=lambda:None,close=lambda:None)
        process=SimpleNamespace(ppid=lambda:999,cmdline=lambda:
            ['wrong'] if wrong_worker else [str(run.PY.resolve()),'-B',str(run.ENTRY),'--worker',
                '--identifier',identifier,'--source-ready-sha256',ready,'--admission-sha256',sha])
        reports=[]
        def save(m,k,path,value):reports.append((Path(path).name,value));return dict(path=str(path),sha256='saved fixture')
        with patch.object(run,'SourceGate',return_value=gate),\
             patch.object(run,'require_empty_publication',side_effect=ValueError('existing receipt') if used_publication else None,return_value=publication),\
             patch.object(run,'raw_file',return_value=(json.dumps(admitted).encode(),dict(sha256='a'*64))),\
             patch.object(run,'identity',return_value={**parent,'create_time':2.} if parent_changed else parent),\
             patch.object(run,'windows_api',return_value=k),\
             patch.object(run,'publish',side_effect=save),\
             patch('psutil.Process',return_value=process),\
             patch.object(backend,'make_backend',side_effect=RuntimeError('offline staging refusal')) as stage:
            result=run.worker(identifier,ready,sha)
        return result,reports,stage.call_count
    def refused(self,**kwargs):
        result,reports,count=self.fixture(**kwargs)
        self.assertEqual((result,count),(2,0))
        self.assertEqual([name for name,_ in reports],['WORKER_FAILED.json','WORKER_REPORT.json'])
        self.assertFalse(reports[-1][1]['native_started'])
    def test_admission_sha_before_backend(self):self.refused(sha='b'*64)
    def test_parent_birth_before_backend(self):self.refused(parent_changed=True)
    def test_worker_argv_before_backend(self):self.refused(wrong_worker=True)
    def test_original_job_before_backend(self):self.refused(in_job=False)
    def test_original_lock_before_backend(self):self.refused(wrong_lock=True)
    def test_foreign_publication_before_backend(self):self.refused(wrong_publication=True)
    def test_used_publication_before_backend(self):self.refused(used_publication=True)
    def test_staging_refusal_persists_failure_without_capture(self):
        result,reports,count=self.fixture();self.assertEqual((result,count),(2,1))
        self.assertNotIn('callback_sequence',reports[-1][1]);self.assertTrue(reports[-1][1]['errors'])

class SourceIntegrationTests(unittest.TestCase):
    def test_actual_assembly_wraps_cost_queue_counter_once_in_order(self):
        source='a'*64;combined=backend.assemble_counter_scar(source)
        names=['PromoterProduction_InstallCostShapeCallbackCandidate_v3',
               'PromoterProduction_InstallOwnQueueCallback_v1',
               'PromoterProduction_InstallOwnResourceCounterCallback_v1']
        calls=[n+'({diagnostic_only=true,source_sha256="'+source+'"' for n in names]
        self.assertTrue(all(combined.count(c)==1 for c in calls))
        self.assertEqual(sorted(combined.index(c) for c in calls),[combined.index(c) for c in calls])
        self.assertTrue('function PromoterProduction_OwnResourceCounterShape_v1' in combined)
    def test_bad_source_sha_refused_before_any_scar_read(self):
        with patch.object(Path,'read_text',side_effect=AssertionError('must not read')):
            with self.assertRaises(ValueError):backend.assemble_counter_scar('wrong')
    def test_actual_dependency_graph_includes_all_new_layers(self):
        pins=set(runtime.required_sources());self.assertEqual(len(pins),len(set(pins)))
        required=['run_production_counter_isolated_v4.py','trial_backend_counter_diagnostic_v4.py',
            'production_counter_isolated_runtime_v4.py','production_counter_callback_transport_v1.py',
            'production_counter_root_serialization_v1.py','production_counter_root_publisher_v1.py',
            'production_own_resource_counter_ack_receipt_v1.py']
        self.assertTrue(all(runtime.CODE/'evaluation'/n in pins for n in required))
        self.assertTrue(all(runtime.CODE/'scar'/n in pins for n in
            ('production_own_queue_census_v2.scar','production_own_queue_callback_v1.scar',
             'production_own_resource_counter_shape_v1.scar','production_own_resource_counter_callback_v1.scar')))
        self.assertEqual(runtime.READY,runtime.CODE/'ops/production_counter_isolated_v4/SOURCE_READY.json')
    def test_real_existing_offline_publication_refuses_parent_before_sourcegate(self):
        identifier=uuid.uuid4().hex;directory=run.PRIVATE_ROOT/identifier
        directory.mkdir(parents=True,exist_ok=False)
        (directory/'COUNTER_RECEIPT.json').write_bytes(b'offline partial retained\n')
        with patch.object(run,'SourceGate',side_effect=AssertionError('must not reach READY')):
            with self.assertRaisesRegex(ValueError,'cannot be reused'):run.run(identifier,'a'*64)
        self.assertEqual((directory/'COUNTER_RECEIPT.json').read_bytes(),b'offline partial retained\n')
    def test_invalid_uuid_refused_without_source_or_backend(self):
        with patch.object(run,'SourceGate',side_effect=AssertionError('must not reach READY')):
            with self.assertRaises(ValueError):run.run('../not-a-uuid','a'*64)

if __name__=='__main__':unittest.main()
