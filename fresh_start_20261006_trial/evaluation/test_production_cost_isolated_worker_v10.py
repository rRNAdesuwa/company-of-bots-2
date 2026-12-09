"""Negative full-worker admission fixtures: no backend/game is executed."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import ctypes
import json
import unittest
from . import run_production_cost_isolated_v10 as run
from . import trial_backend_cost_diagnostic_v10 as backend

class WorkerAdmissionTests(unittest.TestCase):
    def fixture(self,*,sha='a'*64,parent_changed=False,wrong_worker=False,in_job=True,wrong_lock=False):
        identifier='d'*32;ready='f'*64
        reference=dict(path='fake source-only fixture READY',sha256=ready)
        parent=dict(pid=999,exe=str(run.PY.resolve()),create_time=1.,argv=
            [str(run.PY.resolve()),'-B',str(run.ENTRY),'--identifier',identifier,
             '--source-ready-sha256',ready,'--execute'])
        admitted=dict(identifier=identifier,source_ready=reference,parent_identity=parent,
            diagnostic_lock_file=dict(volume=1,file_id='fixture original FileID'))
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
             patch.object(run,'raw_file',return_value=(json.dumps(admitted).encode(),dict(sha256='a'*64))),\
             patch.object(run,'identity',return_value={**parent,'create_time':2.} if parent_changed else parent),\
             patch.object(run,'windows_api',return_value=k),\
             patch.object(run,'publish',side_effect=save),\
             patch('psutil.Process',return_value=process),\
             patch.object(backend,'make_backend',side_effect=RuntimeError('isolated staging fixture failure')) as stage:
            result=run.worker(identifier,ready,sha)
        return result,reports,stage.call_count
    def assert_failed_before_stage(self,**kwargs):
        result,reports,count=self.fixture(**kwargs)
        self.assertEqual(result,2);self.assertEqual(count,0)
        self.assertEqual([name for name,_ in reports],['WORKER_FAILED.json','WORKER_REPORT.json'])
        report=reports[-1][1];self.assertFalse(report['training_eligible'])
        self.assertEqual(report['status'],'FAILED_DIAGNOSTIC');self.assertTrue(report['errors'])
    def test_changed_admission_sha_refused_before_staging(self):self.assert_failed_before_stage(sha='b'*64)
    def test_changed_exact_parent_birth_refused_before_staging(self):self.assert_failed_before_stage(parent_changed=True)
    def test_wrong_actual_worker_argv_refused_before_staging(self):self.assert_failed_before_stage(wrong_worker=True)
    def test_worker_outside_creating_job_refused_before_staging(self):self.assert_failed_before_stage(in_job=False)
    def test_changed_original_lock_FileID_refused_before_staging(self):self.assert_failed_before_stage(wrong_lock=True)
    def test_staging_failure_persists_FAILED_and_never_claims_capture(self):
        result,reports,count=self.fixture();self.assertEqual(result,2);self.assertEqual(count,1)
        report=reports[-1][1];self.assertFalse(report['native_started'])
        self.assertNotIn('callback_sequence',report);self.assertIn('isolated staging fixture failure',report['errors'][0])

if __name__=='__main__':unittest.main()
