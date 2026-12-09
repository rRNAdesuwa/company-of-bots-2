"""Root actual Windows component tests using only private Python fixtures.

These do not launch COH2, test native costs, perform independent QA, or create
a production SOURCE_READY. All fixture evidence and sources are retained.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest
import uuid

from .production_diagnostic_owned_job_candidate_v2 import CODE, PYTHON, run_owned_python_budget

WORKER = '''import json,os,subprocess,sys,time
from pathlib import Path
import psutil
case,root=sys.argv[1],Path(sys.argv[2])
evidence=dict(fixture_only=True,native_game_launch_count=0,pid=os.getpid(),
 create_time=psutil.Process().create_time(),python=psutil.Process().exe(),argv=psutil.Process().cmdline())
if case in ('descendant','tree_timeout'):
 leaf=subprocess.Popen([sys.executable,'-B',__file__,'leaf',str(root)],creationflags=0x08000000,close_fds=True)
 evidence['child_pid']=leaf.pid
if case=='source_write':
 try:
  with open(__file__,'wb') as stream:stream.write(b'FIXTURE WRITE SHOULD HAVE BEEN BLOCKED')
  evidence['original_source_write_blocked']=False
 except PermissionError:evidence['original_source_write_blocked']=True
path=root/(case+'_'+str(os.getpid())+'.json')
with path.open('x',encoding='ascii') as stream:json.dump(evidence,stream);stream.flush();os.fsync(stream.fileno())
if case in ('timeout','tree_timeout','leaf'):time.sleep(60)
else:time.sleep(.35)
if case=='exit42':sys.exit(42)
'''


@unittest.skipUnless(os.name == 'nt', 'actual Windows HANDLE and job tests')
class OwnedWindowsJobTests(unittest.TestCase):
    records = []

    @classmethod
    def setUpClass(cls):
        cls.root = CODE/'audit'/('DIAGNOSTIC_SUPERVISOR_FIXTURE_'+uuid.uuid4().hex)
        cls.root.mkdir(exist_ok=False)
        cls.worker = cls.root/'worker.py'
        with cls.worker.open('xb') as stream:
            stream.write(WORKER.encode('ascii')); stream.flush(); os.fsync(stream.fileno())
        cls.worker_sha = hashlib.sha256(cls.worker.read_bytes()).hexdigest()

    def execute(self, case, *, budget=5):
        result = run_owned_python_budget(self.worker, worker_sha256=self.worker_sha,
            arguments=[case, str(self.root)], budget_seconds=budget, cleanup_seconds=5)
        self.records.append(dict(case=case, result=result))
        self.assertTrue(result['all_owned_job_members_gone'])
        self.assertTrue(result['original_job_process_thread_source_HANDLES_closed'])
        self.assertTrue(result['process_signal_verified_on_original_HANDLE'])
        self.assertTrue(result['source_identity_held_stable'])
        self.assertEqual(result['native_game_launch_count'], 0)
        self.assertFalse(result['SOURCE_READY'])
        self.assertTrue(result['process']['actual_identity_verified_after_resume'])
        self.assertEqual(hashlib.sha256(self.worker.read_bytes()).hexdigest(), self.worker_sha)
        self.assertTrue(any(self.root.glob(case+'_*.json')), 'actual fixture start receipt missing')
        return result

    def test_actual_normal_owned_worker_completion(self):
        result=self.execute('normal')
        self.assertEqual(result['status'], 'OWNED_PYTHON_FIXTURE_CLOSED')
        self.assertEqual(result['exit_code'], 0)
        self.assertEqual(result['members_before_cleanup'], [])
        self.assertNotIn('terminated_only_original_owned_job', result['events'])

    def test_actual_timeout_controls_only_original_job(self):
        result=self.execute('timeout',budget=2)
        self.assertEqual(result['status'], 'FAILED_TIMEOUT_CLOSED')
        self.assertIn(result['process']['pid'], result['members_before_cleanup'])
        self.assertTrue(all(row.get('name') in ('python.exe','conhost.exe') or
                            row.get('identity')=='UNKNOWN_EXITED' for row in result['owned_member_identities']))
        self.assertIn('terminated_only_original_owned_job',result['events'])

    def test_actual_descendant_inherited_job_surviving_worker_exit_is_closed(self):
        result=self.execute('descendant')
        self.assertEqual(result['status'], 'FAILED_RESIDUAL_DESCENDANTS_CLOSED')
        parent=json.loads(next(self.root.glob('descendant_*.json')).read_text())
        self.assertIn(parent['child_pid'], result['members_before_cleanup'])
        self.assertNotIn(parent['pid'], result['members_before_cleanup'])
        self.assertTrue(any(self.root.glob('leaf_*.json')))

    def test_actual_parent_and_descendant_timeout_no_external_PID_control(self):
        result=self.execute('tree_timeout',budget=2)
        self.assertEqual(result['status'], 'FAILED_TIMEOUT_CLOSED')
        parent=json.loads(next(self.root.glob('tree_timeout_*.json')).read_text())
        self.assertTrue({parent['pid'],parent['child_pid']}.issubset(result['members_before_cleanup']))
        self.assertTrue(all(row.get('name') in ('python.exe','conhost.exe') or
                            row.get('identity')=='UNKNOWN_EXITED' for row in result['owned_member_identities']))

    def test_actual_nonzero_exit_preserves_failure_not_success(self):
        result=self.execute('exit42')
        self.assertEqual(result['status'],'FAILED_WORKER_EXIT_CLOSED')
        self.assertEqual(result['exit_code'],42)

    def test_actual_source_HANDLE_denies_worker_write_for_whole_lifetime(self):
        result=self.execute('source_write')
        self.assertEqual(result['status'],'OWNED_PYTHON_FIXTURE_CLOSED')
        proof=json.loads(next(self.root.glob('source_write_*.json')).read_text())
        self.assertTrue(proof['original_source_write_blocked'])

    def test_wrong_source_sha_prevents_process_creation(self):
        with self.assertRaises(ValueError):
            run_owned_python_budget(self.worker,worker_sha256='f'*64,budget_seconds=1)
        self.assertEqual(hashlib.sha256(self.worker.read_bytes()).hexdigest(),self.worker_sha)
        self.records.append(dict(case='wrong_source_sha',rejected_before_process_creation=True))

    def test_outside_trial_worker_never_launched(self):
        with self.assertRaises((ValueError,RuntimeError)):
            run_owned_python_budget(Path(__file__).resolve().parent.parent.parent/'outside.py',
                                    worker_sha256='f'*64,budget_seconds=1)
        self.records.append(dict(case='outside_trial_source',rejected_before_process_creation=True))

    def test_invalid_budget_or_literal_args_never_launched(self):
        for budget,args in ((float('inf'),[]),(241,[]),(True,[]),(1,['\0'])):
            with self.subTest(budget=budget),self.assertRaises(ValueError):
                run_owned_python_budget(self.worker,worker_sha256=self.worker_sha,
                                        arguments=args,budget_seconds=budget)
        self.records.append(dict(case='invalid_limit_or_arguments',rejected_before_process_creation=True))


if __name__ == '__main__':
    started=time.monotonic()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(OwnedWindowsJobTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    proof=dict(schema='root_actual_owned_Python_Windows_job_component_tests_v1',at=time.time(),
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        elapsed_seconds=time.monotonic()-started,status='PASS' if result.wasSuccessful() and not result.skipped else 'FAILED',
        command=[str(PYTHON),'-B','-m','evaluation.test_production_diagnostic_owned_job_candidate_v2'],
        cwd=str(CODE),root_actual_execution=True,independent_execution=False,
        actual_fixture_only=True,native_game_launch_count=0,native_cost_or_availability_verified=False,
        SOURCE_READY=False,production_backend_deployed=False,
        original_sources_preserved=True,fixture_root=str(OwnedWindowsJobTests.root),
        fixture_worker_sha256=OwnedWindowsJobTests.worker_sha,records=OwnedWindowsJobTests.records,
        component_source_sha256=hashlib.sha256((Path(__file__).parent/'production_diagnostic_owned_job_candidate_v2.py').read_bytes()).hexdigest(),
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        primary_Windows_API_documentation=[
            'https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-setinformationjobobject',
            'https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information',
            'https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-createprocessw'])
    path=OwnedWindowsJobTests.root/'ROOT_TEST_RESULT.json'
    raw=(json.dumps(proof,ensure_ascii=True,indent=2)+'\n').encode('ascii')
    with path.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    assert json.loads(path.read_bytes())==proof
    print(json.dumps(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),tests=result.testsRun,status=proof['status'])))
    sys.exit(0 if proof['status']=='PASS' else 1)
