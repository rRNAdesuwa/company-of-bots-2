import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import dataclass,field
from types import SimpleNamespace as NS
from unittest.mock import patch
from . import owned_cleanup_reconcile_20261025 as reconcile
from . import owned_shutdown_wait_20261025 as wait

@dataclass
class Session:
    pid:int=123
    create_time:float=456.
    ownership_token:str='private-token'
@dataclass
class Evidence:
    process_exited:bool=False
    ports_released:bool=False
    loose_files_restored:bool=True
    residual_pids:tuple=(123,)
    residual_ports:tuple=()
    residual_files:tuple=()
    details:dict=field(default_factory=dict)

class Checks(unittest.TestCase):
    def shutdown(self,evidence,alive):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp).resolve();clock=[0.]
            state=NS(job_dir=output,executable=output/'physical_instance/engine/Coh2Battle.exe',create_time=456.)
            adapter=NS(_state=lambda session:state,shutdown=lambda session:evidence)
            wait.install(adapter,output,timeout=1.,clock=lambda:clock[0],sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
            with patch.object(wait,'same_process',side_effect=alive):result=adapter.shutdown(Session())
            return result,clock[0]
    def test_late_exit_rechecks_actual_identity(self):
        result,elapsed=self.shutdown(Evidence(),[True,True,False,False])
        self.assertTrue(result.process_exited);self.assertTrue(result.ports_released);self.assertEqual(elapsed,.5)
    def test_live_process_never_marked_clean(self):
        result,elapsed=self.shutdown(Evidence(),lambda *a:True)
        self.assertFalse(result.process_exited);self.assertEqual(elapsed,1.)
    def test_unrestored_files_ports_or_other_process_are_not_overridden(self):
        for e in (Evidence(loose_files_restored=False),Evidence(residual_files=('x',)),Evidence(residual_ports=(80,)),Evidence(residual_pids=(124,))):
            with self.subTest(e=e):
                result,elapsed=self.shutdown(e,lambda *a:False)
                self.assertFalse(result.process_exited);self.assertEqual(elapsed,0.)
    def fixture(self,root):
        ep=root/'lane_06/episode_034';ep.mkdir(parents=True);receipt=ep/'FRONTEND_STARTUP_LEASE_V81.json'
        session=dict(pid=123,create_time=456.,ownership_token='private-token')
        lease=dict(worker_pid=789,lane=6,status='released',release_reason='failed_bootstrap_cleanup_incomplete_next_start_blocked',phases=[dict(name='native_launched',native_pid=123,create_time=456.)])
        life=dict(output=str(ep),stage='failed',failure='ValueError: real AI bootstrap failed: timeout',session=session,
            executable=str(ep/'physical_instance/engine/Coh2Battle.exe'),shutdown=dict(loose_files_restored=True,residual_files=[],residual_ports=[],residual_pids=[123]))
        for name,value in [('FRONTEND_STARTUP_LEASE_V81.json',lease),('LIVE_AI_LIFECYCLE_V90.json',life),('COLLECTION_RESULT.json',dict(session=session))]:
            (ep/name).write_text(json.dumps(value))
        return dict(receipt_path=str(receipt),worker_pid=789,lane=6,observed_at=500.),life,ep
    def test_stale_block_requires_live_resource_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();marker,life,ep=self.fixture(root)
            with patch.object(reconcile,'same_process',return_value=True):
                self.assertFalse(reconcile.assess(marker,root)['verified'])
            with patch.object(reconcile,'same_process',return_value=False),patch.object(reconcile.psutil,'Process',side_effect=reconcile.psutil.NoSuchProcess(789)):
                self.assertTrue(reconcile.assess(marker,root)['verified'])
                life['shutdown']['loose_files_restored']=False
                (ep/'LIVE_AI_LIFECYCLE_V90.json').write_text(json.dumps(life))
                with self.assertRaises(AssertionError):reconcile.assess(marker,root)
    def test_foreign_path_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):reconcile.assess(dict(receipt_path=str(Path(temp).parent/'foreign/FRONTEND_STARTUP_LEASE_V81.json')),Path(temp))

    def test_stale_marker_is_archived_only_after_actual_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp).resolve();root=base/'games';root.mkdir();marker,life,ep=self.fixture(root)
            locks=base/'locks';locks.mkdir();path=locks/'frontend_bootstrap_v81.blocked.json'
            path.write_text(json.dumps(marker));original=path.read_bytes();before=(ep/'COLLECTION_RESULT.json').read_bytes()
            with patch.object(reconcile,'same_process',return_value=True):
                self.assertFalse(reconcile.reconcile(path,root,base/'evidence')['verified'])
                self.assertEqual(path.read_bytes(),original)
            with patch.object(reconcile,'same_process',return_value=False),patch.object(reconcile.psutil,'Process',side_effect=reconcile.psutil.NoSuchProcess(789)):
                proof=reconcile.reconcile(path,root,base/'evidence')
            self.assertTrue(proof['verified']);self.assertFalse(path.exists())
            self.assertEqual(Path(proof['archived_marker']).read_bytes(),original)
            self.assertEqual((ep/'COLLECTION_RESULT.json').read_bytes(),before)

    def test_conversion_queue_does_not_block_fresh_capture_launch(self):
        from . import pipeline_target_2000_v8 as pipeline
        class EndIteration(Exception):pass
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);out=base/'out';out.mkdir();root=base/'root';root.mkdir()
            (out/'BASELINE.json').write_text(json.dumps(dict(games={str(i):'old' for i in range(501)})))
            raw=root/'lane_00/episode_001';raw.mkdir(parents=True)
            (raw/'CONVERSION_READY.json').write_text(json.dumps(dict(queued_at=1)))
            child=NS(pid=99999);process=NS(create_time=lambda:1.,nice=lambda value:None)
            with patch.multiple(pipeline,OUT=out,ROOT=root,DATA=base,TARGET=502), \
                 patch.object(pipeline.psutil,'process_iter',return_value=[]), \
                 patch.object(pipeline.psutil,'Process',return_value=process), \
                 patch.object(pipeline.subprocess,'Popen',return_value=child), \
                 patch.object(pipeline.shutil,'disk_usage',return_value=NS(free=100*1024**3)), \
                 patch.object(pipeline.time,'sleep',side_effect=EndIteration):
                with self.assertRaises(EndIteration):pipeline.run(True)
            state=json.loads((out/'PROGRESS.json').read_bytes())
            self.assertEqual(len(state['offline_jobs']),1)
            self.assertEqual(len(state['raw_jobs']),1)
            self.assertEqual(state['natural_games'],501)

if __name__=='__main__':unittest.main()
