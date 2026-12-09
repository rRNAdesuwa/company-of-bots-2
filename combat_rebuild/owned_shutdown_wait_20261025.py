"""Wait for asynchronous exit after the adapter's owned termination request."""
from dataclasses import asdict,replace
from pathlib import Path
import time
from .compact import write_json
from .owned_cleanup_reconcile_20261025 import same_process

def install(adapter,output,*,timeout=120.,clock=time.monotonic,sleep=time.sleep):
    original=adapter.shutdown;output=Path(output).resolve()
    def shutdown(session):
        state=adapter._state(session)  # original token validation, before shutdown forgets it
        assert Path(state.job_dir).resolve()==output
        assert Path(state.executable).resolve()==output/'physical_instance/engine/Coh2Battle.exe'
        assert abs(state.create_time-session.create_time)<.01
        result=original(session);initial=result
        eligible=(not result.process_exited and result.loose_files_restored and not result.residual_ports
            and not result.residual_files and set(result.residual_pids)<={session.pid})
        started=clock()
        if eligible:
            while same_process(session.pid,session.create_time) and clock()-started<timeout:sleep(.25)
            if not same_process(session.pid,session.create_time):
                result=replace(result,process_exited=True,ports_released=True,residual_pids=(),
                    details={**result.details,'late_owned_exit_verified':True,'initial_shutdown':asdict(initial)})
        write_json(output/'OWNED_SHUTDOWN_RECHECK.json',dict(at=time.time(),session=asdict(session),
            initial=asdict(initial),final=asdict(result),wait_seconds=clock()-started,bounded_wait=timeout,
            unowned_processes_targeted=False))
        return result
    adapter.shutdown=shutdown
