"""User-requested real 64-worker conversion test; existing workers are adopted."""
import os
import time
import traceback
import psutil
from . import disk_capacity_monitor_v20261028 as base

HOME=base.OUT/'conversion64_test_20261031'
ENTRY='combat_rebuild.conversion_only_64test_v20261031'
GIB=1024**3
MAX_CONVERTERS=64


def capacity(phase, available_ram, free_e, running, cpu_percent):
    # This explicit test intentionally does not gate starts on disputed CPU %.
    # Measured current workers use 0.30-0.35 GiB each; allow 0.45 GiB per new one.
    if phase!='conversion_only' or free_e<50*GIB:
        return running
    slots=max(0,int((available_ram-3*GIB)//(.45*GIB)))
    return max(running,min(MAX_CONVERTERS,running+slots))


class Conversion64(base.Monitor):
    def __init__(self):
        super().__init__()
        if self.state['raw_jobs'] or self.state.get('resume_pending'):
            raise RuntimeError('only sealed conversion queues may be adopted')

    def dispatch_raw(self,gate,inv):
        if not self.state['capture_closed'] or self.state['raw_jobs']:
            raise RuntimeError('game collection is disabled')

    def tick(self):
        self.state.update(capture_closed=True,user_paused=False,conversion_only=True,
                          coordinator_running=True,collection_launch_implemented=False,
                          model_training_allowed=False,explicit_user_64_worker_test=True,
                          cpu_percent_start_gate_disabled_for_test=True,
                          desktop_ram_reserve_bytes=3*GIB,estimated_new_worker_bytes=int(.45*GIB))
        result=super().tick()
        self.state.update(poll_interval_seconds=2,cpu_new_start_ceiling_percent=None)
        self.save()
        base.write_json(base.LEGACY/'E_CONVERSION_V10_PROGRESS.json',dict(self.legacy,
                        pid=os.getpid(),create_time=psutil.Process().create_time(),updated=time.time(),
                        coordinator_entry=ENTRY,global_maximum_workers=64,phase='conversion_only'))
        return result


def main():
    base.HOME=HOME; base.ENTRY=ENTRY; base.MAX_CONVERTERS=64; base.conversion_capacity=capacity
    base.CONVERTERS=(*base.CONVERTERS,'combat_rebuild.finish_lane_resume_v20261030')
    HOME.mkdir(exist_ok=True)
    with base.InstanceLock(HOME/'monitor.lock'):
        monitor=Conversion64();psutil.cpu_percent(None)
        while True:
            try:
                if not monitor.tick():break
            except PermissionError as error:
                base.write_json(HOME/'TRANSIENT_IO_WAIT.json',dict(at=time.time(),error=repr(error)))
            time.sleep(2)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        base.write_json(HOME/'FAILURE.json',dict(at=time.time(),error=repr(error),
                        traceback=traceback.format_exc(),children_not_terminated=True,data_retained=True))
        raise
