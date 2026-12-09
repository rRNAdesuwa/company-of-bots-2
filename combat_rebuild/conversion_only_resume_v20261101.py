"""User-authorized return to up to 64 conversion workers; no collection."""
import os
import time
import traceback
import psutil
from . import disk_capacity_monitor_v20261028 as base
from .conversion_only_64test_v20261031 import capacity,GIB

HOME=base.OUT/'conversion_resume_20261101'
ENTRY='combat_rebuild.conversion_only_resume_v20261101'
WORKER='combat_rebuild.finish_lane_resume_v20261101'


class Resume64(base.Monitor):
    def dispatch_raw(self,gate,inv):
        if not self.state['capture_closed'] or self.state['raw_jobs']:raise RuntimeError('conversion-only operation required')

    def dispatch_conversion(self,phase,cpu):
        if any((HOME/n).exists() for n in ('STOP','STOP_CONVERSION')):return
        launched=0
        while self.state['resume_pending'] and launched<2:
            inv=base.inventory();running=len(inv['converters'])
            limit=capacity('conversion_only',psutil.virtual_memory().available-launched*int(.45*GIB),
                           psutil.disk_usage('E:/').free,running,cpu)
            if running>=limit:return
            task=self.state['resume_pending'][0]
            if base.normalized(task['raw']) in {base.normalized(j['raw']) for j in inv['converters']}:raise RuntimeError('duplicate resume source')
            output=HOME/'recovered'/task['short']
            if output.exists():raise RuntimeError('used resume output must not be overwritten')
            job=self.start('resume_'+task['short'],WORKER,[task['raw'],output,task['prefix'],'--mode',task['mode']],
                raw=task['raw'],output=str(output),prefix=task['prefix'],resume_mode=task['mode'])
            self.state['offline_jobs'][task['key']]=job
            self.state['resume_pending'].pop(0);self.save();launched+=1
        if not self.state['resume_pending']:super().dispatch_conversion('conversion_only',cpu)

    def tick(self):
        self.state.update(capture_closed=True,user_paused=False,conversion_only=True,coordinator_running=True,
            collection_launch_implemented=False,model_training_allowed=False,cpu_percent_start_gate_disabled_for_test=True,
            desktop_ram_reserve_bytes=3*GIB,estimated_new_worker_bytes=int(.45*GIB))
        result=super().tick()
        self.state.update(poll_interval_seconds=2);self.save()
        base.write_json(base.LEGACY/'E_CONVERSION_V11_PROGRESS.json',dict(self.legacy,
            pid=os.getpid(),create_time=psutil.Process().create_time(),updated=time.time(),coordinator_entry=ENTRY,
            global_maximum_workers=64,phase='conversion_only',resume_pending=len(self.state['resume_pending'])))
        return result


def main():
    base.HOME=HOME;base.ENTRY=ENTRY;base.MAX_CONVERTERS=64;base.conversion_capacity=capacity
    base.CONVERTERS=(*base.CONVERTERS,'combat_rebuild.finish_lane_resume_v20261030',WORKER)
    HOME.mkdir(exist_ok=True)
    with base.InstanceLock(HOME/'monitor.lock'):
        monitor=Resume64();psutil.cpu_percent(None)
        while True:
            try:
                if not monitor.tick():break
            except PermissionError as error:base.write_json(HOME/'TRANSIENT_IO_WAIT.json',dict(at=time.time(),error=repr(error)))
            time.sleep(2)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        base.write_json(HOME/'FAILURE.json',dict(at=time.time(),error=repr(error),traceback=traceback.format_exc(),data_retained=True))
        raise
