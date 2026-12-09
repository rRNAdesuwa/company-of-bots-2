"""User-authorized conversion-only successor; collection cannot be dispatched."""
import json
import os
from pathlib import Path
import time
import traceback
import psutil

from . import disk_capacity_monitor_v20261028 as base
from .disk_monitor_policy_v20261028 import GIB, conversion_capacity

HOME = base.OUT / 'conversion_resume_20261030'
ENTRY = 'combat_rebuild.conversion_only_resume_v20261030'
WORKER = 'combat_rebuild.finish_lane_resume_v20261030'


class ConversionOnly(base.Monitor):
    def dispatch_raw(self, gate, inv):
        require_closed = self.state['capture_closed'] and not self.state['raw_jobs']
        if not require_closed:
            raise RuntimeError('conversion-only coordinator cannot collect')

    def dispatch_conversion(self, phase, cpu):
        if any((HOME / name).exists() for name in ('STOP', 'STOP_CONVERSION')):
            return
        launched = 0
        while self.state['resume_pending'] and launched < 2:
            inv = base.inventory(); running = len(inv['converters'])
            capacity = conversion_capacity('conversion_only', psutil.virtual_memory().available-launched*2*GIB,
                                           psutil.disk_usage('E:/').free, running, cpu)
            if running >= capacity:
                return
            task = self.state['resume_pending'][0]
            if base.normalized(task['raw']) in {base.normalized(j['raw']) for j in inv['converters']}:
                raise RuntimeError('duplicate resume source already active')
            output = HOME / 'recovered' / task['short']
            if output.exists():
                raise RuntimeError('resume output already exists; inspect preserved state')
            job = self.start('resume_'+task['short'], WORKER,
                             [task['raw'], output, task['prefix']], raw=task['raw'],
                             output=str(output), prefix=task['prefix'])
            target = self.state['offline_jobs'] if task['family'] == 'new' else self.legacy['jobs']
            target[task['key']] = job
            if task['family'] == 'legacy':
                base.write_json(base.LEGACY / 'remaining_converted' /
                                (task['short']+'_resume20261030_SOURCE.json'), dict(job))
            self.state['resume_pending'].pop(0)
            self.save()
            launched += 1
        if not self.state['resume_pending']:
            super().dispatch_conversion('conversion_only', cpu)

    def tick(self):
        self.state.update(capture_closed=True, user_paused=False, conversion_only=True,
                          collection_launch_implemented=False, model_training_allowed=False)
        result = super().tick()
        # Historical snapshots remain in the pause audit; publish the new owner.
        base.write_json(base.LEGACY / 'E_CONVERSION_V8_PROGRESS.json', dict(self.legacy,
                        pid=os.getpid(), create_time=psutil.Process().create_time(), updated=time.time(),
                        coordinator_entry=ENTRY, phase='conversion_only', no_collection=True,
                        resume_pending=len(self.state['resume_pending'])))
        return result


def main():
    base.HOME = HOME
    base.ENTRY = ENTRY
    base.CONVERTERS = (*base.CONVERTERS, WORKER)
    HOME.mkdir(exist_ok=True)
    with base.InstanceLock(HOME / 'monitor.lock'):
        monitor = ConversionOnly()
        psutil.cpu_percent(None)
        while True:
            try:
                if not monitor.tick():
                    break
            except PermissionError as error:
                base.write_json(HOME / 'TRANSIENT_IO_WAIT.json', dict(at=time.time(), error=repr(error)))
            time.sleep(5)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        base.write_json(HOME / 'FAILURE.json', dict(at=time.time(), error=repr(error),
                        traceback=traceback.format_exc(), no_data_deleted=True))
        raise
