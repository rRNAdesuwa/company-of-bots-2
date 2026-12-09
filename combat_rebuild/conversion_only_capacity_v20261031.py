"""Conversion-only coordinator with a measured, bounded sixteen-worker budget."""
import os
import time
import traceback

import psutil

from . import disk_capacity_monitor_v20261028 as base

HOME = base.OUT / 'conversion_capacity_20261031'
ENTRY = 'combat_rebuild.conversion_only_capacity_v20261031'
GIB = 1024 ** 3
MAX_CONVERTERS = 16


def capacity(phase, available_ram, free_e, running, cpu_percent):
    """Gate new starts; preserve all current workers and existing disk reserve."""
    if phase != 'conversion_only' or free_e < 50 * GIB or cpu_percent >= 85:
        return running
    slots = max(0, int((available_ram - 8 * GIB) // (2 * GIB)))
    return max(running, min(MAX_CONVERTERS, running + slots))


class ConversionOnly16(base.Monitor):
    def __init__(self):
        super().__init__()
        if self.state['raw_jobs'] or self.state.get('resume_pending'):
            raise RuntimeError('handoff must contain only ordinary active conversion and sealed queues')
        self.last_dispatch = 0.

    def dispatch_raw(self, gate, inv):
        if not self.state['capture_closed'] or self.state['raw_jobs']:
            raise RuntimeError('collection is disabled in this coordinator')

    def dispatch_conversion(self, phase, cpu):
        if time.monotonic() - self.last_dispatch < 10:
            return
        self.last_dispatch = time.monotonic()
        # The original dispatcher starts at most two workers, then resamples.
        super().dispatch_conversion('conversion_only', cpu)

    def tick(self):
        self.state.update(capture_closed=True, user_paused=False, conversion_only=True,
                          coordinator_running=True, model_training_allowed=False,
                          collection_launch_implemented=False, cpu_new_start_ceiling_percent=85,
                          desktop_ram_reserve_bytes=8*GIB, dispatch_interval_seconds=10)
        result = super().tick()
        base.write_json(base.LEGACY/'E_CONVERSION_V9_PROGRESS.json', dict(self.legacy,
                        pid=os.getpid(), create_time=psutil.Process().create_time(),
                        updated=time.time(), coordinator_entry=ENTRY, phase='conversion_only',
                        global_maximum_workers=MAX_CONVERTERS, collection_running=False))
        return result


def main():
    base.HOME = HOME
    base.ENTRY = ENTRY
    base.MAX_CONVERTERS = MAX_CONVERTERS
    base.conversion_capacity = capacity
    base.CONVERTERS = (*base.CONVERTERS, 'combat_rebuild.finish_lane_resume_v20261030')
    HOME.mkdir(exist_ok=True)
    with base.InstanceLock(HOME/'monitor.lock'):
        monitor = ConversionOnly16()
        psutil.cpu_percent(None)
        while True:
            try:
                if not monitor.tick():
                    break
            except PermissionError as error:
                base.write_json(HOME/'TRANSIENT_IO_WAIT.json',dict(at=time.time(),error=repr(error)))
            time.sleep(5)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        base.write_json(HOME/'FAILURE.json',dict(at=time.time(),error=repr(error),
                        traceback=traceback.format_exc(),children_not_terminated=True,data_retained=True))
        raise
