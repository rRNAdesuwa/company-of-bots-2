"""Time only actual lease acquisition, excluding private staging work."""
import time
from fresh_start_20261006_trial.learner.human_input_v68.startup_lease import StartupLease as Original


class StartupLease(Original):
    def acquire(self):
        self.receipt['pre_acquire_preparation_seconds'] = time.monotonic() - self._started
        self._started = time.monotonic()
        self.receipt['acquire_wait_started_at'] = time.time()
        return super().acquire()
