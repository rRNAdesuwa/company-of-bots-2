"""Read an atomic native display snapshot from this exact owned lifetime.

No screenshot, graphics readback, OCR, model-object getter or hidden-entity
query is used. Wall-clock UI causality and raw simulation ticks stay separate.
"""
from pathlib import Path
import hashlib
import json
import time

FILETIME_EPOCH = 116444736000000000


class RenderSemanticReader:
    def __init__(self, pid, create_time, executable, executable_sha256, output, viewport):
        import psutil
        self.process = psutil.Process(pid)
        self.pid, self.create_time = pid, create_time
        self.executable = Path(executable).resolve()
        self.executable_sha256 = executable_sha256
        self.output = Path(output).resolve()
        if not self.executable.is_relative_to(self.output/'physical_instance'):
            raise ValueError('semantic source is not this owned native instance')
        self.viewport = tuple(viewport)
        self.path = self.output/'native_logs'/f'coh2_player_render_semantic_{pid}.latest.json'
        self.last_sequence = 0
        self.last_rejection = None
        self.closed = False
        self._verify(check_executable=True)

    def _verify(self, check_executable=False):
        if self.closed or self.process.create_time()!=self.create_time or Path(self.process.exe()).resolve()!=self.executable:
            raise ValueError('semantic native lifetime changed')
        if check_executable and hashlib.sha256(self.executable.read_bytes()).hexdigest()!=self.executable_sha256:
            raise ValueError('semantic native executable changed')

    def read_after_UI(self, step, *, deadline_seconds=3):
        from .player_render_admission_v50 import admit
        self._verify()
        if (step.get('pid')!=self.pid or step.get('create_time')!=self.create_time or
                step.get('simulation_commands_sent')!=0 or step.get('mouse_buttons_sent')!=0 or
                step['render_not_before_unix_ns'] < step['issued_at_unix_ns']+550000000):
            raise ValueError('semantic UI ownership or cutoff differs')
        deadline=time.monotonic()+deadline_seconds
        while time.monotonic()<deadline:
            self._verify()
            try:
                if self.path.stat().st_size>64*2**20:
                    raise ValueError('native semantic transport overflow; never truncate')
                raw=self.path.read_bytes(); snapshot=json.loads(raw)
                captured=(snapshot['filetime']-FILETIME_EPOCH)*100
                now=time.time_ns()
                if snapshot.get('pid')!=self.pid:
                    raise ValueError('display snapshot PID differs')
                if captured>now:
                    raise ValueError('future native display snapshot')
                if captured < step['render_not_before_unix_ns'] or snapshot['sequence']<=self.last_sequence:
                    self.last_rejection='snapshot precedes post-dwell UI cutoff'
                    time.sleep(.01);continue
                if now-captured>2_000_000_000:
                    raise ValueError('stale native display snapshot')
                admit(snapshot,expected_size=self.viewport)
                binding=dict(schema='owned_pre_raster_display_binding_v50',pid=self.pid,create_time=self.create_time,
                    executable=str(self.executable),executable_sha256=self.executable_sha256,
                    captured_at_unix_ns=captured,read_at_unix_ns=now,native_sequence=snapshot['sequence'],
                    viewport=list(self.viewport),native_file_bytes_sha256=hashlib.sha256(raw).hexdigest(),
                    native_snapshot_sha256=hashlib.sha256(json.dumps(snapshot,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest(),
                    UI_step=dict(step),no_RGB_or_OCR=True,actual_binding_cycle_complete=True,
                    continuous_render_coverage=False)
                self.last_sequence=snapshot['sequence'];self.last_rejection=None
                return snapshot,binding
            except FileNotFoundError:
                self.last_rejection='native display snapshot not yet published';time.sleep(.01)
        raise TimeoutError('no complete post-dwell native display snapshot: '+str(self.last_rejection))

    def close(self):
        self.closed=True
        return dict(schema='render_semantic_reader_cleanup_v50',last_sequence=self.last_sequence,
                    closed=True,no_RGB_or_OCR=True)
