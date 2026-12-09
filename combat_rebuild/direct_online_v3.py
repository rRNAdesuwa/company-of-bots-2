"""Same authenticated player input and membership, less unused bookkeeping."""
import time
from .direct_online_v2 import DirectCapture as PreviousCapture
from .online_fact_source_v2 import FactSource
from model_capture_v109 import ModelCapture


class DirectCapture(PreviousCapture):
    def _journal(self,frame,before,after):
        ModelCapture._journal(self,frame,before,after)
        begin=time.monotonic()
        self.latest=FactSource(frame,before,after,episode=self.episode,observer=self.observer,pid=self.pid,
            view_evidence=self.view,static_catalogue=self.catalogue,ledger=self.ledger)
        elapsed=time.monotonic()-begin
        self.source_count+=1;self.source_seconds+=elapsed
        self.record('MODEL_INPUT_STAGE_TIMINGS.jsonl',dict(stage='ordered_fact_source',native_sequence=frame['sequence'],
            completed_tick=after['row']['sample_completed_world_ticks'],seconds=elapsed,recorded_at=time.time(),
            unused_ledger_before_export=False,ordered_live_ledger_updated=True))

    def input(self):
        begin=time.monotonic();value=super().input()
        self.record('MODEL_INPUT_STAGE_TIMINGS.jsonl',dict(stage='admission_player_view_and_membership',
            seconds=time.monotonic()-begin,recorded_at=time.time(),
            completed_tick=None if value is None else value[0]['completed_tick']))
        return value
