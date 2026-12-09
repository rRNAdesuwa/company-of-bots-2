"""Causal basic-view source without waiting for or fabricating a UI frame."""
from . import compact  # Existing project import paths; no runtime mutation.
import math
from model_callback_facts_v109 import ModelCallbackFactSource


class CallbackQuerySource(ModelCallbackFactSource):
    def __init__(self, sample, *, episode, observer, pid, static_catalogue):
        compact.require(sample.get("auxiliary") == sample["row"]["own_auxiliary"],
                        "basic callback auxiliary differs from retained row")
        compact.require(all(type(sample.get(k)) in (int, float) and math.isfinite(sample[k])
                            for k in ("before", "after")) and sample["before"] <= sample["after"],
                        "basic callback completion wall span invalid")
        super().__init__(sample["row"], episode=episode, observer=observer, pid=pid,
                         callback_completed_at=sample["after"], static_catalogue=static_catalogue)
        self.after = sample
        self.frame = None  # There was no UI bracket; never invent a sequence.
        # Legacy requested-loadout getters do not identify the actual commander.
        self._facts = {k: f for k, f in self._facts.items() if not (
            f["domain"] == "technology_commander" and f["subject"] == "own_commander"
            and f["field"] != "command_points")}

    def snapshot(self):
        snapshot, receipt = super().snapshot()
        receipt.update(completed_tick=self.observer_row["sample_completed_world_ticks"],
                       query_basic_callback_only=True, fake_native_frame_created=False)
        return snapshot, receipt

    def ui_identity_bindings(self):
        return {}
