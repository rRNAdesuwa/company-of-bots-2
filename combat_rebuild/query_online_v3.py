"""Answer unit-sheet queries from the admitted view without selecting a unit.

The model still has to request the sheet. This exposes only the same causal
facts the provider already verified; unknown data remains unknown. Dynamic
menus continue through the authenticated normal UI acquisition path.
"""
import time
from .query_online_v2 import QueryCapture as PreviousCapture


class QueryCapture(PreviousCapture):
    def request_information(self, request):
        if request.kind != "unit_details":
            return super().request_information(request)
        if request not in self.queries.requests():
            raise ValueError("unit-sheet target is not currently player-accessible")
        started = time.monotonic()
        tick = self.queries.frame["completed_tick"]
        response = self.queries.answer(request, wall_seconds=time.monotonic() - started,
                                       game_seconds=0.)
        assert response["completed_tick"] == tick
        response["normal_selection_pending"] = None
        response["acquisition"] = "already_admitted_current_view"
        response["selection_dispatched"] = False
        self.record("MODEL_INFORMATION_QUERIES.jsonl", response)
        return self.queries.observation(), response
