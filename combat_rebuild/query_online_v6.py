"""Basic view from a real current callback; menus remain explicit UI queries."""
import time
from .query_online_v5 import QueryCapture as PreviousCapture
from .online import OnlineCapture
from .callback_query_source_v1 import CallbackQuerySource


class QueryCapture(PreviousCapture):
    def observe_basic(self):
        if self.view is None or self.last_sample is None:
            raise ValueError("basic callback before actual human-owner authentication")
        started = time.monotonic()
        source = CallbackQuerySource(self.last_sample, episode=self.episode,
                                    observer=self.observer, pid=self.pid,
                                    static_catalogue=self.catalogue)
        self.latest = source
        self.source_count += 1
        self.source_seconds += time.monotonic() - started
        value = OnlineCapture.input(self)
        if value is None:
            return None
        frame, terrain, source = value
        self.queries.advance(frame, episode=self.episode)
        return self.queries.observation(), terrain, source
