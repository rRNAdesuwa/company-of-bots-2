"""Same normal live readbacks, corrected technology-menu disclosure."""
from .query_online import QueryCapture as PreviousCapture
from .query_input_v2 import QuerySession


class QueryCapture(PreviousCapture):
    def __init__(self,bound):
        super().__init__(bound)
        self.queries=QuerySession(mode='live_normal_player_query')
