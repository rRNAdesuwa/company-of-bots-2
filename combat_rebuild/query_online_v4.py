"""Fast unit queries and stable acquired-menu identity; normal UI evidence."""
from .query_online_v3 import QueryCapture as PreviousCapture
from .query_input_v3 import QuerySession


class QueryCapture(PreviousCapture):
    def __init__(self, bound):
        super().__init__(bound)
        self.queries = QuerySession(mode="live_normal_player_query")
