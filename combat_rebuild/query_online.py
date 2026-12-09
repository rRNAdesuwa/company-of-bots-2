"""Live acquisition adapter: no automatic unit-menu rotation.

Only a model Request selects a unit. Unrequested raw getters remain in the
auditable source; QuerySession is the only observation returned to the policy.
"""
import time
from .online import OnlineCapture
from .query_input import QuerySession
from model_selection_base_v109 import SelectionChanged, SelectionPending, own_actors


class QueryCapture(OnlineCapture):
    def __init__(self, bound):
        super().__init__(bound)
        self.queries = QuerySession(mode='live_normal_player_query')

    def inspect_one(self):
        raise RuntimeError('automatic menu scanning disabled; model must request information')

    def observe_basic(self):
        # Bracket the current player view without issuing any selection command.
        self.bracket('basic_view_no_selection'); self.drain()
        value = super().input()
        if value is None: return None
        frame, terrain, source = value
        self.queries.advance(frame, episode=self.episode)
        return self.queries.observation(), terrain, source

    def request_information(self, request):
        if request not in self.queries.requests():
            raise ValueError('query no longer visible/owned')
        before = self.queries.frame
        start = time.monotonic()
        current = next((c for c in before['bindings']['candidates'] if c['subject'] == request.target), None)
        pending = None
        if request.kind != 'catalogue':
            try:
                if current is not None and current['known_relation'] == 'own':
                    actor = (current['kind'], current['runtime_id'])
                    if actor in own_actors(self.last_sample):
                        self.dispatch_selection(actor)
                        self.bracket('model_query:'+request.kind, expected=(actor,))
                    else:
                        self.bracket('model_query_unselectable_current_callback')
                else:
                    self.bracket('model_query_current_visible_or_commander')
                self.drain()
            except (SelectionChanged, SelectionPending) as error:
                pending = str(error)
            value = super().input()
            if value is not None:
                self.queries.advance(value[0], episode=self.episode)
        after = self.queries.frame
        def game_seconds(frame):
            return next((f['value'] for f in frame['facts'] if f['domain']=='economy_population'
                         and f['subject']=='own_hud' and f['field']=='game_seconds' and f['knowledge']=='current'), None)
        a, b = game_seconds(before), game_seconds(after)
        # A lost target is an unknown query response, never a refreshed hidden unit.
        if pending is not None or request not in self.queries.requests():
            self.queries.used += 1
            result = dict(kind=request.kind, target=request.target, status='pending' if pending else 'target_no_longer_visible',
                          facts=[], completed_tick=after['completed_tick'])
        else:
            result = self.queries.answer(request, wall_seconds=time.monotonic()-start,
                                          game_seconds=None if a is None or b is None else b-a)
        result['normal_selection_pending'] = pending
        self.record('MODEL_INFORMATION_QUERIES.jsonl', result)
        return self.queries.observation(), result
