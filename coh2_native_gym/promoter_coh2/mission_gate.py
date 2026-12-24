"""Bounded post-mission acknowledgement; positive ticks always end input."""
class MissionGate:
    def __init__(self):
        self.started=None;self.last=None;self.posts=0
    def decide(self, now, tick, game_state):
        if tick is None or game_state is None:return 'stop_unknown'
        if tick>0:return 'stop_tick'
        if tick<0 or game_state!=0:return 'wait'
        if self.started is None:self.started=now
        if now-self.started<2:return 'wait'
        if self.posts>=3:return 'stop_bound'
        if self.last is not None and now-self.last<2:return 'wait'
        self.posts+=1;self.last=now;return 'post'
