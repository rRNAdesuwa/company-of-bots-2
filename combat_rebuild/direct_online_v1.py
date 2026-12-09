"""Normal player menu scanning and admitted full facts, with no query model."""
from .online import OnlineCapture
from .direct_player_moe_v1 import player_view


class DirectCapture(OnlineCapture):
    def __init__(self,bound,*,timeline,public_catalogue):
        self.timeline=timeline;self.public_catalogue=public_catalogue
        super().__init__(bound)

    def record(self,name,value):
        super().record(name,value)
        if name=='CALLBACKS_V90.jsonl':self.timeline.callback(value['row'])

    def input(self):
        value=super().input()
        if value is None:return None
        frame,terrain,source=value
        # OnlineCapture.input already performed the same source.admitted()
        # verification as compact conversion. This tag names that record format,
        # not a claim that unknown domains are complete.
        frame=dict(frame,schema='compact_admitted_facts_v1')
        return player_view(frame,self.public_catalogue),terrain,source
