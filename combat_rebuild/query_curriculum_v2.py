"""Generated queries with optional genuine earlier-frame answers.

The extra current basic frame is still strictly before the actual REC action.
No values from after the labeled action are used to populate query memory.
"""
from .query_input_v2 import QuerySession
from .query_curriculum import plan


def trajectory(row,frame,catalogue,previous=None):
    q=QuerySession(catalogue)
    requests=plan(row['decision'],frame)
    use_previous=False
    if previous is not None and previous['completed_tick']<frame['completed_tick']:
        q.advance(previous,episode=row['game'])
        use_previous=all(r in q.requests() for r in requests)
    if not use_previous:
        q=QuerySession(catalogue);q.advance(frame,episode=row['game'])
    samples=[]
    for request in requests:
        samples.append((q.observation(),request));q.answer(request)
    q.advance(frame,episode=row['game'])
    samples.append((q.observation(),None))
    return samples
