"""Generated query curriculum with already-read competing public options.

This prevents a one-option mask from making argument supervision identically
zero. Prior lookups are explicitly simulated context, never expert intentions.
All retrieved values are actual public rules or strictly prior admitted facts.
"""
import hashlib,random
from .query_input_v2 import QuerySession,Request
from .query_curriculum import plan
from .alignment import RELATION
from .actions import DECODER


def trajectory(row,frame,catalogue,previous=None):
    requests=plan(row['decision'],frame)
    q=QuerySession(catalogue)
    if previous is not None and previous['completed_tick']<frame['completed_tick']:
        q.advance(previous,episode=row['game'])
        if not all(r in q.requests() for r in requests):q=QuerySession(catalogue)
    if q.frame is None:q.advance(frame,episode=row['game'])
    d=row['decision'];symbol=d.get('argument_symbol');relation=RELATION.get(d['opcode'])
    seed=int(hashlib.sha256(f"{row['game']}:{row['ordinal']}:query-context".encode()).hexdigest()[:16],16)
    rng=random.Random(seed)
    if symbol and relation:
        kind=DECODER.actor_kind_for_opcode(d['opcode']);subject=f"{kind}:{d['actor_id']}"
        actor=q._candidate(subject)
        if actor is not None:
            options=sorted(catalogue.options[(q._canonical_bp(actor),relation)]-{symbol})
            selected=rng.sample(options,min(2,len(options)))
            if rng.random()<.5:selected.append(symbol)
            rng.shuffle(selected)
            for name in selected:q.answer(Request('catalogue',name))
            q.begin_decision()
    samples=[]
    for request in requests:
        if request.kind=='catalogue' and request.target in q.observation()['queried_public']:continue
        samples.append((q.observation(),request));q.answer(request)
    q.advance(frame,episode=row['game']);samples.append((q.observation(),None))
    return samples
