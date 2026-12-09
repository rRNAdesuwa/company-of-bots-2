"""Generated relevant-menu queries, without preloading the action argument.

No expert query intent is claimed. A rule-page lookup, when included, picks an
option from the returned list without using the demonstrated argument value.
"""
import hashlib,random
from .query_input_v3 import QuerySession,Request
from .actions import DECODER

def trajectory(row,frame,catalogue,previous=None):
    d=row['decision'];kind=DECODER.actor_kind_for_opcode(d['opcode'])
    target='own_commander' if kind=='player' else f"{kind}:{d['actor_id']}"
    family={3:'production',13:'skills',15:'technology',45:'technology',48:'skills',79:'technology'}.get(d['opcode'],'unit_details')
    if kind=='player':family='commander'
    first=Request(family,target)
    q=QuerySession(catalogue)
    if previous is not None and previous['completed_tick']<frame['completed_tick']:
        q.advance(previous,episode=row['game'])
        if first not in q.requests():q=QuerySession(catalogue)
    if q.frame is None:q.advance(frame,episode=row['game'])
    samples=[(q.observation(),first)];response=q.answer(first)
    # Stable per-frame generated context. No command ordinal/argument is used
    # to pick the page, and there are no preloaded undisclosed documents.
    seed=int(hashlib.sha256(f"{row['game']}:{row['index']}:{target}:{family}".encode()).hexdigest()[:16],16)
    rng=random.Random(seed)
    options=sorted({s for values in response['options'].values() for s in values})
    if options and rng.random()<.35:
        lookup=Request('catalogue',rng.choice(options))
        samples.append((q.observation(),lookup));q.answer(lookup)
    q.advance(frame,episode=row['game']);samples.append((q.observation(),None))
    return samples
