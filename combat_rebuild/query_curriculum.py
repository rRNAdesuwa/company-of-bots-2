"""Explicitly synthetic information-acquisition curriculum over real prior frames.

Combat labels are actual standard-AI REC commands. Query plans are generated
using the label for auxiliary supervision. They must NEVER be reported as
observed expert query intent or actual live acquisition timings.
"""
from .actions import DECODER
from .query_input import Request, QuerySession


def plan(decision, frame):
    kind = DECODER.actor_kind_for_opcode(decision['opcode'])
    target = 'own_commander' if kind == 'player' else f"{kind}:{decision['actor_id']}"
    stages = [Request('commander', target)] if kind == 'player' else [Request('unit_details', target)]
    family = {3:'production', 13:'skills', 15:'technology', 45:'technology', 48:'skills', 79:'technology'}.get(decision['opcode'])
    if family is not None and kind != 'player': stages.append(Request(family, target))
    symbol = decision.get('argument_symbol')
    if symbol: stages.append(Request('catalogue', symbol))
    assert len(stages) <= 3
    return stages


def trajectory(row, frame, catalogue):
    q = QuerySession(catalogue)
    q.advance(frame, episode=row['game'])
    samples = []
    for request in plan(row['decision'], frame):
        samples.append((q.observation(), request))
        q.answer(request)
    samples.append((q.observation(), None))
    return samples
