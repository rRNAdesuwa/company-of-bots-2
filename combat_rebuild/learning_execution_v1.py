"""Native task reservations constrain available actors, never freeze weights."""
from types import FunctionType
import torch
from . import learning_query_v4 as previous


def actor_mask(x, opcode):
    result = previous.actor_mask(x, opcode)
    if opcode in (39, 54):  # Explicit stop and emergency retreat always available.
        return result
    reserved = x.get('_reserved_builders', set())
    allowed = [not (kind == 'squad' and ident in reserved) for kind, ident in x['keys']]
    return result & torch.tensor(allowed, device=result.device, dtype=torch.bool)


source = previous._predict
scope = dict(source.__globals__, actor_mask=actor_mask)
_predict = FunctionType(source.__code__, scope, source.__name__, source.__defaults__, source.__closure__)
_predict.__kwdefaults__ = source.__kwdefaults__


@torch.no_grad()
def predict(model, x, public_x, **kwargs):
    decision, trace = _predict(model, x, public_x, **kwargs)
    trace['reserved_builders'] = sorted(x.get('_reserved_builders', set()))
    trace['execution_script_may_choose_placement'] = True
    return decision, trace
