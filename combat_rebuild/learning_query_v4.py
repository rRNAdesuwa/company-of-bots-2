"""Remove only explicitly observed unavailable options; retain all learned heads."""
from types import FunctionType
import torch
from . import learning_query_v3 as previous
from .policy_query_v3 import argument_mask as previous_argument_mask
from .policy import actor_mask as previous_actor_mask
from .alignment import RELATION
from .actions import ARGUMENTS


def argument_mask(contract, x, opcode, actor_index):
    result = previous_argument_mask(contract, x, opcode, actor_index)
    if result is None:
        return None
    actor = x["subjects"][actor_index]
    states = x.get("_current_option_states", {})
    denied = [states.get((actor, RELATION.get(opcode), symbol), {}).get("available") is False
              for symbol in contract.symbols]
    return result & ~torch.tensor(denied, device=result.device, dtype=torch.bool)


def actor_mask(x, opcode):
    result = previous_actor_mask(x, opcode)
    if opcode not in ARGUMENTS:
        return result
    relation = RELATION.get(opcode)
    states = x.get("_current_option_states", {})
    remaining = []
    for actor in x["subjects"]:
        options = x["query_options"].get(actor, {}).get(relation, ())
        remaining.append(any(states.get((actor, relation, s), {}).get("available") is not False
                             for s in options))
    return result & torch.tensor(remaining, device=result.device, dtype=torch.bool)


source = previous.predict.__wrapped__
scope = dict(source.__globals__, argument_mask=argument_mask, actor_mask=actor_mask)
_predict = FunctionType(source.__code__, scope, source.__name__, source.__defaults__, source.__closure__)
_predict.__kwdefaults__ = source.__kwdefaults__


@torch.no_grad()
def predict(model, x, public_x, **kwargs):
    decision, trace = _predict(model, x, public_x, **kwargs)
    trace["current_unavailable_options_excluded"] = [
        dict(actor=actor, relation=relation, symbol=symbol, **value)
        for (actor, relation, symbol), value in x.get("_current_option_states", {}).items()
        if value["available"] is False]
    trace["unknown_availability_excluded"] = False
    return decision, trace
