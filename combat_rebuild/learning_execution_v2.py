"""Apply the user barracks limit to arguments and actors before sampling."""
from types import FunctionType
import torch
from . import learning_execution_v1 as previous
from . import learning_query_v4 as base
from .alignment import RELATION


def actor_mask(x, opcode):
    result = previous.actor_mask(x, opcode)
    denied = x.get('_script_forbidden_construct_symbols', frozenset())
    if opcode != 79 or not denied:
        return result
    states = x.get('_current_option_states', {})
    relation = RELATION[opcode]
    remaining = [any(symbol not in denied
                     and states.get((actor, relation, symbol), {}).get('available') is not False
                     for symbol in x['query_options'].get(actor, {}).get(relation, ()))
                 for actor in x['subjects']]
    return result & torch.tensor(remaining, device=result.device, dtype=torch.bool)


def argument_mask(contract, x, opcode, actor_index):
    result = base.argument_mask(contract, x, opcode, actor_index)
    if result is None or opcode != 79:
        return result
    denied = x.get('_script_forbidden_construct_symbols', frozenset())
    return result & torch.tensor([s not in denied for s in contract.symbols],
                                 device=result.device, dtype=torch.bool)


source = previous._predict
scope = dict(source.__globals__, actor_mask=actor_mask, argument_mask=argument_mask)
_predict = FunctionType(source.__code__, scope, source.__name__, source.__defaults__, source.__closure__)
_predict.__kwdefaults__ = source.__kwdefaults__


@torch.no_grad()
def predict(model, x, public_x, **kwargs):
    decision, trace = _predict(model, x, public_x, **kwargs)
    trace.update(reserved_builders=sorted(x.get('_reserved_builders', set())),
                 execution_script_may_choose_placement=True,
                 user_barracks_once_limit_excluded=sorted(x.get('_script_forbidden_construct_symbols', ())))
    return decision, trace
