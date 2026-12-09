"""Typed public map targets: capture points, visible entities for other orders.

All learned choices and parameters are retained. A strategic-point pointer is
not a building for garrison, a weapon for pickup, or a visible enemy entity.
"""
import inspect
import torch
from . import learning_query_v2 as previous


def target_mask(x, opcode, target_kind):
    if target_kind == "squad":
        result = x["kind"] == 2
        return result & x["own"] if opcode == 49 else result
    if opcode == 42:
        return x["kind"] == 3
    return x["kind"] == 1


def _typed_predict():
    source = inspect.getsource(previous.predict.__wrapped__)
    old = "mask=x['kind']==2 if tk=='squad' else (x['kind']==1)|(x['kind']==3)"
    if source.count(old) != 1:
        raise ValueError("typed-target prediction boundary changed")
    source = source.replace(old, "mask=target_mask(x,op,tk)")
    scope = dict(previous.__dict__, target_mask=target_mask)
    exec(compile(source, __file__, "exec"), scope)
    return scope["predict"]


predict = _typed_predict()
