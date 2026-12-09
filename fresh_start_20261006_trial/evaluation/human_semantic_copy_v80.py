"""Memoized value-preserving copies of plain semantic JSON trees.

Native captures contain dict/list/scalar trees. Avoid generic deepcopy's
per-scalar dispatch overhead while retaining isolation, aliases, and cycles.
Non-JSON values retain deepcopy semantics through its normal fallback.
"""
import copy


def clone(value, memo=None):
    kind = type(value)
    if kind in (str, int, float, bool, type(None)):
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is dict:
        result = {}; memo[identity] = result
        for key, item in value.items():
            copied_key = key if type(key) in (str, int, float, bool, type(None)) else copy.deepcopy(key, memo)
            result[copied_key] = clone(item, memo)
        return result
    if kind is list:
        result = []; memo[identity] = result
        result.extend(clone(item, memo) for item in value)
        return result
    return copy.deepcopy(value, memo)
