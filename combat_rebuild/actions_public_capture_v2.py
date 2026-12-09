"""Bind capture commands to authenticated public map points.

Public strategic-point identities are not the visible unit census. Only the
capture route may use this additional identity set; attack, ability and garrison
retain the original current-visibility checks.
"""
from dataclasses import replace
from types import FunctionType
from . import actions as previous


def capture_context(row, roles, blueprint_paths, target):
    context = previous.context_for(row, roles, blueprint_paths)
    info = row["own_auxiliary"]["player_information"]
    view = info["domains"]["player_view_v23"]
    if (info.get("schema") != "controlled_player_information_v1"
            or info.get("player_id") != context.player_id
            or view.get("observer_player_id") != context.player_id):
        raise ValueError("public point observer differs")
    matches = [p for p in view["public_points"] if p.get("runtime_entity_id") == target]
    if len(matches) != 1:
        raise ValueError("capture target lacks unique current public map identity")
    point = matches[0]
    if point.get("kind") not in ("victory", "territory", "fuel", "munition"):
        raise ValueError("target is not a public capturable point")
    if point.get("ownership_visibility") != "public_multiplayer_territory":
        raise ValueError("public point provenance missing")
    return replace(context, visible_entities=context.visible_entities | frozenset((target,)))


def bind(decision, row, roles, blueprint_paths):
    if decision["opcode"] != 42:
        return previous.bind(decision, row, roles, blueprint_paths)
    # A private per-call scope keeps the original decoder and all actor/argument
    # checks intact, and cannot leak map identities to another action route.
    def context_for(actual_row, actual_roles, paths):
        return capture_context(actual_row, actual_roles, paths, decision.get("target_id"))
    function = previous.bind
    scoped = FunctionType(function.__code__, dict(function.__globals__, context_for=context_for),
                          function.__name__, function.__defaults__, function.__closure__)
    return scoped(decision, row, roles, blueprint_paths)
