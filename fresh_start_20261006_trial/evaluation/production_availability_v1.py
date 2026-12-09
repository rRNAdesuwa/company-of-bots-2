"""Source-only affordability gate; no native calls or deployment entry.

The caller must supply a previously completed, authenticated OWN-player query.
This is a necessary resource/population gate, not proof of full engine legality.
Missing runtime costs, menu/requirement results or census never enable an item.
"""
from __future__ import annotations

import math

RESOURCES = ("manpower", "munition", "fuel")


def amount(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def availability(snapshot, *, owner, token, completed_tick, action_tick):
    """Return explicit per-(producer ID, blueprint) decisions and reasons.

    Authentication of the original callback bytes is a required caller boundary;
    these fields alone cannot manufacture a trusted native receipt. Costs must
    be runtime modified values, never nominal RGD costs or an enemy inventory.
    """
    if (type(owner) is not int or owner <= 0 or not token or
            type(completed_tick) is not int or type(action_tick) is not int or
            not 0 <= completed_tick < action_tick or
            snapshot.get("owner") != owner or snapshot.get("token") != token or
            snapshot.get("completed_tick") != completed_tick):
        raise ValueError("production ownership/episode/past-frame binding")
    resources = snapshot.get("resources", {})
    population = snapshot.get("population", {})
    stock_known = all(amount(resources.get(k)) for k in RESOURCES)
    pop_known = all(amount(population.get(k)) for k in ("used", "cap"))
    rows = snapshot.get("items")
    if not isinstance(rows, list) or len(rows) > 4096:
        raise ValueError("production item query bound")
    seen, result = set(), []
    for item in rows:
        producer, blueprint = item.get("producer_id"), item.get("blueprint")
        if (type(producer) is not int or producer <= 0 or
                not isinstance(blueprint, str) or not blueprint or
                (producer, blueprint) in seen):
            raise ValueError("production item identity")
        seen.add((producer, blueprint))
        reasons = []
        for field in ("producer_owned", "producer_complete", "menu_item_available",
                      "requirements_met", "queue_has_capacity"):
            if item.get(field) is not True:
                reasons.append(field + ("_unknown" if item.get(field) is None else "_false"))
        cost = item.get("modified_cost", {})
        cost_known = (item.get("cost_source") == "Player_GetSquadBPCost" and
                      all(amount(cost.get(k)) for k in RESOURCES))
        if not stock_known:
            reasons.append("owned_resource_unknown")
        if not cost_known:
            reasons.append("modified_cost_unknown")
        if stock_known and cost_known:
            reasons.extend(k + "_insufficient" for k in RESOURCES if resources[k] < cost[k])
        pop_cost = item.get("population_cost")
        if not pop_known or not amount(pop_cost):
            reasons.append("population_unknown")
        elif population["used"] + pop_cost > population["cap"]:
            reasons.append("population_insufficient")
        result.append(dict(producer_id=producer, blueprint=blueprint,
                           available=not reasons, reasons=reasons))
    return result


def production_support(decisions, keys, vocabulary):
    """Boolean actor x blueprint support for sampling and its cache recompute.

    A producer with no usable blueprint must disappear from the BuildSquad actor
    support. If every producer is masked, BuildSquad itself has zero probability.
    Greedy production argmax must use the selected actor's same blueprint mask.
    """
    support = [[False] * len(vocabulary) for _ in keys]
    by_key = {tuple(key): index for index, key in enumerate(keys)}
    if len(by_key) != len(keys) or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("ambiguous production support identities")
    by_blueprint = {name: index for index, name in enumerate(vocabulary)}
    seen = set()
    for row in decisions:
        identity = row["producer_id"], row["blueprint"]
        if identity in seen:
            raise ValueError("duplicate production availability")
        seen.add(identity)
        actor = by_key.get(("entity", identity[0]))
        blueprint = by_blueprint.get(identity[1])
        if actor is not None and blueprint is not None and row.get("available") is True:
            support[actor][blueprint] = True
    return support
