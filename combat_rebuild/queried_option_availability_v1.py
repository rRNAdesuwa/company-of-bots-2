"""Only authenticated, explicitly queried, current menu facts exclude options.

An exact authored icon is an identity credential only when unique among this
actor's disclosed options of the same command kind. Ambiguous, old, conflicting,
unbound and absent evidence stays unknown. Static rules never imply availability.
"""
from collections import defaultdict
from .catalogue import leaves

RELATION = {
    "production_spawn": "produce",
    "production_upgrade": "upgrade",
    "squad_upgrade": "upgrade",
    "ability": "ability",
    "squad_ability": "ability",
    "entity_ability": "ability",
    "construction": "construct",
}


def authored_icons(catalogue, symbol):
    entry = catalogue.data["entries"][catalogue.symbols[symbol]]
    namespace = symbol.split(":")[0]
    roots = {"sbps": "squad_ui_ext", "ebps": "ui_ext",
             "upgrade": "upgrade_bag", "abilities": "ability_bag"}
    root = roots.get(namespace)
    return {v for k, v in leaves(entry["authored_rules"])
            if root and k[0] == root and k[-1] == "icon_name"
            and isinstance(v, str) and v}


def current_option_states(observation, catalogue):
    tick = observation["completed_tick"]
    own = {c["subject"] for c in observation["bindings"]["candidates"]
           if c["known_relation"] == "own"}
    menus = {}
    for m in observation["bindings"]["menus"]:
        if (m.get("actor_subject") not in own
                or m.get("association") != "current_ui_selection"
                or m.get("actor_binding_requires") != "stable_authenticated_normal_selection_bracket"
                or len(m.get("callback_sha256") or []) != 2
                or not m.get("frame_sha256")):
            continue
        key = (m["actor_subject"], m["node"], m["route"])
        menus.setdefault(key, []).append(m)
    groups = defaultdict(list)
    for f in observation["facts"]:
        b = f.get("query_ui_actor_binding")
        original = f.get("query_ui_original_subject")
        if (not b or not original or f.get("knowledge") != "current"
                or f.get("query_age_ticks", 0) != 0
                or b.get("acquisition_tick") != tick
                or f["subject"] != b.get("actor_subject")):
            continue
        key = (f["subject"], b.get("node"), b.get("route"))
        matching = [m for m in menus.get(key, [])
                    if m["frame_sha256"] == b.get("frame_sha256")
                    and m["callback_sha256"] == b.get("callback_sha256")]
        prefix = f"ui_command:{b.get('node')}:{b.get('route')}:"
        if not matching or not original.startswith(prefix):
            continue
        groups[(f["subject"], original)].append(f)
    evidence = defaultdict(list)
    for (actor, original), facts in groups.items():
        def unique(field):
            values = [f["value"] for f in facts if f["field"] == field]
            if not values or any(v != values[0] for v in values):
                return None
            return values[0]
        available, icon = unique("available"), unique("iconName")
        # Retain exact field identity; no localization or fuzzy name matching.
        if icon is None:
            icon = unique("icon")
        relation = RELATION.get(unique("command_kind"))
        if type(available) is not bool or not isinstance(icon, str) or not relation:
            continue
        options = observation["query_options"].get(actor, {}).get(relation, ())
        symbols = [s for s in options if s in catalogue.symbols
                   and icon in authored_icons(catalogue, s)]
        if len(symbols) != 1:
            continue
        proof = facts[0]["query_ui_actor_binding"]
        evidence[(actor, relation, symbols[0])].append(dict(
            available=available, source_subject=original, icon=icon,
            acquisition_tick=tick, frame_sha256=proof["frame_sha256"],
            callback_sha256=proof["callback_sha256"]))
    states = {}
    for key, proofs in evidence.items():
        if len({p["available"] for p in proofs}) == 1:
            states[key] = dict(available=proofs[0]["available"], evidence=proofs)
    return states
