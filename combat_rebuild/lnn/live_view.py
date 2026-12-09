"""Map admitted public personal ownership to the team features used in 1v1 training."""
from collections import Counter


def team_relation(point, roles):
    if point.get("current_ownership_available") is not True:
        return None
    if point.get("current_ownership_scope") == "team":
        own = point.get("observer_team_id")
        owner = point.get("current_team_id")
        if type(own) is not int or own < 0:
            return None
        if owner is None:
            return "neutral"
        if type(owner) is int and owner >= 0:
            return "own_team" if owner==own else "opposing_team"
        return None
    if point.get("current_player_owner_available") is False:
        return None
    owner = point.get("current_owner_id")
    if owner is None:
        return "neutral"
    if owner == roles["model_player_id"]:
        return "own_team"
    if owner == roles["enemy_player_id"]:
        return "opposing_team"
    return None


def normalize_point_view(frame, row, roles):
    aux = row["own_auxiliary"]
    if (row["sample_completed_world_ticks"] != frame["completed_tick"] or
            aux["observer_player_id"] != roles["model_player_id"] or roles["model_team"]==roles["enemy_team"]):
        raise ValueError("Public point projection must use its verified observer, tick and opposing sides")
    public = aux["player_information"]["domains"]["player_view_v23"].get("public_points",[])
    bound = {c["subject"]:c["runtime_id"] for c in frame["bindings"]["candidates"]
             if c["kind"]=="point" and c["known_relation"]=="public_point"}
    facts = {(f["subject"],f["field"]):f for f in frame["facts"]
             if f["domain"]=="objectives_supply" and f["knowledge"]=="current"}
    added,coverage = [],Counter()
    labels = {"neutral":"neutral","own_team":"own","opposing_team":"foreign"}
    for point in public:
        s = point["key"]
        if s not in bound or bound[s]!=point["runtime_entity_id"]:
            continue
        team = facts.get((s,"owner_team_relation"))
        if team:
            coverage[team["value"]] += 1
            continue
        personal = facts.get((s,"owner_relation"))
        relation = team_relation(point,roles)
        if (not personal or not relation or point.get("current_ownership_scope")=="team" or
                personal["value"]!=labels[relation]):
            coverage["unknown"] += 1
            continue
        evidence = dict(derived_from_field="owner_relation", source=personal.get("evidence"),
                        model_player_id=roles["model_player_id"],enemy_player_id=roles["enemy_player_id"],
                        model_team=roles["model_team"],enemy_team=roles["enemy_team"])
        added.append(dict(personal,field="owner_team_relation",value=relation,evidence=evidence))
        coverage[relation] += 1
    return dict(frame,facts=[*frame["facts"],*added]),dict(coverage)
