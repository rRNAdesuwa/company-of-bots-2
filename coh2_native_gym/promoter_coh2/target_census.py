"""Parse current visible target identities without leaking hidden squad members."""


def parse_target_census(fields, observer):
    if "aux_entity_visibility_verified" not in fields:
        return {}
    if fields["aux_entity_visibility_verified"] != "1":
        raise ValueError("target visibility census failed")
    ids = [int(v) for v in fields["aux_visible_entities"].split(",") if v]
    if len(ids) != len(set(ids)) or any(v <= 0 for v in ids):
        raise ValueError("invalid visible entity census")
    visible = set(ids)
    squads, seen, members_seen = [], set(), set()
    for raw in fields["aux_visible_squads"].split("/"):
        if not raw:
            continue
        identity, owner, members = raw.split(":")
        identity, owner = int(identity), int(owner)
        members = [int(v) for v in members.split(",") if v]
        if (identity <= 0 or identity in seen or owner <= 0 or owner == observer or not members
                or len(members) != len(set(members)) or not set(members) <= visible
                or members_seen.intersection(members)):
            raise ValueError("invalid visible squad membership")
        seen.add(identity); members_seen.update(members)
        squads.append({"id": identity, "owner_id": owner, "visible_entity_ids": members})
    return {"entity_visibility_verified": True, "visible_entity_ids": ids, "visible_squads": squads}
