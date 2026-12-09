"""UNRELEASED: keep neutral HM120 entity separate from visible foreign crew.

Only a candidate for a future audited release. Raw callback/ownership, entities,
exact visibility and native attack legality remain unchanged. The original
encoder and all its other ownership guards still run on the projected census.
"""
import copy

OBSERVED_NEUTRAL_TEAM_WEAPON = 'races/soviet/team_weapons/hm-120_38_mortar_mp'

def project_visible_crew(row, observer):
    auxiliary=row.get('own_auxiliary',{})
    assert auxiliary.get('available') is True and auxiliary.get('observer_player_id')==observer
    assert auxiliary.get('entity_visibility_verified') is True
    entities={e['id']:e for e in row['entities']}
    assert len(entities)==len(row['entities'])
    exact=set(auxiliary['visible_entity_ids']);groups=[];changes=[]
    for squad in auxiliary.get('visible_squads',[]):
        ids=squad['visible_entity_ids'];owner=squad.get('owner_id')
        assert len(ids)==len(set(ids))
        group=[entities[i] for i in ids if i in entities and i in exact and entities[i].get('visible') is True and entities[i].get('owner_id')!=observer]
        mismatch=[e for e in group if e.get('owner_id')!=owner]
        if not mismatch:groups.append(squad);continue
        # Never infer the neutral object's allegiance from its nearby crew.
        # Unknown/other-owner soldiers and any non-whitelisted mixed census
        # remain hard errors. Own-entity overlap is left for original guards.
        if not (type(owner) is int and owner!=observer
                and any(e.get('owner_id')==owner for e in group)
                and all(e.get('owner_id') is None and e.get('blueprint','').replace('\\','/').removesuffix('.rgd')==OBSERVED_NEUTRAL_TEAM_WEAPON for e in mismatch)):
            raise ValueError('unresolved visible squad ownership conflict')
        removed={e['id'] for e in mismatch};projected=dict(squad,visible_entity_ids=[i for i in ids if i not in removed])
        groups.append(projected);changes.append(dict(squad_id=squad['id'],actual_squad_owner=owner,neutral_entity_ids=sorted(removed),neutral_owner_preserved=True))
    if not changes:return row,[]
    projected=dict(row,own_auxiliary=dict(auxiliary,visible_squads=groups))
    assert projected['entities'] is row['entities'] and projected['own_auxiliary']['visible_entity_ids'] is auxiliary['visible_entity_ids']
    return projected,changes
