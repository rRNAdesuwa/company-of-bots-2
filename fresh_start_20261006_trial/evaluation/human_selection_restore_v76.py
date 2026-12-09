"""Plan ordinary selection restoration from a fresh own-scope callback.

Losing an actor from the own census does not establish death; no hidden lookup
is used to distinguish death, capture or another ownership change.
"""
from .human_native_facts_v68 import selection_from_auxiliary
from .player_display_v23 import selectable_entity


def restoration_plan(original, auxiliary, *, episode, observer):
    scope, _ = selection_from_auxiliary(auxiliary, episode=episode, observer=observer)
    buildings = auxiliary['player_information']['domains']['player_view_v23']['own_buildings']
    target = []; removed = []
    for actor in sorted(set(original)):
        kind, runtime_id = actor
        if kind not in ('squad', 'entity') or type(runtime_id) is not int or runtime_id<=0:
            raise ValueError('original selection actor invalid')
        if scope.relation(kind, runtime_id) != 'own':
            removed.append(dict(actor=list(actor),reason='removed_from_current_own_scope'))
            continue
        if kind == 'entity':
            rows=[row for row in buildings if row.get('actor_id') == runtime_id]
            if len(rows) != 1:
                raise ValueError('current own original entity lacks unique selectability evidence')
            if not selectable_entity(rows[0]):
                removed.append(dict(actor=list(actor),reason='no_longer_static_selectable'))
                continue
        target.append(actor)
    return dict(target=tuple(target), removed=removed,
                original_selection=tuple(sorted(set(original))),
                scope_callback_sequence=scope.callback_sequence,
                scope_game_time=scope.game_time,
                inferred_death=False, hidden_lookup=False)
