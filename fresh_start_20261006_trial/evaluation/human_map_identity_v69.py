"""Same-frame MapItem.getItem -> normal roster identity proof.

Opaque UI references stay in evidence. No distance, blueprint, health, count,
or provider order is used to associate units. This establishes UI-to-UI
identity only; a world actor ID still requires an independent causal binding.
"""
import hashlib
import math

from .human_accessible_input_v65 import canonical


def require(ok, why):
    if not ok:
        raise ValueError(why)


def map_roster_identity_links(frame):
    require(frame.get('binding_cycle_complete') is True and frame.get('tree_complete') is True,
            'incomplete native frame for UI identity join')
    frame_sha = hashlib.sha256(canonical(frame)).hexdigest()
    roster = {}; links = []; unbound = []
    for ni, node in enumerate(frame.get('nodes', [])):
        value = node.get('ui_roster')
        if not value or node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            continue
        require(value.get('complete') is True, 'roster identity provider incomplete')
        for pi, provider in enumerate(value.get('providers', [])):
            if provider.get('route') not in ('unitDataProvider', 'selectionDataProvider', 'subselectionDataProvider'):
                continue
            require(provider.get('complete') is True and provider.get('length') == len(provider.get('items', [])),
                    'roster identity provider truncated')
            for i, item in enumerate(provider['items']):
                require(item.get('provider_index') == i, 'roster identity slot index')
                cls = item.get('constructor'); identity = item.get('ui_object_identity_not_policy')
                require(cls in ('[class Squad]', '[class Entity]', '[class StrategicPoint]') and
                        isinstance(identity, str) and identity, 'roster identity/class missing')
                old = roster.setdefault(identity, dict(constructor=cls, paths=[]))
                require(old['constructor'] == cls, 'same UI identity has inconsistent class')
                old['paths'].append(['nodes', ni, 'ui_roster', 'providers', pi, 'items', i])
    for ni, node in enumerate(frame.get('nodes', [])):
        value = node.get('ui_map')
        if not value or node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            continue
        require(value.get('complete') is True, 'map identity provider incomplete')
        flag = value.get('display_flag')
        require(type(flag) is int and 0 < flag <= 0xffffffff, 'map identity display flag missing')
        for pi, provider in enumerate(value.get('providers', [])):
            if provider.get('route') != 'mapItemDataProvider':
                continue
            require(provider['source_length'] == len(provider['items']) + provider['excluded_by_actual_display_flags'],
                    'map identity provider dropped records')
            for i, item in enumerate(provider['items']):
                source = ['nodes', ni, 'ui_map', 'providers', pi, 'items', i]
                require(item.get('constructor') == '[class MapItem]', 'map item class unproved')
                fields = item['fields']; flags = fields.get('displayFlags')
                require(type(flags) is int and flags & flag, 'map identity not displayed')
                child = item.get('selectable_ui_identity')
                if not child or child.get('available') is not True:
                    unbound.append(dict(source_path=source, reason=(child or {}).get('reason', 'getItem_not_captured')))
                    continue
                require(child.get('author_method') == 4688 and child.get('map_item_connected') is True,
                        'MapItem.getItem identity is not gated by authored route')
                identity = child.get('ui_object_identity_not_policy')
                if identity not in roster:
                    unbound.append(dict(source_path=source, reason='selectable_not_in_current_roster'))
                    continue
                require(child.get('constructor') == roster[identity]['constructor'], 'map/roster class mismatch')
                pos = [fields.get('x'), fields.get('z')]
                require(all(type(v) in (int, float) and math.isfinite(v) for v in pos), 'map identity position missing')
                links.append(dict(schema='same_frame_map_roster_identity_v69', frame_sha256=frame_sha,
                    native_sequence=frame['sequence'], pid=frame['pid'], constructor=child['constructor'],
                    ui_identity_not_policy=identity, map_source_path=source,
                    roster_source_paths=roster[identity]['paths'], map_position=pos,
                    map_position_source='authored_map_item_display_position', runtime_actor_id=None))
    return links, dict(frame_sha256=frame_sha, joined=len(links), unbound=unbound,
                       world_actor_identity_inferred=False, positional_matching_used=False,
                       opaque_handles_policy_features=False)
