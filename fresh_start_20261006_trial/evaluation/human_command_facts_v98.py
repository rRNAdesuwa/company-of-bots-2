"""Authored HUD command/map DTOs -> lossless human-accessible facts.

This module never equates an opaque UI pointer, provider slot, or icon with a
world actor. Selection-scoped menus are grouped as menus until an independent
stable ordinary-selection bracket associates them with an actor. Native v68
capture is read-only; visibility and field gates below are checked again here.
"""
from __future__ import annotations

import hashlib
from .human_frame_digest_v82 import FrameDigestContext, frame_digest
import math

from .human_accessible_input_v65 import canonical

GFX_SHA256 = 'ca3f6a45fbc1e6bbe8ac8ecdf992e211414c4bc687e75da6bc61669935843e9f'
NATIVE_INC_SHA256 = '46b54441ec3c75e6af69695c66017a26a5e545c324eb44206db1b2814fc2d922'
ROUTES = {
    '[class CommandCard_Commands]': {'selection.commandCardIssuables': 18660},
    '[class _TaskbarBridge]': {'selection.upgradeCardIssuables': 11674},
    '[class TaskbarBridge_HUDBuildQueue]': {'selection.buildQueueInProductionItems': 28081},
    '[class _AbilityCard]': {'localPlayer.abilitiesSecondary': 14824, 'localPlayer.abilities': 14825},
}
RESOURCE_CLASSES = {
    '[class ResourceDisplay_ResourceManpower]': 'manpower',
    '[class ResourceDisplay_ResourceMunitions]': 'munition',
    '[class ResourceDisplay_ResourceFuel]': 'fuel',
    '[class ResourceDisplay_ResourcePopcap]': 'population',
}
MAP_ROUTES = {
    'mapItemDataProvider': '[class MapItem]',
    'mapBlipDataProvider': '[class MapBlip]',
    'mapIconOverlayDataProvider': '[class MapIconOverlay]',
    'mapPathPreviewDataProvider': '[class MapPathPreview]',
    'issuableFeedbackDataProvider': '[class IssuableFeedback]',
}
ISSUABLE_KINDS = {
    0: 'ability', 1: 'construction_item', 2: 'construction_menu', 3: 'default_world',
    4: 'default_map', 5: 'entity_order', 6: 'ping', 7: 'select_production_building',
    8: 'squad_order', 9: 'production_upgrade', 10: 'production_spawn',
    11: 'squad_upgrade', 12: 'squad_reinforce',
}  # Exact constants assigned by Issuable::<cinit>, method 6357.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value, *, integer=False, fraction=False):
    require(type(value) in (int, float) and math.isfinite(value), 'UI numeric type/range')
    if integer:
        require(value == int(value) and value >= 0, 'UI nonnegative integer required')
        return int(value)
    if fraction:
        require(0 <= value <= 1, 'UI progress fraction required')
    return value


def _scalar(value, precision):
    if precision == 'display_integer':
        return _number(value, integer=True)
    if precision == 'display_fraction':
        return _number(value, fraction=True)
    if precision == 'render_geometry':
        return _number(value)
    if precision == 'display_text':
        require(type(value) is str, 'UI text required')
    else:
        require(type(value) in (bool, int, str), 'UI category required')
    return value


def gated_issuable_values(item, route):
    """Return permitted DTO paths, semantic values and explicit withheld gates.

    Gates correspond to coh2ui.gfx binding methods: production 26231/26232,
    recharge 33814, active 33815 / commander 39597, timer 28570, veterancy
    31082/14087/14088, tooltip warning 37842. Tooltip data is ordinary-hover
    reachable from a present menu entry; it need not already be hovered.
    """
    cls = item.get('constructor')
    queue = route == 'selection.buildQueueInProductionItems'
    require(cls == '[class InProductionItem]' if queue else
            cls in ('[class Issuable]', '[class SelectProductionBuildingIssuable]'), 'command DTO class/route mismatch')
    fields = item.get('fields')
    require(isinstance(fields, dict), 'command fields missing')
    if not queue and item.get('present') is False:
        require(not fields, 'absent command must have no captured fields')
        return [], []
    if not queue:
        require(type(fields.get('present')) is bool, 'command present gate missing')
        if not fields['present']:
            return [], []
    require(type(fields.get('available')) is bool, 'command availability missing')
    props = item.get('properties')
    require(isinstance(props, dict), 'normal hover properties missing')
    result, withheld = [], []
    if not queue:
        require(type(fields.get('type')) is int and fields['type'] in ISSUABLE_KINDS, 'unproved command kind')
        result.append(dict(path=['fields', 'type'], field='command_kind', value=ISSUABLE_KINDS[fields['type']],
                           precision='display_category', access='normal_hover', author_method=6357))

    def put(group, key, semantic, precision, access='on_screen', gate=None):
        source = fields if group == 'fields' else props
        if key not in source:
            return
        if gate is not None and not gate:
            withheld.append({'path': [group, key], 'reason': 'authored_display_gate_closed'})
            return
        if precision == 'display_fraction' and type(source[key]) in (int, float) and math.isfinite(source[key]) and not 0 <= source[key] <= 1:
            withheld.append(dict(path=[group,key], reason='display_fraction_out_of_range',
                semantic=semantic, precision=precision, raw_value=source[key]))
            return
        result.append(dict(path=[group, key], field=semantic,
                           value=_scalar(source[key], precision), precision=precision, access=access))

    for key in ('available', 'active', 'recharging', 'passive', 'passiveAvailable', 'toggled'):
        if key in fields:
            require(type(fields[key]) is bool, 'command Boolean required')
            put('fields', key, key, 'display_category')
    for resource in ('manpower', 'fuel', 'munition', 'command', 'population'):
        put('fields', resource + 'Cost', 'cost.' + resource, 'display_integer', 'normal_hover')
    # These fields are used by actual resource-cost controls; zero cost denotes
    # the deliberately omitted resource icon. Requirements with no proved HUD
    # binding stay out, even if the native DTO has a member of that name.
    if route.startswith('localPlayer.'):
        put('fields', 'commandRequirement', 'requirement.command_points', 'display_integer', 'normal_hover')
    put('fields', 'activeProgress', 'active_fraction', 'display_fraction',
        gate=fields.get('activeSecondsVisible') is True if route.startswith('localPlayer.') else fields.get('active') is True)
    put('fields', 'activeSecondsRemaining', 'active_seconds_remaining', 'display_integer',
        gate=fields.get('activeSecondsVisible') is True)
    put('fields', 'rechargeProgress', 'recharge_fraction', 'display_fraction', gate=fields.get('recharging') is True)
    put('fields', 'productions', 'production_count', 'display_integer', gate=fields.get('productionsVisible') is True)
    put('fields', 'productionProgress', 'production_fraction', 'display_fraction', gate=fields.get('productionsVisible') is True)
    if queue:
        put('fields', 'progress', 'production_fraction', 'display_fraction')
    for prop, semantic, precision in (
        ('veterancyPreviewRank', 'preview_veterancy_rank', 'display_integer'),
        ('veterancyPreviewRankProgress', 'preview_veterancy_fraction', 'display_fraction')):
        put('fields', prop, semantic, precision, 'normal_hover', fields.get('veterancyPreviewVisible') is True)
    for resource in ('manpower', 'fuel', 'munition', 'popcap'):
        key = resource + 'Unavailable'
        if key in fields:
            require(type(fields[key]) is bool, 'resource availability Boolean required')
            put('fields', key, 'unavailable.' + resource, 'display_category', 'normal_hover')
    for key in ('unavailablilityIcon', 'unavailablilityIconLarge', 'reasonUnavailable'):
        put('fields', key, key, 'display_text', 'normal_hover', bool(fields.get('reasonUnavailable')))
    for key in ('name', 'nameShort', 'help', 'briefText', 'extraText', 'icon', 'symbolIcon', 'usage'):
        put('properties', key, key, 'display_text', 'on_screen' if key == 'icon' else 'normal_hover')
    # Text expresses the user's configured key, while code is an internal VK.
    for key, value in (item.get('hotkeys') or {}).items():
        require(key in ('issueHotkey', 'cancelHotkey'), 'unknown hotkey route')
        if value is not None:
            require(isinstance(value, dict) and type(value.get('text')) is str, 'hotkey text missing')
            result.append(dict(path=['hotkeys', key, 'text'], field=key + '.text', value=value['text'],
                               precision='display_text', access='normal_hover'))
    return result, withheld


def _provider_rows(provider):
    require(provider.get('complete') is True, 'incomplete command provider')
    length = provider.get('length')
    require(type(length) is int and 0 <= length <= 4096 and len(provider.get('items', [])) == length,
            'command provider silently truncated')
    for i, wrapper in enumerate(provider['items']):
        require(isinstance(wrapper, dict), 'missing command provider row')
        if wrapper.get('empty_slot') is True:
            continue
        require(wrapper.get('provider_index') == i and isinstance(wrapper.get('item'), dict), 'command provider slot mismatch')
        yield i, wrapper['item']


def collect_command_facts(frame, *, observed_at, episode, observer, scope, frame_context=None):
    """Collect on-screen/normal-hover facts, with no invented actor association.

    ``scope`` is an already authenticated WorldScope. Caller must additionally
    authenticate FILETIME in its observer bracket and retain this exact frame.
    The receipt intentionally cannot certify complete all-unit menu coverage.
    """
    require(scope.episode == episode and scope.observer == observer, 'command scope episode/owner mismatch')
    require(type(observed_at) in (int, float) and math.isfinite(observed_at) and observed_at >= 0, 'command observation clock')
    require(frame.get('schema') in ('native_display_tree_semantic_v68_candidate', 'native_display_tree_semantic_v69_candidate',
                                  'native_display_tree_semantic_v70_candidate', 'native_display_tree_semantic_v71_candidate',
                                  'native_display_tree_semantic_v72_candidate', 'native_display_tree_semantic_v73_candidate',
                                  'native_display_tree_semantic_v74_candidate'), 'command frame schema')
    require(all(frame.get(k) is True for k in ('binding_cycle_complete', 'normal_binder_called_once',
                                              'actual_stage_attached', 'tree_complete')), 'command frame incomplete')
    frame_hash = frame_digest(frame, frame_context)
    facts, withheld, menus, census = [], [], [], []
    seen_paths = set()

    def add(subject, domain, field, value, precision, path, access='on_screen', method=None):
        value = _scalar(value, precision)
        facts.append(dict(domain=domain, subject=subject, field=field, value=value, unit=None,
            precision=precision, access=access, knowledge='current', observed_at=observed_at,
            evidence=dict(kind='normal_hud_dto_v69', frame_sha256=frame_hash, source_path=path,
                          gfx_sha256=GFX_SHA256, author_method=method, episode=episode, observer=observer)))

    for ni, node in enumerate(frame.get('nodes', [])):
        if not node.get('ui_accessible') and not node.get('ui_map'):
            continue
        nodepath = node.get('path')
        require(type(nodepath) is str and nodepath not in seen_paths, 'duplicate/missing UI node path')
        seen_paths.add(nodepath)
        if node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            withheld.append(dict(node=nodepath, reason='display_chain_gate_closed_or_unread'))
            continue
        hud = node.get('ui_accessible')
        if hud:
            require(hud.get('complete') is True, 'incomplete HUD DTO capture')
            cls = hud.get('constructor'); base = ['nodes', ni, 'ui_accessible']
            if cls in RESOURCE_CLASSES:
                resource = hud.get('resource', {})
                require(resource.get('resource') == RESOURCE_CLASSES[cls], 'resource component mismatch')
                labels = resource.get('display', {})
                required = {'amount_text', 'cap_text' if resource['resource'] == 'population' else 'rate_text'}
                require(set(labels) == required, 'resource display labels missing')
                for label, value in labels.items():
                    add('own_hud_display', 'economy_population', resource['resource'] + '.' + label,
                        value, 'display_text', base + ['resource', 'display', label])
            else:
                require(cls in ROUTES, 'unproved command component class')
                seen_routes = set()
                for pi, provider in enumerate(hud.get('providers', [])):
                    route = provider.get('route')
                    require(route in ROUTES[cls] and route not in seen_routes, 'command component/provider mismatch')
                    seen_routes.add(route)
                    if provider.get('accessible') is False:
                        withheld.append(dict(node=nodepath, route=route, reason='control_hidden'))
                        continue
                    rows = list(_provider_rows(provider))
                    queue = route == 'selection.buildQueueInProductionItems'
                    present_count = len(rows) if queue else sum(
                        dto.get('fields', {}).get('present', dto.get('present')) is True for _, dto in rows)
                    census.append(dict(node=nodepath, route=route, source_length=provider['length'],
                                       source_rows=len(rows), present_rows=present_count))
                    if route.startswith('selection.'):
                        menus.append(dict(node=nodepath, route=route, association='current_ui_selection',
                                          actor_binding_requires='stable_authenticated_normal_selection_bracket'))
                    for index, dto in rows:
                        values, dropped = gated_issuable_values(dto, route)
                        subject = 'ui_command:' + nodepath + ':' + route + ':' + str(index)
                        kind = dto.get('fields', {}).get('type')
                        domain = ('production_reinforcement' if route == 'selection.buildQueueInProductionItems' or kind in (1, 2, 7, 10, 12)
                                  else 'unit_orders' if kind in (3, 4, 5, 6, 8) else 'abilities_upgrades')
                        for entry in values:
                            add(subject, domain, entry['field'], entry['value'], entry['precision'],
                                base + ['providers', pi, 'items', index, 'item'] + entry['path'],
                                entry['access'], entry.get('author_method', ROUTES[cls][route]))
                        withheld.extend(dict(subject=subject, **v) for v in dropped)
                    # A complete visible empty menu is human-readable absence,
                    # distinct from an unobserved/hidden provider. Retain it as
                    # typed policy facts; actor association and observation age
                    # follow the same selection bracket as every other entry.
                    summary = 'ui_command:' + nodepath + ':' + route + ':summary'
                    summary_domain = ('production_reinforcement' if queue else
                                      'unit_orders' if route == 'selection.commandCardIssuables' else 'abilities_upgrades')
                    for field, value, precision in (
                        ('slot_count', provider['length'], 'display_integer'),
                        ('present_count', present_count, 'display_integer'),
                        ('route_visible', True, 'display_category')):
                        add(summary, summary_domain, field, value, precision,
                            base + ['providers', pi], method=ROUTES[cls][route])
                require(seen_routes == set(ROUTES[cls]), 'missing complete command provider route')

        ui_map = node.get('ui_map')
        if ui_map:
            require(ui_map.get('complete') is True and ui_map.get('constructor') in
                    ('[class _MiniMapContent]', '[class _TacticalMapContent]'), 'incomplete/unproved map component')
            flag = ui_map.get('display_flag'); require(type(flag) is int and 0 < flag <= 0xffffffff, 'actual map display flag missing')
            base = ['nodes', ni, 'ui_map']; seen_routes = set()
            for pi, provider in enumerate(ui_map.get('providers', [])):
                require(isinstance(provider, dict), 'missing map provider')
                route = provider.get('route'); require(route in MAP_ROUTES and route not in seen_routes, 'map provider route')
                seen_routes.add(route)
                length = provider.get('source_length'); excluded = provider.get('excluded_by_actual_display_flags')
                rows = provider.get('items')
                require(type(length) is int and 0 <= length <= 4096 and type(excluded) is int and excluded >= 0 and
                        isinstance(rows, list) and length == len(rows) + excluded, 'map provider dropped rows without display gate')
                indexes = set()
                for ri, item in enumerate(rows):
                    index = item.get('provider_index')
                    require(type(index) is int and 0 <= index < length and index not in indexes, 'map slot index duplicate/range')
                    indexes.add(index)
                    require(item.get('constructor') == MAP_ROUTES[route] and isinstance(item.get('fields'), dict), 'map DTO class mismatch')
                    fields = item['fields']; src = base + ['providers', pi, 'items', ri, 'fields']
                    subject = 'ui_map:' + nodepath + ':' + route + ':' + str(index)
                    if route == 'mapItemDataProvider':
                        flags = fields.get('displayFlags')
                        require(type(flags) is int and 0 <= flags <= 0xffffffff and flags & flag != 0, 'map marker violates actual displayFlags')
                    if route in ('mapItemDataProvider', 'mapBlipDataProvider', 'mapIconOverlayDataProvider'):
                        require('x' in fields and 'z' in fields, 'map marker position missing')
                        for key in ('x', 'z', 'heading', 'iconScale'):
                            if key in fields:
                                add(subject, 'camera_minimap', key, fields[key], 'render_geometry', src + [key], 'normal_menu', 4695)
                        for key in ('icon', 'captureState'):
                            if key in fields:
                                add(subject, 'camera_minimap', key, fields[key], 'display_text', src + [key], 'normal_menu', 4695)
                        if 'color' in fields:
                            add(subject, 'camera_minimap', 'color', _number(fields['color'], integer=True), 'display_category', src + ['color'], 'normal_menu', 4695)
                    elif route == 'mapPathPreviewDataProvider':
                        for key, precision in (('alpha', 'display_fraction'), ('color', 'display_category')):
                            if key in fields.get('fields', {}):
                                add(subject, 'camera_minimap', key, fields['fields'][key], precision, src + ['fields', key], 'normal_menu', 4708)
                        points = fields.get('points'); require(isinstance(points, list), 'map path points missing')
                        for j, point in enumerate(points):
                            for axis in ('x', 'y'):
                                add(subject, 'camera_minimap', 'path.' + str(j) + '.' + axis, point[axis], 'render_geometry', src + ['points', j, axis], 'normal_menu', 4708)
                    else:
                        add(subject, 'camera_minimap', 'command', fields['fields']['command'], 'display_text', src + ['fields', 'command'], 'normal_menu')
                        for axis in ('x', 'z'):
                            add(subject, 'camera_minimap', axis, fields['position'][axis], 'render_geometry', src + ['position', axis], 'normal_menu')
                census.append(dict(node=nodepath, route=route, source_length=length, displayed_rows=len(rows), excluded=excluded))
            require(seen_routes == set(MAP_ROUTES), 'map provider route missing')
            points = ui_map.get('camera_perspective_world')
            require(isinstance(points, list) and len(points) == 4, 'minimap camera perspective rectangle missing')
            for i, point in enumerate(points):
                for axis in ('x', 'z'):  # Camera height is not drawn in the map rectangle.
                    add('ui_camera:' + nodepath, 'camera_minimap', 'corner.' + str(i) + '.' + axis,
                        point[axis], 'render_geometry', base + ['camera_perspective_world', i, axis], 'normal_menu', 4707)
    keys = [(f['domain'], f['subject'], f['field']) for f in facts]
    require(len(keys) == len(set(keys)), 'duplicate command/map fact')
    receipt = dict(schema='human_command_facts_v69', frame_sha256=frame_hash,
        fact_count=len(facts), domain_counts={d: sum(f['domain'] == d for f in facts) for d in sorted({f['domain'] for f in facts})},
        provider_census=census, withheld_fields=withheld, selection_menus=menus,
        actor_identity_inferred=False, all_actor_menu_coverage=False, formal_training_allowed=False,
        callback_scope_sha256=scope.evidence_sha256, source_values_synthesized=0)
    return facts, receipt


def verify_command_fact(fact, frame, *, observed_at, episode, observer, scope):
    """Recompute all route, visibility and value gates from retained raw input."""
    facts, _ = collect_command_facts(frame, observed_at=observed_at, episode=episode, observer=observer, scope=scope)
    return any(canonical(expected) == canonical(fact) for expected in facts)
