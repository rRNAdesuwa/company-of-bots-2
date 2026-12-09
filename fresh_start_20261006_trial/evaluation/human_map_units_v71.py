"""Normally hover-accessible map SelectableItem DTOs, without guessed GameIDs.

A map-visible object is an independent UI subject, including its displayed
position. No pointer, slot or position is used as an action target or to join it
to a callback actor. Facts describe the current accessible UI presentation at
the retained native capture time. Disappeared objects produce no new facts.
"""
from __future__ import annotations
import hashlib
from .human_frame_digest_v82 import FrameDigestContext, frame_digest
import math
from .human_accessible_input_v65 import canonical

GFX_SHA256 = 'ca3f6a45fbc1e6bbe8ac8ecdf992e211414c4bc687e75da6bc61669935843e9f'
NATIVE_INC_SHA256 = 'ce17db9caf77bb4fda6311318b2eae39796e7b6fc28ae9ca130221b0d994d7f7'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def collect_map_unit_facts(frame, *, observed_at, episode, observer, scope, frame_context=None):
    # Imported here because NativeFactSource calls this mapper during capture.
    from .human_native_facts_v68 import gated_dto_values
    require(scope.episode == episode and scope.observer == observer, 'map DTO scope episode/owner')
    require(frame.get('binding_cycle_complete') is True and frame.get('tree_complete') is True,
            'map DTO requires complete native display capture')
    at = (frame['filetime'] - 116444736000000000) / 10000000.
    require(observed_at == at, 'map DTO observation clock differs')
    frame_sha = frame_digest(frame, frame_context)
    facts = []; excluded = []; subjects = []
    def emit(subject, domain, field, value, precision, path, *, unit=None, gate=None, identity=None):
        facts.append(dict(domain=domain, subject=subject, field=field, value=value, unit=unit,
            precision=precision, access='normal_hover', knowledge='current', observed_at=observed_at,
            evidence=dict(kind='normal_map_selectable_ui_v71', episode=episode, observer=observer,
                frame_sha256=frame_sha, native_sequence=frame['sequence'], source_path=path,
                authored_gfx_sha256=GFX_SHA256, native_include_sha256=NATIVE_INC_SHA256,
                author_tooltip_method=4688, author_display_method=4695, authored_field_gate=gate,
                ui_identity_not_policy=identity, world_actor_identity_inferred=False,
                observation_semantics='current_accessible_ui_presentation',
                current_hidden_world_state_inferred=False)))
    for ni, node in enumerate(frame.get('nodes', [])):
        value = node.get('ui_map')
        if not value or node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            continue
        require(value.get('complete') is True and value.get('constructor') in
                ('[class _MiniMapContent]', '[class _TacticalMapContent]'), 'map DTO source incomplete/class')
        flag = value.get('display_flag')
        require(type(flag) is int and 0 < flag <= 0xffffffff, 'map DTO display flag')
        for pi, provider in enumerate(value.get('providers', [])):
            if provider.get('route') != 'mapItemDataProvider':
                continue
            require(type(provider.get('source_length')) is int and
                    provider['source_length'] == len(provider['items']) + provider['excluded_by_actual_display_flags'],
                    'map DTO provider dropped records')
            indices = set()
            for ri, item in enumerate(provider['items']):
                base = ['nodes', ni, 'ui_map', 'providers', pi, 'items', ri]
                index = item.get('provider_index')
                require(type(index) is int and 0 <= index < provider['source_length'] and index not in indices,
                        'map DTO provider index')
                indices.add(index)
                fields = item.get('fields') or {}
                flags = fields.get('displayFlags')
                require(item.get('constructor') == '[class MapItem]' and type(flags) is int and bool(flags & flag),
                        'map DTO not currently displayed')
                dto = item.get('selectable_ui_identity')
                if not dto or dto.get('available') is not True or 'fields' not in dto:
                    excluded.append(dict(path=base, reason='no_normal_hover_dto'))
                    continue
                require(dto.get('map_item_connected') is True and dto.get('author_method') == 4688 and
                        dto.get('normal_access_route') == 'MapContent.getTooltipSelectableItem',
                        'map DTO normal hover source not proved')
                require(dto.get('constructor') in ('[class Squad]', '[class Entity]', '[class StrategicPoint]', '[class SelectableItem]'),
                        'map DTO unknown class')
                identity = dto.get('ui_object_identity_not_policy')
                require(type(identity) is str and identity, 'map DTO evidence identity missing')
                position = [fields.get('x'), fields.get('z')]
                require(all(type(v) in (int, float) and math.isfinite(v) for v in position), 'map DTO position missing')
                require(type(dto['fields']) is dict, 'map DTO scalar fields missing')
                # Sequence prevents provider-slot reuse from becoming an
                # accidental historical actor join. getItem can construct a
                # temporary wrapper whose address is immediately reused for
                # another map item, even within this frame. Therefore neither
                # deduplication nor cross-map grouping uses that handle.
                subject = 'map_visible:' + str(frame['sequence']) + ':' + node['path'] + ':' + str(index)
                subjects.append(dict(subject=subject, ui_identity_not_policy=identity, source_path=base))
                for axis, coordinate in zip(('x', 'z'), position):
                    emit(subject, 'camera_minimap', 'map_position_' + axis, coordinate, 'render_geometry',
                         base + ['fields', axis], unit='authored_map_coordinate', identity=identity)
                for source in ('icon', 'color'):
                    if source in fields:
                        v = fields[source]
                        require(type(v) is str if source == 'icon' else type(v) is int, 'map display icon/color type')
                        emit(subject, 'unit_identity_body', 'map_' + source, v,
                             'display_text' if source == 'icon' else 'display_category',
                             base + ['fields', source], identity=identity)
                # Own-only veterancy progress is never exposed on an unjoined
                # subject. Remaining normal gates are the shared authored ones.
                values, withheld = gated_dto_values(dto['fields'], relation='unjoined_map_visible')
                for value in values:
                    field = value['field']
                    if value['child']:
                        field = value['child'].lstrip('/') + '.' + field
                    emit(subject, value['domain'], field, value['value'], value['precision'],
                         base + ['selectable_ui_identity', 'fields', value['property']],
                         gate=value['gate'], identity=identity)
                excluded.extend(dict(path=base, **row) for row in withheld)
    return facts, dict(schema='normal_map_selectable_facts_v71', frame_sha256=frame_sha,
        subjects=subjects, objects=len(subjects), fact_count=len(facts), withheld=excluded,
        world_actor_identity_inferred=False, source_scope='currently_displayed_connected_normal_tooltip_DTO',
        hidden_objects_requeried=False, map_slot_is_action_target=False,
        temporary_getitem_handles_not_deduplicated_or_persisted=True,
        disappearance_is_not_death=True, observed_at=observed_at,
        current_world_state_claimed=False, facts_are_current_accessible_ui_presentation=True)


def verify_map_unit_fact(fact, frame, *, observed_at, episode, observer, scope):
    rows, receipt = collect_map_unit_facts(frame, observed_at=observed_at,
        episode=episode, observer=observer, scope=scope)
    return any(canonical(row) == canonical(fact) for row in rows)
