"""Concrete per-domain closure of normally accessible decision surfaces.

Unknown is a typed observation mask with a retained reason, never a guessed
number. Missing required native providers/fields, uninspected own actors,
unresolved blueprint mechanisms and dropped terrain cells remain failures.
"""
from __future__ import annotations
import copy
import hashlib

from .human_accessible_input_v65 import REQUIRED_DOMAINS, canonical
from .human_command_facts_v69 import ROUTES, RESOURCE_CLASSES, MAP_ROUTES
from .human_native_facts_v68 import DTO_RULES

SURFACES = {
 'unit_identity_body': ['authenticated own/visible blueprint census', 'normal unit name/portrait/help DTO', 'public RGD base health/armor/weapons/speed/loadout', 'accessible actor position'],
 'unit_health': ['own/visible UI health bar', 'teamWeaponHealthVisible and hasDriver gates', 'unknown current numeric health modifiers'],
 'unit_members': ['own remaining members', 'normal size/driverSize gates', 'foreign unobserved members explicitly unknown'],
 'unit_equipment': ['normal weaponIcon/driverWeaponIcon', 'public fixed weapon stats', 'undisplayed current inventory explicitly unknown'],
 'unit_veterancy': ['rankVisible/rank/progress', 'foreign rank progress not available to observer'],
 'unit_status': ['own cover/suppression/pin/retreat/movement/garrison', 'normal freeze/setup/driver/state gates'],
 'unit_orders': ['own current destination', 'ordinary per-actor order menu', 'no foreign hidden orders'],
 'production_reinforcement': ['every current own actor command/upgrade/build queue provider', 'normal hover price/requirements/availability', 'dynamic queue count/progress'],
 'abilities_upgrades': ['every current own actor command/upgrade provider', 'localPlayer abilities and abilitiesSecondary', 'active/recharge/tooltip gates'],
 'economy_population': ['four actual HUD resource labels', 'authenticated own stock/income/population/game clock'],
 'technology_commander': ['authenticated own command points/activation/unlocks', 'normal technology/upgrade prerequisites and menu'],
 'objectives_supply': ['all authenticated public objectives and ownership/supply/capture gates', 'public VP counters'],
 'terrain_cover': ['all authored height cells', 'all public region cells', 'unit cover indicators', 'dynamic unobserved terrain explicitly unknown'],
 'world_visibility_events': ['exact current own/visible scope', 'current accessible world/map positions', 'no hidden position extrapolation'],
 'selection_tooltips': ['complete normal unit selection/name/help/extra text', 'ordinary command tooltip properties'],
 'camera_minimap': ['complete actual displayed map providers with displayFlags', 'actual camera perspective corners'],
 'history': ['episode-local observed facts and menu facts with real ages', 'no hidden current lookup or disappearance-as-death'],
}
INVENTORY_SHA256 = hashlib.sha256(canonical(SURFACES)).hexdigest()
ENTITY_PROPERTIES = frozenset(('displayName', 'displayHelpText', 'displayExtraText', 'portraitIcon', 'symbolIcon',
    'health', 'healthVisible', 'teamWeaponHealth', 'teamWeaponHealthVisible', 'isHold', 'isInHold', 'squadSlotCount',
    'inSelection', 'inSubselection', 'hotkeyGroup', 'inHotkeyGroup'))
SQUAD_PROPERTIES = ENTITY_PROPERTIES | frozenset(r[0] for r in DTO_RULES) | frozenset(
    ('rankVisible', 'showOrderProgress', 'showFreezing', 'showWeaponSetup', 'hasDriver'))


def _mask(source, domain, subject, field, reason, proof):
    if any(f['domain'] == domain and f['subject'] == subject and f['field'] == field
           for f in source._facts.values()):
        return
    source._insert(dict(domain=domain, subject=subject, field=field, value=None, unit=None,
        precision='display_decimal', access='normal_selection', knowledge='unknown',
        observed_at=source.decision_time, evidence=dict(kind='explicit_accessibility_unknown_v70',
        reason=reason, episode=source.episode, observer=source.observer, source=copy.deepcopy(proof))))


def close_surfaces(source, *, menu_census):
    """Reconstruct closure from actual source providers and causal menu ledger."""
    missing = {d: [] for d in REQUIRED_DOMAINS}
    aux = source.correlation['auxiliary']; native = aux['player_information']['domains']['player_view_v23']
    menus = menu_census.receipt(source.decision_time)
    menu_missing = menus['missing_subjects']
    actors = dict(menu_census.active)
    current_proofs = getattr(source, '_actor_surface_proofs', {})
    actor_proofs = {**menu_census.actor_surfaces, **current_proofs}
    unit_domains = ('unit_identity_body','unit_health','unit_members','unit_equipment','unit_veterancy',
                    'unit_status','selection_tooltips')
    for subject, (kind, runtime_id, _) in actors.items():
        proofs = actor_proofs.get(subject, [])
        if subject not in source._bindings:
            missing['unit_identity_body'].append(subject + ':accessible_position')
            missing['world_visibility_events'].append(subject + ':accessible_position')
        if not proofs:
            for d in unit_domains:
                missing[d].append(subject + ':normal_unit_DTO_not_observed')
            continue
        expected = SQUAD_PROPERTIES if kind == 'squad' else ENTITY_PROPERTIES
        captured = set().union(*(set(p['captured_properties']) for p in proofs))
        for property_name in sorted(expected - captured):
            matched = [r[1] for r in DTO_RULES if r[0] == property_name or r[4] == property_name]
            for d in matched or ['unit_identity_body']:
                missing[d].append(subject + ':DTO.' + property_name)
        # Fixed mechanics and current hidden modifiers are distinct concepts.
        for field in ('current_exact_maximum_health', 'current_exact_armor', 'current_exact_weapon_damage'):
            _mask(source, 'unit_identity_body', subject, field, 'normal_UI_reports_base_mechanics_and_status_but_not_hidden_modified_number', proofs)
        _mask(source, 'unit_equipment', subject, 'undisplayed_inventory', 'normal_UI_weapon_icon_does_not_reveal_internal_inventory_slots', proofs)
    # Enemy state omitted by a normal access gate stays explicitly unknown.
    # The visible subject census itself is exact; no invisible enemies appear.
    for sid in source.scope.visible_squads:
        subject = 'squad:' + str(sid)
        if subject not in current_proofs:
            proof = dict(callback_sha256=source.scope.evidence_sha256, visible_squad=sid,
                         normal_DTO_currently_bound=False)
            for domain, field in (('unit_members', 'remaining_models'), ('unit_equipment', 'weapon_icon'),
                                  ('unit_veterancy', 'rank'), ('unit_status', 'status_description')):
                _mask(source, domain, subject, field, 'currently_visible_subject_but_detail_not_yet_observed_through_normal_selection', proof)
    static = source._static_receipt
    if static is None:
        missing['unit_identity_body'].append('public_static_RGD_catalogue_not_attached')
        missing['unit_equipment'].append('public_static_weapon_catalogue_not_attached')
    elif static['requested_unresolved']:
        missing['unit_identity_body'].extend('blueprint:' + str(x) + ':static_mechanics_unresolved' for x in static['requested_unresolved'])

    required_routes = {r for routes in ROUTES.values() for r in routes}
    actual_routes = {p['route'] for p in (source._command_receipt or {}).get('provider_census', [])}
    # An ordinary selection menu need not remain open at decision time. Its
    # exact per-actor observations are retained with real ages by the ledger.
    for seen in menus['inspected'].values():
        actual_routes.update(seen['complete_routes'])
    for excluded in menus['not_applicable_routes'].values():
        actual_routes.update(excluded['routes'])
    for route in sorted(required_routes - actual_routes):
        domains = ('abilities_upgrades',) if route.startswith('localPlayer.') else ('production_reinforcement','unit_orders','selection_tooltips')
        for d in domains:
            missing[d].append('native_provider:' + route)
    for d in ('production_reinforcement','abilities_upgrades','unit_orders','technology_commander','selection_tooltips'):
        missing[d].extend(s + ':ordinary_actor_menu_not_observed_or_changed' for s in menu_missing)
    resources = set(); map_rows = []
    for node in source.frame['nodes']:
        if node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
            continue
        hud = node.get('ui_accessible') or {}
        if hud.get('constructor') in RESOURCE_CLASSES and hud.get('complete') is True:
            resources.add(RESOURCE_CLASSES[hud['constructor']])
        if node.get('ui_map'):
            map_rows.append(node['ui_map'])
    for name in set(RESOURCE_CLASSES.values()) - resources:
        missing['economy_population'].append('actual_HUD_resource_label:' + name)
    for field in ('manpower','munition','fuel','population_used','population_cap','game_seconds'):
        if not any(f['domain']=='economy_population' and f['subject']=='own_hud' and f['field']==field for f in source._facts.values()):
            missing['economy_population'].append('authenticated_own_hud:' + field)
    if not any(set(p['route'] for p in r.get('providers', [])) == set(MAP_ROUTES)
               and r.get('complete') is True and len(r.get('camera_perspective_world', [])) == 4 for r in map_rows):
        missing['camera_minimap'].append('complete_displayed_map_and_four_camera_corners')
        missing['world_visibility_events'].append('complete_displayed_map_provider')
    commander = aux['player_information']['domains'].get('own_production', {}).get('commander') or {}
    for field in ('command_points','activation_observed','guards_unlocked','hm120_unlocked','t34_85_unlocked'):
        if field not in commander:
            missing['technology_commander'].append('own_commander.' + field)
    if not native.get('public_points'):
        missing['objectives_supply'].append('authenticated_public_objective_census')
    if sum(f['domain']=='objectives_supply' and f['field']=='victory_points' for f in source._facts.values()) != 2:
        missing['objectives_supply'].append('both_public_VP_counters')
    _, terrain = source.terrain_tokens()
    if terrain['dropped_source_samples'] != 0:
        missing['terrain_cover'].append('dropped_authored_terrain_cells')
    _mask(source, 'terrain_cover', 'public_map', 'unobserved_dynamic_terrain_changes',
          'authored_base_map_is_known_but_unobserved_current_changes_are_not', terrain['identity'])
    if source._history_receipt is None:
        missing['history'].append('episode_causal_history_not_applied')
    elif not source._history_receipt['closed_from_native_sequence_one']:
        missing['history'].append('history_capture_did_not_start_at_native_sequence_one')

    counts = {d: sum(f['domain']==d for f in source._facts.values()) for d in REQUIRED_DOMAINS}
    evidence = dict(kind='human_normal_surface_census_v70', episode=source.episode, observer=source.observer,
        inventory_sha256=INVENTORY_SHA256, frame_sha256=source.frame_sha256,
        callback_sha256=source.scope.evidence_sha256, menu_census_sha256=hashlib.sha256(canonical(menus)).hexdigest(),
        static_mechanics=copy.deepcopy(static), terrain_token_count=terrain['token_count'],
        source_unknown_count=sum(f['knowledge']=='unknown' for f in source._facts.values()))
    for domain in REQUIRED_DOMAINS:
        if domain == 'history' and not missing[domain] and source._coverage_proofs.get(domain, {}).get('status') == 'verified_empty':
            continue
        proof = dict(evidence, domain=domain, required_surfaces=SURFACES[domain], actual_fact_count=counts[domain])
        if missing[domain]:
            source._coverage_proofs[domain] = dict(status='incomplete', missing_fields=sorted(set(missing[domain])), evidence=proof)
        else:
            # A completely enumerated, gated surface may legitimately have no
            # items (no ability, production queue, historical enemy or squad).
            if not counts[domain]:
                proof.update(kind='native_complete_empty_provider_v69', source_census_kind='human_normal_surface_census_v70',
                             complete=True, empty_after_all_normal_access_gates=True)
            source._coverage_proofs[domain] = dict(status='verified' if counts[domain] else 'verified_empty', missing_fields=[], evidence=proof)
    return dict(schema='human_surface_census_v70', inventory_sha256=INVENTORY_SHA256,
        required_surfaces=copy.deepcopy(SURFACES), missing_fields=missing,
        closed_domains=[d for d in REQUIRED_DOMAINS if not missing[d]],
        actor_count=len(actors), unknown_fields=evidence['source_unknown_count'])
