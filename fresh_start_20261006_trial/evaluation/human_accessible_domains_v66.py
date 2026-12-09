"""Typed, source-bound human information projection (unreleased successor).

The source is the already authenticated player view plus bound display facts.
Archive values are never substituted for current UI values.  A binding resolver
must independently authorize every candidate; having a getter is insufficient.
The catalogue is a dynamic-field checklist. Fixed unit body statistics from
the unpacked game enter separately through human_static_mechanics_v66 as
public_static blueprint knowledge. Current modified armour, exact enemy HP
and live cooldowns still require observation rather than a blueprint guess.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
import math
import re
from typing import Callable, Iterable

from .human_accessible_input_v65 import REQUIRED_DOMAINS, SCHEMA, canonical


@dataclass(frozen=True)
class FieldSpec:
    domain: str
    field: str
    precision: str
    unit: str | None
    relations: tuple[str, ...]
    access: tuple[str, ...]
    value_kind: str = 'scalar'
    conditional: str = 'Independently bound ordinary UI or public knowledge only.'


OWN = ('own',)
SEEN = ('own', 'visible_foreign')
ALL = ('own', 'visible_foreign', 'public', 'history')
UI = ('on_screen', 'normal_selection', 'normal_hover', 'normal_menu')
SELECT = ('on_screen', 'normal_selection', 'normal_hover')
STATIC = ('public_static',)


def _spec(domain, fields, precision='display_category', unit=None,
          relations=SEEN, access=SELECT, kind='scalar', conditional=None):
    return [FieldSpec(domain, field, precision, unit, relations, access, kind,
                      conditional or FieldSpec.__dataclass_fields__['conditional'].default)
            for field in fields.split()]


# Numeric body/weapon entries are intentionally conditional. The game's UI
# may only supply a qualitative description, in which case that text is the
# complete accessible fact and these numerical entries are not applicable.
_SPECS = (
    _spec('unit_identity_body', 'blueprint display_name role unit_description body_description',
          'display_text', access=SELECT + STATIC, relations=SEEN + ('public',)) +
    _spec('unit_identity_body', 'is_building is_vehicle is_infantry', kind='bool') +
    _spec('unit_identity_body', 'position.x position.y position.z heading',
          'render_geometry', 'world_coordinate') +
    _spec('unit_identity_body', 'displayed_max_health displayed_armour displayed_speed displayed_size',
          'display_decimal', conditional='Only if the normal player UI exposes this number at this precision.') +
    _spec('unit_health', 'health_fraction', 'display_fraction', 'fraction', kind='fraction') +
    _spec('unit_health', 'displayed_health displayed_max_health', 'display_decimal', 'health',
          conditional='Never recover exact HP by multiplying a bar by a hidden maximum.') +
    _spec('unit_members', 'remaining_models maximum_models', 'display_integer', 'models', kind='nonnegative_int') +
    _spec('unit_equipment', 'weapon_name weapon_description weapon_icon equipment_name equipment_icon',
          'display_text') +
    _spec('unit_equipment', 'displayed_damage displayed_range displayed_accuracy displayed_penetration',
          'display_decimal', conditional='Numeric combat attributes require visible/tooltipped numerical readback.') +
    _spec('unit_equipment', 'weapon_count equipment_count', 'display_integer', kind='nonnegative_int') +
    _spec('unit_veterancy', 'rank', 'display_integer', 'rank', kind='nonnegative_int') +
    _spec('unit_veterancy', 'progress_fraction', 'display_fraction', 'fraction', OWN, SELECT, 'fraction') +
    _spec('unit_veterancy', 'bonus_description', 'display_text') +
    _spec('unit_status', 'suppressed pinned retreating reinforcing moving attacking under_attack camouflaged upgrading in_building in_vehicle idle',
          kind='bool') +
    _spec('unit_status', 'cover_level critical_status temperature_status stance', 'display_category') +
    _spec('unit_status', 'status_description', 'display_text') +
    _spec('unit_orders', 'has_active_command has_destination', relations=OWN, kind='bool') +
    _spec('unit_orders', 'active_command', relations=OWN) +
    _spec('unit_orders', 'destination.x destination.z', 'render_geometry', 'world_coordinate', OWN) +
    _spec('production_reinforcement', 'queue_size queue_index remaining_models maximum_models',
          'display_integer', relations=OWN, access=UI, kind='nonnegative_int') +
    _spec('production_reinforcement', 'queue_blueprint product_blueprint product_name product_description',
          'display_text', relations=OWN, access=UI) +
    _spec('production_reinforcement', 'queue_progress build_progress', 'display_fraction', 'fraction', OWN, UI, 'fraction') +
    _spec('production_reinforcement', 'visible enabled available reinforcing auto_reinforce', relations=OWN, access=UI, kind='bool') +
    _spec('production_reinforcement', 'manpower_cost munition_cost fuel_cost population_cost',
          'display_integer', relations=OWN, access=UI, kind='nonnegative_int') +
    _spec('production_reinforcement', 'displayed_remaining_seconds displayed_total_seconds',
          'display_decimal', 'seconds', OWN, UI) +
    _spec('production_reinforcement', 'requirements_description disabled_reason', 'display_text', relations=OWN, access=UI) +
    _spec('abilities_upgrades', 'ability_blueprint upgrade_blueprint display_name description requirements_description disabled_reason hotkey icon',
          'display_text', relations=OWN, access=UI) +
    _spec('abilities_upgrades', 'visible enabled available active unlocked', relations=OWN, access=UI, kind='bool') +
    _spec('abilities_upgrades', 'manpower_cost munition_cost fuel_cost population_cost command_point_requirement',
          'display_integer', relations=OWN, access=UI, kind='nonnegative_int') +
    _spec('abilities_upgrades', 'cooldown_fraction progress_fraction', 'display_fraction', 'fraction', OWN, UI, 'fraction') +
    _spec('abilities_upgrades', 'displayed_cooldown_seconds displayed_duration_seconds displayed_range',
          'display_decimal', relations=OWN, access=UI) +
    _spec('economy_population', 'manpower munition fuel population_used population_cap game_seconds',
          'display_integer', relations=OWN, access=('on_screen',), kind='nonnegative_int') +
    _spec('economy_population', 'manpower_income munition_income fuel_income', 'display_integer', 'per_minute', OWN, ('on_screen',), 'int') +
    _spec('economy_population', 'upkeep_description income_description', 'display_text', relations=OWN, access=UI) +
    _spec('technology_commander', 'blueprint commander_name commander_description technology_name requirements_description',
          'display_text', relations=OWN, access=UI) +
    _spec('technology_commander', 'command_points', 'display_integer', 'points', OWN, UI, 'nonnegative_int') +
    _spec('technology_commander', 'activation_observed complete unlocked guards_unlocked hm120_unlocked t34_85_unlocked',
          relations=OWN, access=UI, kind='bool') +
    _spec('technology_commander', 'progress', 'display_fraction', 'fraction', OWN, UI, 'fraction') +
    _spec('objectives_supply', 'kind owner_relation team', relations=('public',), access=('on_screen', 'normal_menu', 'public_static')) +
    _spec('objectives_supply', 'position.x position.z', 'render_geometry', 'world_coordinate', ('public',), ('on_screen', 'normal_menu', 'public_static')) +
    _spec('objectives_supply', 'victory_points', 'display_integer', 'points', ('public',), ('on_screen',), 'nonnegative_int') +
    _spec('objectives_supply', 'own_supply_available', relations=('public',), access=('on_screen', 'normal_menu'), kind='bool') +
    _spec('objectives_supply', 'capture_progress', 'display_decimal', 'signed_fraction', ('public',), ('on_screen',), 'signed_fraction') +
    _spec('terrain_cover', 'cover_class terrain_class traversal_class passability water snow ice destructible_state',
          relations=('public', 'visible_foreign', 'own'), access=('on_screen', 'normal_hover', 'public_static')) +
    _spec('terrain_cover', 'position.x position.y position.z height', 'render_geometry', 'world_coordinate',
          ('public', 'visible_foreign', 'own'), ('on_screen', 'normal_hover', 'public_static')) +
    _spec('world_visibility_events', 'visibility fog smoke occlusion event_kind event_description damage_state projectile_effect audio_cue',
          'display_text', relations=SEEN + ('public',), access=('on_screen',)) +
    _spec('world_visibility_events', 'position.x position.y position.z', 'render_geometry', 'world_coordinate',
          SEEN + ('public',), ('on_screen',)) +
    _spec('selection_tooltips', 'selected hovered', relations=SEEN + ('public',), access=UI, kind='bool') +
    _spec('selection_tooltips', 'title description requirements hotkey icon tooltip_text', 'display_text',
          relations=SEEN + ('public',), access=UI) +
    _spec('camera_minimap', 'position.x position.z zoom orientation minimap.x minimap.y camera_bounds.left camera_bounds.top camera_bounds.right camera_bounds.bottom',
          'render_geometry', relations=('public',), access=('on_screen', 'normal_menu')) +
    _spec('camera_minimap', 'marker_type marker_description', 'display_text', relations=('public',), access=('on_screen', 'normal_menu')) +
    _spec('history', 'location_confirmation state_description', 'display_text', relations=('history',), access=('last_seen',))
)
FIELD_SPECS = {(s.domain, s.field): s for s in _SPECS}
assert len(FIELD_SPECS) == len(_SPECS), 'duplicate field contract'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def registry():
    return [asdict(spec) for spec in _SPECS]


def _scalar(value):
    require(value is None or type(value) in (str, bool, int, float), 'scalar value required')
    if type(value) in (int, float):
        require(math.isfinite(value), 'nonfinite UI value')


def validate_candidate(row):
    """Validate a semantic mapping, before any independent permission check."""
    require(set(row) == {'domain', 'subject', 'field', 'value', 'relation', 'source_path'},
            'candidate fields')
    key = row['domain'], row['field']
    require(key in FIELD_SPECS, 'unregistered display field')
    spec = FIELD_SPECS[key]
    require(row['relation'] in spec.relations, 'relation is not permitted for this field')
    require(isinstance(row['subject'], str) and row['subject'], 'subject required')
    require(isinstance(row['source_path'], list) and row['source_path'] and
            all(type(p) in (str, int) for p in row['source_path']), 'source path required')
    value = row['value']
    _scalar(value)
    if value is None:
        return spec
    if spec.precision == 'display_text':
        require(type(value) is str, 'display text must remain text')
    if spec.precision == 'display_integer':
        require(type(value) is int, 'raw fractional value is not a displayed integer')
    if spec.value_kind == 'bool':
        require(type(value) is bool, 'display flag must be boolean')
    if spec.value_kind in ('fraction', 'signed_fraction'):
        require(type(value) in (int, float) and
                (-1 if spec.value_kind == 'signed_fraction' else 0) <= value <= 1,
                'display fraction range')
    if spec.value_kind == 'nonnegative_int':
        require(type(value) is int and value >= 0, 'nonnegative integer required')
    return spec


def _candidate(domain, subject, field, value, relation, path):
    return dict(domain=domain, subject=str(subject), field=field, value=value,
                relation=relation, source_path=path)


def candidates_from_view(view):
    """Produce candidates only; the old view's allowlist grants no new rights.

    Input resource values must already use player_hud_precision_v40 semantics.
    Source paths identify exact retained values. Missing values are not filled
    from archive defaults. All list items are emitted, with no top-k/cap.
    """
    require(view.get('schema') == 'causal_player_view_v23', 'authenticated player-view schema required')
    output = []

    def add(d, s, f, v, r, p):
        row = _candidate(d, s, f, v, r, p)
        validate_candidate(row)
        output.append(row)

    def coords(d, s, f, values, relation, path, axes=('x', 'y', 'z')):
        if values is None:
            return
        require(isinstance(values, list) and len(values) == len(axes), 'position shape')
        for j, axis in enumerate(axes):
            if values[j] is not None:
                add(d, s, f + '.' + axis, values[j], relation, path + [j])

    for root, relation in (('own_ui_status', 'own'), ('visible_ui_status', 'visible_foreign')):
        for i, row in enumerate(view.get(root, [])):
            subject = 'squad:' + str(row['id'])
            path = [root, i]
            mapping = {
                'blueprint': ('unit_identity_body', 'blueprint'),
                'ui_health_fraction': ('unit_health', 'health_fraction'),
                'veterancy_rank': ('unit_veterancy', 'rank'),
                'heading': ('unit_identity_body', 'heading'),
                'cover_level': ('unit_status', 'cover_level'),
                'active_command': ('unit_orders', 'active_command'),
                'has_active_command': ('unit_orders', 'has_active_command'),
                'has_destination': ('unit_orders', 'has_destination'),
            }
            mapping.update({s.field: (s.domain, s.field) for s in _SPECS
                            if s.domain == 'unit_status' and s.value_kind == 'bool'})
            for source, (domain, field) in mapping.items():
                if source in row and relation in FIELD_SPECS[domain, field].relations:
                    add(domain, subject, field, row[source], relation, path + [source])
            coords('unit_identity_body', subject, 'position', row.get('position'), relation, path + ['position'])
            if relation == 'own' and row.get('destination') is not None:
                values = row['destination']
                axes = ('x', 'z') if len(values) == 2 else ('x', 'y', 'z')
                for j, axis in enumerate(axes):
                    if axis != 'y' and values[j] is not None:
                        add('unit_orders', subject, 'destination.' + axis, values[j], relation, path + ['destination', j])
    for i, row in enumerate(view.get('own_squads', [])):
        subject = 'squad:' + str(row['id'])
        if 'member_count' in row:
            add('unit_members', subject, 'remaining_models', row['member_count'], 'own', ['own_squads', i, 'member_count'])
    for i, row in enumerate(view.get('current_entities', [])):
        subject = 'entity:' + str(row['id']); path = ['current_entities', i]
        require(row.get('knowledge') in ('own_current', 'exact_visible_current'), 'current entity visibility scope')
        relation = 'own' if row['knowledge'] == 'own_current' else 'visible_foreign'
        for field in ('blueprint', 'is_building', 'is_vehicle', 'is_infantry'):
            if field in row:
                add('unit_identity_body', subject, field, row[field], relation, path + [field])
        for axis in ('x', 'y', 'z'):
            if row.get(axis) is not None:
                add('unit_identity_body', subject, 'position.' + axis, row[axis], relation, path + [axis])

    hud = view.get('own_hud', {})
    for key in ('manpower', 'munition', 'fuel'):
        if key in hud.get('resources', {}):
            add('economy_population', 'own_hud', key, hud['resources'][key], 'own', ['own_hud', 'resources', key])
        if key in hud.get('income_rates', {}):
            add('economy_population', 'own_hud', key + '_income', hud['income_rates'][key], 'own', ['own_hud', 'income_rates', key])
    for source, field in (('used', 'population_used'), ('cap', 'population_cap')):
        if hud.get('population', {}).get(source) is not None:
            add('economy_population', 'own_hud', field, hud['population'][source], 'own', ['own_hud', 'population', source])
    if 'game_time' in hud:
        add('economy_population', 'own_hud', 'game_seconds', hud['game_time'], 'own', ['own_hud', 'game_time'])
    for i, team in enumerate(hud.get('public_vp', {}).get('teams', [])):
        if team.get('available') is True and team.get('tickets') is not None:
            add('objectives_supply', 'team:' + str(team['team_id']), 'victory_points', team['tickets'], 'public',
                ['own_hud', 'public_vp', 'teams', i, 'tickets'])

    for i, row in enumerate(view.get('public_map_points', [])):
        subject = row['key']; path = ['public_map_points', i]
        add('objectives_supply', subject, 'kind', row['kind'], 'public', path + ['kind'])
        coords('objectives_supply', subject, 'position', row['position'], 'public', path + ['position'], ('x', 'z'))
        for source, field in (('current_team_id', 'team'), ('own_supply_available', 'own_supply_available')):
            if row.get(source) is not None:
                add('objectives_supply', subject, field, row[source], 'public', path + [source])
        if row.get('capture_progress_visible') is True:
            add('objectives_supply', subject, 'capture_progress', row['capture_progress'], 'public', path + ['capture_progress'])

    commander = view.get('own_commander', {})
    for field in ('blueprint', 'command_points', 'activation_observed', 'guards_unlocked', 'hm120_unlocked', 't34_85_unlocked'):
        if field in commander:
            add('technology_commander', 'own_commander', field, commander[field], 'own', ['own_commander', field])
    for i, row in enumerate(view.get('own_technology', {}).get('buildings', [])):
        for source, field in (('blueprint', 'blueprint'), ('progress', 'progress'), ('complete', 'complete')):
            if source in row:
                add('technology_commander', 'entity:' + str(row['id']), field, row[source], 'own', ['own_technology', 'buildings', i, source])
    for i, row in enumerate(view.get('own_production', {}).get('items', [])):
        subject = 'entity:' + str(row['actor_id']); path = ['own_production', 'items', i]
        if row.get('queue_size') is not None:
            add('production_reinforcement', subject, 'queue_size', row['queue_size'], 'own', path + ['queue_size'])
        if row.get('ui_health_fraction') is not None:
            add('unit_health', subject, 'health_fraction', row['ui_health_fraction'], 'own', path + ['ui_health_fraction'])
        for j, item in enumerate(row.get('queue') or []):
            queue_subject = subject + '/queue:' + str(j)
            for source, field in (('index', 'queue_index'), ('blueprint', 'queue_blueprint'), ('progress', 'queue_progress')):
                if source in item:
                    add('production_reinforcement', queue_subject, field, item[source], 'own', path + ['queue', j, source])
    for i, row in enumerate(view.get('public_display_templates', [])):
        if row.get('knowledge') != 'public_static_UI_template':
            continue
        for j, item in enumerate(row.get('display', [])):
            if item.get('localization_resolved') is True and isinstance(item.get('localized_template'), str):
                field = 'display_name' if item.get('field') == 'screen_name' else 'unit_description'
                # Keep each template separately; a blueprint can have several
                # help paragraphs and nested ability descriptions.
                add('unit_identity_body', 'template:' + row['blueprint'] + ':' + str(j), field,
                    item['localized_template'], 'public', ['public_display_templates', i, 'display', j, 'localized_template'])
    return output


def project_candidates(candidates: Iterable[dict], *, episode, observer, decision_time,
                       resolve_evidence: Callable, coverage_census=None):
    """Turn typed candidates into V65 facts using independent source evidence.

    resolve_evidence(candidate, context) returns None or an independently
    verified grant with access, knowledge, observed_at, evidence and value.
    The grant value must equal the actual mapped value; no future value or
    silent precision conversion is permitted. The resolver must perform native
    owner/subject/visibility/UI-reachability checks, not trust producer flags.

    coverage_census contains independently audited required (subject, field)
    keys per domain and evidence.  A census is separately verified through the
    same resolver, and must close the entire accessible-surface inventory.
    """
    require(callable(resolve_evidence), 'independent resolver required')
    require(isinstance(episode, str) and episode and type(observer) is int and observer > 0, 'episode/observer required')
    require(type(decision_time) in (int, float) and math.isfinite(decision_time) and decision_time >= 0, 'decision clock')
    context = dict(episode=episode, observer=observer, decision_time=decision_time)
    facts = []; rejected = []; present = {d: set() for d in REQUIRED_DOMAINS}
    seen = set()
    for raw in candidates:
        row = copy.deepcopy(raw); spec = validate_candidate(row)
        grant = resolve_evidence(copy.deepcopy(row), copy.deepcopy(context))
        if grant is None:
            rejected.append(dict(domain=row['domain'], subject=row['subject'], field=row['field'],
                                 reason='independent_native_UI_evidence_missing', source_path=row['source_path']))
            continue
        require(set(grant) == {'access', 'knowledge', 'observed_at', 'evidence', 'value'}, 'grant contract')
        require(canonical(grant['value']) == canonical(row['value']), 'grant value differs from bound source')
        require(grant['access'] in spec.access, 'unproved field access route')
        require(grant['knowledge'] in ('current', 'public_static', 'unknown'), 'use causal memory for historical facts')
        require((grant['access'] == 'public_static') == (grant['knowledge'] == 'public_static'), 'static/current knowledge mismatch')
        require((grant['value'] is None) == (grant['knowledge'] == 'unknown'), 'unknown value state mismatch')
        at = grant['observed_at']
        require(type(at) in (int, float) and math.isfinite(at) and 0 <= at <= decision_time, 'future evidence')
        if grant['knowledge'] == 'current':
            require(at == decision_time, 'stale dynamic UI fact presented as current')
        require(grant['evidence'] is not None, 'evidence reference required')
        key = row['domain'], row['subject'], row['field']
        require(key not in seen, 'duplicate or conflicting bound fact'); seen.add(key)
        facts.append(dict(domain=row['domain'], subject=row['subject'], field=row['field'], value=row['value'],
                          unit=spec.unit, precision=spec.precision, access=grant['access'], knowledge=grant['knowledge'],
                          observed_at=at, evidence=copy.deepcopy(grant['evidence'])))
        present[row['domain']].add((row['subject'], row['field']))
    coverage = {}
    for domain in REQUIRED_DOMAINS:
        census = (coverage_census or {}).get(domain)
        missing = ['accessible_surface_census_not_verified']
        evidence = None; verified = False
        if census is not None:
            require(set(census) == {'required', 'evidence', 'surface_inventory_closed'}, 'coverage census contract')
            required = {(r['subject'], r['field']) for r in census['required']}
            require(all(set(r) == {'subject', 'field'} for r in census['required']), 'coverage key contract')
            proof = resolve_evidence({'coverage_domain': domain, 'census': copy.deepcopy(census)}, copy.deepcopy(context))
            if proof is True and census['surface_inventory_closed'] is True:
                missing = [s + '/' + f for s, f in sorted(required - present[domain])]
                # Empty domains need an explicit not-applicable proof in a
                # future release contract; V65 forbids empty certification.
                if not required:
                    missing.append('no_applicable_facts_requires_explicit_release_contract')
                verified = not missing; evidence = copy.deepcopy(census['evidence'])
        coverage[domain] = dict(status='verified' if verified else 'incomplete', missing_fields=missing, evidence=evidence)
    snapshot = dict(schema=SCHEMA, **{k: context[k] for k in ('episode', 'observer')}, facts=facts, coverage=coverage)
    report = dict(schema='human_accessible_domain_projection_v66', candidate_count=len(seen) + len(rejected),
                  admitted_count=len(facts), rejected=rejected, coverage=copy.deepcopy(coverage),
                  formal_training_allowed=False, source_values_synthesized=0, truncated_facts=0,
                  snapshot_sha256=hashlib.sha256(canonical(snapshot)).hexdigest())
    return snapshot, report


class CausalFactMemory:
    """Remember admitted observations without resolving hidden current state.

    This preserves the original domain and field, since a last-seen health bar
    remains health information. Absence alone never implies death. A currently
    observed subject invalidates the old observation set atomically, so stale
    weapon/health fields do not masquerade as its current state.
    """
    def __init__(self, episode, observer):
        self.episode = episode; self.observer = observer
        self._time = -1.; self._subjects = {}

    def update(self, snapshot, *, decision_time, currently_observed_subjects):
        require(snapshot.get('episode') == self.episode and snapshot.get('observer') == self.observer, 'memory identity mismatch')
        require(type(decision_time) in (int, float) and math.isfinite(decision_time) and decision_time > self._time, 'memory clock regression')
        current = set(currently_observed_subjects)
        groups = {s: [] for s in current}
        for fact in snapshot['facts']:
            if fact['knowledge'] != 'current':
                continue
            require(fact['observed_at'] == decision_time, 'stale fact entering current memory')
            if fact['subject'] in current:
                groups[fact['subject']].append(copy.deepcopy(fact))
        for subject, facts in groups.items():
            self._subjects[subject] = facts
        self._time = decision_time
        past = []
        for subject, facts in self._subjects.items():
            if subject in current:
                continue
            for fact in facts:
                fact = copy.deepcopy(fact)
                fact['knowledge'] = 'last_seen'; fact['access'] = 'last_seen'
                # Origin evidence is retained; no engine lookup and no false
                # "current_state_available" field enters the network.
                past.append(fact)
        return past


def write_catalogue(path, *, binding_methods=None):
    """Write machine-readable field scope plus static discovery evidence.

    Matches help locate authored bindings; they never authorize runtime reads.
    """
    bindings = {d: [] for d in REQUIRED_DOMAINS}
    keywords = {
        'unit_identity_body': r'body|description|screenName|portrait|unitName',
        'unit_health': r'health|hitpoint', 'unit_members': r'unitCount|squadSize|member|\.size',
        'unit_equipment': r'weapon|equipment|slotItem', 'unit_veterancy': r'veteran|experience|rank',
        'unit_status': r'suppress|pinned|retreat|critical|temperature|cover',
        'unit_orders': r'command|destination|waypoint',
        'production_reinforcement': r'production|reinforc|queue|cost',
        'abilities_upgrades': r'ability|upgrade|cooldown|requirement',
        'economy_population': r'manpower|munition|fuel|population|income',
        'technology_commander': r'commander|techTree|commandPoint',
        'objectives_supply': r'victory|capture|territory|supply',
        'terrain_cover': r'cover|terrain|passab|snow|ice',
        'world_visibility_events': r'visible|fog|smoke|occlusion|event|notification',
        'selection_tooltips': r'select|hover|tooltip', 'camera_minimap': r'minimap|camera',
        'history': r'lastSeen|remember|history',
    }
    if binding_methods is not None:
        with open(binding_methods, encoding='utf8') as stream:
            for line in stream:
                method = json.loads(line)
                text = json.dumps({k: method.get(k) for k in ('labels', 'literal_bindings', 'literal_control_assignments')})
                for domain, pattern in keywords.items():
                    if re.search(pattern, text, re.I):
                        bindings[domain].append({k: method.get(k) for k in
                                                ('container_sha256', 'abc', 'method_index', 'code_sha256', 'labels')})
    result = dict(schema='human_accessible_field_catalogue_v66', fields=registry(),
                  domain_counts={d: sum(s.domain == d for s in _SPECS) for d in REQUIRED_DOMAINS},
                  static_binding_discovery=bindings, static_matches_are_runtime_permission=False,
                  exhaustive_accessible_surface_census=False, formal_training_allowed=False,
                  rules=['normal selection/hover/menu reachable information is in scope',
                         'display precision only; no inferred exact hidden statistics',
                         'unknown is explicit; no nominal archive substitution for current state',
                         'runtime UI subject and access proof precede admission',
                         'coverage requires actual closed surface census, not only this catalogue'])
    from pathlib import Path
    Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    return result
