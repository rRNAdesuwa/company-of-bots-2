"""Native bound UI + authenticated player callback -> actual structured input.

No pixels, internal DTO handles, callback metadata or battle counters enter the
policy. DTO values obey their authored display gates. Static blueprint body
knowledge is explicit and never substituted for a unit's dynamic values.
"""
from __future__ import annotations
from .human_semantic_copy_v80 import clone
import hashlib
from .human_frame_digest_v82 import FrameDigestContext, frame_digest
import math

import numpy as np

from .collection_resources_v84 import validate_binding
from .human_accessible_input_v65 import REQUIRED_DOMAINS, SCHEMA, canonical
from .human_identity_v66 import (WorldScope, bind_selected_ui, bind_singleton_own_roster,
                                provider_items, ui_constructor_matches_kind)
from .player_hud_precision_v40 import stock, income


def require(ok, why):
    if not ok:
        raise ValueError(why)


def _digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _at_filetime(frame):
    require(type(frame.get('filetime')) is int and frame['filetime'] > 0, 'native UI FILETIME missing')
    return (frame['filetime'] - 116444736000000000) / 10000000.


def scope_from_auxiliary(aux, *, episode, observer):
    """Authenticate retained callback bytes without inventing WorldTicks."""
    validate_binding(aux, observer)
    require(aux['resource_callback_token'] == episode, 'callback episode mismatch')
    native = aux['player_information']['domains'].get('player_view_v23', {})
    require(native.get('schema') == 'native_player_view_v23' and
            native.get('observer_player_id') == observer and native.get('game_time') == aux['game_time'],
            'native player-view owner/time mismatch')
    own = {r['id']: tuple(r['entity_ids']) for r in aux['squads']}
    foreign = {r['id']: tuple(r['visible_entity_ids']) for r in aux['visible_squads']}
    buildings = {r['actor_id'] for r in native.get('own_buildings', [])}
    return WorldScope(episode, observer, aux['game_time'], aux['resource_callback_sequence'],
                      frozenset(own), frozenset({x for ids in own.values() for x in ids} | buildings),
                      frozenset(foreign), frozenset(aux['visible_entity_ids']), own, foreign,
                      aux['resource_source']['ack_message_sha256'])


def selection_from_auxiliary(aux, *, episode, observer):
    scope = scope_from_auxiliary(aux, episode=episode, observer=observer)
    native = aux['player_information']['domains'].get('human_ui_selection_v66')
    require(isinstance(native, dict) and native.get('schema') == 'human_ui_selection_v66' and
            native.get('available') is True and native.get('complete') is True, 'normal selection callback unavailable')
    require(native.get('observer_player_id') == observer and native.get('local_ui_player_id') == observer
            and native.get('game_time') == scope.game_time, 'normal selection observer/clock')
    selected = []
    for field, kind in (('selected_squads', 'squad'), ('selected_entities', 'entity')):
        seen = set()
        for item in native[field]:
            runtime_id = item['id']; require(runtime_id not in seen, 'duplicate selected native identity'); seen.add(runtime_id)
            relation = scope.require_current(kind, runtime_id)
            require(item['relation'] == relation, 'selected identity scope mismatch')
            selected.append(dict(kind=kind, runtime_id=runtime_id, relation=relation))
    return scope, selected


# (DTO property, semantic domain, field, precision, guard, child subject)
DTO_RULES = (
    ('displayName', 'unit_identity_body', 'display_name', 'display_text', None, ''),
    ('displayHelpText', 'unit_identity_body', 'unit_description', 'display_text', None, ''),
    ('displayExtraText', 'unit_identity_body', 'body_description', 'display_text', None, ''),
    ('portraitIcon', 'unit_identity_body', 'portrait_icon', 'display_text', None, ''),
    ('symbolIcon', 'unit_identity_body', 'symbol_icon', 'display_text', None, ''),
    ('health', 'unit_health', 'health_fraction', 'display_fraction', 'healthVisible', ''),
    ('teamWeaponHealth', 'unit_health', 'health_fraction', 'display_fraction', 'teamWeaponHealthVisible', '/team_weapon'),
    ('size', 'unit_members', 'remaining_models', 'display_integer', 'positive_size', ''),
    ('rank', 'unit_veterancy', 'rank', 'display_integer', 'rankVisible', ''),
    ('rankProgress', 'unit_veterancy', 'progress_fraction', 'display_fraction', 'own_rankVisible', ''),
    ('coverLevelIcon', 'unit_status', 'cover_icon', 'display_text', None, ''),
    ('weaponIcon', 'unit_equipment', 'weapon_icon', 'display_text', None, ''),
    ('isHidden', 'unit_status', 'camouflaged', 'display_category', None, ''),
    ('isHold', 'unit_status', 'is_hold', 'display_category', None, ''),
    ('isInHold', 'unit_status', 'is_in_hold', 'display_category', None, ''),
    ('squadSlotCount', 'unit_members', 'garrison_squad_capacity', 'display_integer', 'isHold', ''),
    ('state', 'unit_status', 'status_description', 'display_text', None, ''),
    ('retreating', 'unit_status', 'retreating', 'display_category', None, ''),
    ('orderProgress', 'unit_orders', 'progress_fraction', 'display_fraction', 'showOrderProgress', ''),
    ('freezingProgress', 'unit_status', 'freezing_fraction', 'display_fraction', 'showFreezing', ''),
    ('showFreezingCritical', 'unit_status', 'freezing_critical', 'display_category', 'showFreezing', ''),
    ('weaponSetupProgress', 'unit_status', 'weapon_setup_fraction', 'display_fraction', 'showWeaponSetup', ''),
    ('driverHealth', 'unit_health', 'health_fraction', 'display_fraction', 'hasDriver', '/driver'),
    ('driverSize', 'unit_members', 'remaining_models', 'display_integer', 'hasDriver', '/driver'),
    ('driverRank', 'unit_veterancy', 'rank', 'display_integer', 'hasDriver', '/driver'),
    ('driverSymbolIcon', 'unit_identity_body', 'symbol_icon', 'display_text', 'hasDriver', '/driver'),
    ('driverWeaponIcon', 'unit_equipment', 'weapon_icon', 'display_text', 'hasDriver', '/driver'),
    ('inSelection', 'selection_tooltips', 'selected', 'display_category', None, ''),
    ('inSubselection', 'selection_tooltips', 'subselected', 'display_category', None, ''),
    ('hotkeyGroup', 'selection_tooltips', 'hotkey_group', 'display_integer', 'inHotkeyGroup', ''),
)


def gated_dto_values(fields, *, relation):
    """Pure gate evaluator shared by emission and independent verification."""
    output = []; withheld = []
    for prop, domain, field, precision, guard, child in DTO_RULES:
        if prop not in fields:
            continue
        if guard == 'positive_size':
            allowed = type(fields.get('size')) in (int, float) and fields['size'] > 0
        elif guard == 'own_rankVisible':
            allowed = relation == 'own' and fields.get('rankVisible') is True
        else:
            allowed = guard is None or fields.get(guard) is True
        if not allowed:
            withheld.append(dict(property=prop, gate=guard, reason='closed_or_unread_display_gate'))
            continue
        value = fields[prop]
        require(value is None or type(value) in (bool, int, float, str), 'DTO non-scalar')
        if value is None:
            continue
        if precision == 'display_integer':
            require(type(value) in (int, float) and math.isfinite(value) and value == int(value) and value >= 0,
                    'DTO displayed count/rank is not a nonnegative integer')
            value = int(value)
        elif precision == 'display_fraction':
            require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1, 'DTO fraction range')
        elif precision == 'display_text':
            require(type(value) is str, 'DTO display text type')
        output.append(dict(property=prop, domain=domain, field=field, precision=precision,
                           value=value, child=child, gate=guard))
    return output, withheld


class NativeFactSource:
    @classmethod
    def from_bracket(cls, frame, before, after, *, episode, observer, static_catalogue=None, row=None, identity_memory=None):
        """Use two actual callback samples; no reconstructed world-tick IDs."""
        ui_at = _at_filetime(frame)
        require(before['after'] <= ui_at <= after['after'] and before['after'] < after['before'],
                'UI does not lie in stable observer bracket')
        selected_before = selection_from_auxiliary(before['auxiliary'], episode=episode, observer=observer)
        selected_after = selection_from_auxiliary(after['auxiliary'], episode=episode, observer=observer)
        bindings = {}
        if selected_before[1] == selected_after[1] and len(selected_before[1]) == 1:
            for node in frame['nodes']:
                roster = node.get('ui_roster') or {}
                for provider in roster.get('providers', []):
                    if provider.get('route') in ('unitDataProvider', 'selectionDataProvider'):
                        rows = provider_items(provider)
                        if sum(v['fields'].get('inSelection') is True for v in rows.values()) == 1:
                            bindings.update(bind_selected_ui(provider, before=selected_before, after=selected_after,
                                ui_at=ui_at, before_at=before['after'], after_at=after['after']))
        correlation = dict(before=before['after'], after=after['after'], auxiliary=after['auxiliary'],
                           bracket_before=before, bracket_after=after)
        return cls(frame, correlation, episode=episode, observer=observer, identity_bindings=bindings,
                   static_catalogue=static_catalogue, row=row, identity_memory=identity_memory)

    def __init__(self, frame, correlation, *, episode, observer, identity_bindings=None,
                 static_catalogue=None, row=None, identity_memory=None):
        private_frame = clone(frame)
        with FrameDigestContext(private_frame) as context:
            self._initialize_owned_frame(private_frame, correlation, episode=episode, observer=observer,
                identity_bindings=identity_bindings, static_catalogue=static_catalogue, row=row,
                identity_memory=identity_memory, _frame_context=context)

    def _initialize_owned_frame(self, frame, correlation, *, episode, observer, identity_bindings=None,
                 static_catalogue=None, row=None, identity_memory=None, _frame_context):
        self.frame = frame; self.correlation = clone(correlation)
        self.episode = episode; self.observer = observer; self.static_catalogue = static_catalogue
        self._row_sha256 = None if row is None else _digest(row)
        self.ui_at = _at_filetime(frame)
        require(frame.get('schema') in ('native_display_tree_semantic_v67_candidate', 'native_display_tree_semantic_v68_candidate',
                                       'native_display_tree_semantic_v69_candidate', 'native_display_tree_semantic_v70_candidate',
                                       'native_display_tree_semantic_v71_candidate', 'native_display_tree_semantic_v72_candidate',
                                       'native_display_tree_semantic_v73_candidate', 'native_display_tree_semantic_v74_candidate'), 'native DTO schema')
        require(frame.get('binding_cycle_complete') is True and frame.get('normal_binder_called_once') is True
                and frame.get('actual_stage_attached') is True and frame.get('tree_complete') is True,
                'native UI binding/tree incomplete')
        require(correlation['before'] <= self.ui_at <= correlation['after'], 'UI frame outside authenticated callback acquisition bracket')
        self.decision_time = max(self.ui_at, correlation['after'])
        self.scope = scope_from_auxiliary(correlation['auxiliary'], episode=episode, observer=observer)
        self.frame_sha256 = frame_digest(frame, _frame_context); self.correlation_sha256 = _digest(correlation)
        self._facts = {}; self._bindings = {}; self.withheld = []; self.unbound_ui = []; proven_ui = {}
        self._actor_surface_proofs = {}
        self._ui_identity_bindings = {}
        self._static_receipt = None
        self._command_receipt = None; self._menu_bindings = []; self._history_receipt = None
        self._coverage_proofs = {}
        supplied = dict(identity_bindings or {})
        # Feed newly proved singleton identities into the same continuity
        # ledger used for stable selection joins before processing DTO values.
        if identity_memory is not None:
            for node in frame['nodes']:
                roster = node.get('ui_roster') or {}
                if roster.get('constructor') == '[class GlobalUnitControl_UnitGroup]':
                    for provider in roster.get('providers', []):
                        if provider.get('route') == 'unitDataProvider':
                            for ui_id, proof in bind_singleton_own_roster(self.scope, provider).items():
                                supplied.setdefault(ui_id, proof)
            supplied, self._identity_receipt = identity_memory.bind(frame, self.scope, supplied, frame_context=_frame_context)
        else:
            self._identity_receipt = None
        for ni, node in enumerate(frame['nodes']):
            roster = node.get('ui_roster')
            if not roster:
                continue
            require(roster.get('complete') is True, 'incomplete native UI roster')
            if node.get('visible_chain') is not True or node.get('gate_read_complete') is not True:
                continue
            for pi, provider in enumerate(roster.get('providers', [])):
                if provider.get('route') not in ('unitDataProvider', 'selectionDataProvider'):
                    continue
                items = provider_items(provider)
                automatic = (bind_singleton_own_roster(self.scope, provider)
                             if roster.get('constructor') == '[class GlobalUnitControl_UnitGroup]' else {})
                for ui_id, item in items.items():
                    binding = supplied.get(ui_id, automatic.get(ui_id))
                    if binding is None:
                        self.unbound_ui.append(dict(node_path=node['path'], route=provider['route'], ui_identity=ui_id))
                        continue
                    kind, identity = binding['kind'], binding['runtime_id']
                    relation = self.scope.require_current(kind, identity)
                    require(relation == binding['relation'], 'DTO identity relation contradiction')
                    require(binding['basis'] in ('complete_normal_own_roster_singleton', 'stable_native_normal_selection_bracket',
                                                 'continuous_native_ui_identity_v69'), 'unrecognized identity proof')
                    if binding['basis'] == 'stable_native_normal_selection_bracket':
                        require(binding.get('ui_at') == self.ui_at and self.scope.evidence_sha256 in binding['callback_sha256'], 'selection identity proof is for another native frame')
                    if binding['basis'] == 'continuous_native_ui_identity_v69':
                        require(identity_memory is not None and binding['frame_sha256'] == self.frame_sha256
                                and binding['callback_sha256'] == self.scope.evidence_sha256,
                                'identity continuity proof is for another source')
                    proven_ui[ui_id] = clone(binding)
                    subject = kind + ':' + str(identity)
                    self._actor_surface_proofs.setdefault(subject, []).append(dict(constructor=item['constructor'],
                        captured_properties=sorted(item['fields']), frame_sha256=self.frame_sha256,
                        observed_at=self.ui_at, native_sequence=frame['sequence'], identity=clone(binding),
                        source_path=['nodes', ni, 'ui_roster', 'providers', pi, 'items', item['provider_index']]))
                    values, withheld = gated_dto_values(item['fields'], relation=relation)
                    self.withheld.extend(dict(subject=subject, **r) for r in withheld)
                    for hidden in withheld:
                        rule = next(r for r in DTO_RULES if r[0] == hidden['property'])
                        semantic_field = (rule[5].lstrip('/') + '.' if rule[5] else '') + rule[2]
                        self._insert(dict(domain=rule[1], subject=subject, field=semantic_field, value=None, unit=None,
                            precision=rule[3], access='normal_selection', knowledge='unknown', observed_at=self.ui_at,
                            evidence=dict(kind='native_ui_closed_display_gate_v70', frame_sha256=self.frame_sha256,
                                source_path=['nodes', ni, 'ui_roster', 'providers', pi, 'items', item['provider_index']],
                                property=hidden['property'], gate=hidden['gate'], reason=hidden['reason'], identity=clone(binding))))
                    for value in values:
                        proof = dict(kind='native_ui_dto_v68', frame_sha256=self.frame_sha256, node_index=ni,
                                     provider_index=pi, item_index=item['provider_index'], property=value['property'],
                                     identity=clone(binding), gate=value['gate'])
                        access = 'normal_hover' if value['property'] in ('displayHelpText', 'displayExtraText') else 'normal_selection'
                        semantic_field = (value['child'].lstrip('/') + '.' if value['child'] else '') + value['field']
                        self._add(value['domain'], subject, semantic_field, value['value'],
                                  value['precision'], access, self.ui_at, proof)
        self._collect_callback(row)
        self._ui_identity_bindings = clone(proven_ui)
        self._map_identity_receipt = None
        self._map_unit_receipt = None
        self._world_unit_receipt = None
        if frame['schema'] not in ('native_display_tree_semantic_v67_candidate', 'native_display_tree_semantic_v68_candidate'):
            self._map_identity_receipt = dict(world_identity_joined=False,
                reason='MapItem_getItem_temporary_wrapper_addresses_can_be_reused')
            from .human_map_units_v71 import collect_map_unit_facts
            map_facts, self._map_unit_receipt = collect_map_unit_facts(frame, observed_at=self.ui_at,
                episode=episode, observer=observer, scope=self.scope, frame_context=_frame_context)
            for fact in map_facts:
                # getItem may return a temporary wrapper whose address is
                # reused even inside one native frame. Each displayed map
                # record is an independent UI subject, never a guessed actor.
                self._insert(fact)
        if any(node.get('ui_world_selectable') for node in frame.get('nodes', [])):
            from .human_world_units_v74 import collect_world_unit_facts
            world_facts, self._world_unit_receipt = collect_world_unit_facts(frame, observed_at=self.ui_at,
                episode=episode, observer=observer, scope=self.scope, frame_context=_frame_context)
            for fact in world_facts:
                self._insert(fact)
        if frame['schema'] != 'native_display_tree_semantic_v67_candidate':
            from .human_command_facts_v69 import collect_command_facts
            command_facts, self._command_receipt = collect_command_facts(frame, observed_at=self.ui_at,
                episode=episode, observer=observer, scope=self.scope, frame_context=_frame_context)
            for fact in command_facts:
                self._insert(fact)
            selected = {(v['kind'], v['runtime_id']) for v in supplied.values()
                        if v.get('basis') == 'stable_native_normal_selection_bracket'}
            if len(selected) == 1:
                kind, identity = next(iter(selected)); actor_subject = kind + ':' + str(identity)
                for menu in self._command_receipt['selection_menus']:
                    self._menu_bindings.append(dict(actor_subject=actor_subject, actor_kind=kind, actor_id=identity,
                        node=menu['node'], route=menu['route'], basis='stable_native_normal_selection_bracket'))
        # Authored public terrain is learned map knowledge. These typed facts
        # describe the geometry; terrain_tokens carries every actual cell.
        from .player_terrain_v23 import load, BINDING_SHA, ASSET_SHA
        terrain_identity, _ = load()
        for field, value in (('map_name', terrain_identity['map']),
                             ('current_dynamic_terrain_known', False),
                             *[('extent.' + axis, value) for axis, value in zip(
                                 ('min_x', 'max_x', 'min_z', 'max_z'), terrain_identity['extent'])]):
            self._insert(dict(domain='terrain_cover', subject='public_map', field=field, value=value, unit=None,
                precision='display_text' if isinstance(value, str) else ('display_category' if type(value) is bool else 'render_geometry'),
                access='public_static', knowledge='public_static', observed_at=self.decision_time,
                evidence=dict(kind='authored_public_terrain_v70', binding_sha256=BINDING_SHA, asset_sha256=ASSET_SHA)))
        if static_catalogue is not None:
            self.attach_static_catalogue(static_catalogue)

    def attach_static_catalogue(self, catalogue):
        """Public body knowledge includes producible types before first spawn."""
        self.static_catalogue = catalogue
        blueprints = {v['value'] for v in self._facts.values()
                      if v['domain'] == 'unit_identity_body' and v['field'] == 'blueprint' and isinstance(v['value'], str)}
        production = self.correlation['auxiliary']['player_information']['domains'].get('own_production') or {}
        # Only the public type name is used. This does not import native hidden
        # legality, resource costs or queue internals into policy observations.
        public_options = {c['blueprint'] for c in production.get('candidates', [])
                          if c.get('actor_id') in self.scope.own_entities and isinstance(c.get('blueprint'), str)}
        blueprints.update(public_options)
        static, self._static_receipt = catalogue.facts_for(sorted(blueprints), observed_at=self.decision_time)
        self._static_receipt['own_production_public_type_knowledge'] = sorted(public_options)
        for fact in static:
            self._insert(fact)

    def _insert(self, fact):
        key = fact['domain'], fact['subject'], fact['field'], fact['knowledge']
        prior = self._facts.get(key)
        if prior is not None:
            if (prior['evidence'].get('kind') == 'native_ui_dto_v68' and
                    fact['evidence'].get('kind') == 'authenticated_player_callback_v68' and
                    fact['domain'] in ('unit_health', 'unit_members')):
                # The new bound display route is authoritative for duplicated
                # health/count values. Own command/status observations retain
                # normal chronological precedence: V73's portrait retreating
                # flag stays false while the actual own retreat order is true.
                return
            # A UI and controlled-player callback may sample a changing value
            # at slightly different times; retain the later real observation.
            if prior['observed_at'] > fact['observed_at']:
                return
            if prior['observed_at'] == fact['observed_at']:
                require(prior['value'] == fact['value'], 'conflicting source values at the same observation time')
                if prior['evidence'] != fact['evidence']:
                    fact = clone(fact)
                    fact['evidence']['corroborating_sources'] = [clone(prior['evidence'])]
        self._facts[key] = fact

    def static_blueprint_bindings(self):
        """Exact aliases to included public identity facts; no unseen actors."""
        if self.static_catalogue is None:
            return {}
        included = {f['value']: f for f in self._facts.values()
                    if f['knowledge'] == 'public_static' and f['field'] == 'base.blueprint_identity'}
        result = {}
        for fact in self._facts.values():
            if fact['domain'] != 'unit_identity_body' or fact['field'] != 'blueprint' or not isinstance(fact['value'], str):
                continue
            resolved = self.static_catalogue.resolve(fact['value'])
            if resolved in included:
                identity = included[resolved]
                result[fact['subject']] = dict(blueprint_subject=identity['subject'], canonical_blueprint=resolved,
                    actor_fact_sha256=_digest(fact), public_identity_fact_sha256=_digest(identity),
                    source_field='blueprint', public_identity_field='base.blueprint_identity')
        return result

    def production_blueprint_bindings(self):
        """Action metadata to public body facts, never production legality."""
        if self.static_catalogue is None:
            return {}
        included = {f['value']: f for f in self._facts.values()
                    if f['knowledge'] == 'public_static' and f['field'] == 'base.blueprint_identity'}
        production = self.correlation['auxiliary']['player_information']['domains'].get('own_production') or {}
        result = {}
        for index, item in enumerate(production.get('candidates', [])):
            if item.get('actor_id') not in self.scope.own_entities or not isinstance(item.get('blueprint'), str):
                continue
            resolved = self.static_catalogue.resolve(item['blueprint'])
            symbol = item.get('symbol')
            if resolved not in included or not isinstance(symbol, str) or not symbol:
                continue
            identity = included[resolved]
            binding = dict(canonical_blueprint=resolved, blueprint_subject=identity['subject'],
                public_identity_fact_sha256=_digest(identity), callback_sha256=self.scope.evidence_sha256,
                source_path=['player_information', 'domains', 'own_production', 'candidates', index, 'blueprint'],
                observed_blueprint=item['blueprint'], actor_subject='entity:' + str(item['actor_id']),
                symbol_is_action_metadata_only=True, current_legality_inferred=False)
            require(symbol not in result or result[symbol]['canonical_blueprint'] == resolved,
                    'production action symbol has conflicting public blueprints')
            result[symbol] = binding
        return result

    def _add(self, domain, subject, field, value, precision, access, at, evidence, unit=None):
        self._insert(dict(domain=domain, subject=subject, field=field, value=value, unit=unit,
                          precision=precision, access=access, knowledge='current', observed_at=at, evidence=evidence))

    def _collect_callback(self, row):
        aux = self.correlation['auxiliary']; domains = aux['player_information']['domains']
        native = domains['player_view_v23']; at = self.correlation['after']
        entities_by_subject = {}
        if row is not None:
            require(row.get('own_auxiliary') == aux, 'world row and callback differ')
            for index, entity in enumerate(row.get('entities', [])):
                subject = 'entity:' + str(entity['id'])
                require(subject not in entities_by_subject, 'duplicate entity in callback-bound world row')
                entities_by_subject[subject] = (index, entity)
        def emit(domain, subject, field, value, precision, path, unit=None):
            extra = {'observer_row_sha256': self._row_sha256} if path[0] == 'world_entities' else {}
            if field == 'blueprint' and subject in entities_by_subject:
                index, entity = entities_by_subject[subject]
                canonical_path = entity['blueprint']
                normalized = value.replace('\\', '/').lower()
                target = canonical_path.replace('\\', '/').lower()
                # SCAR's Entity_GetBlueprintName returns a short symbol while
                # the same authenticated world row carries the full path.
                # Only a bare alias may expand; two qualified paths must agree.
                require(normalized == target or ('/' not in normalized and normalized == target.rsplit('/', 1)[-1]),
                        'blueprint alias disagrees with same-actor authenticated world row')
                if value != canonical_path:
                    extra['blueprint_normalization'] = dict(raw_value=value, canonical_value=canonical_path,
                        rule='same_actor_short_symbol_to_authenticated_full_path',
                        observer_row_sha256=self._row_sha256, source_path=['world_entities', index, 'blueprint'])
                value = canonical_path
            self._add(domain, subject, field, value, precision, 'normal_selection', at,
                      dict(kind='authenticated_player_callback_v68', correlation_sha256=self.correlation_sha256,
                           callback_sha256=self.scope.evidence_sha256, source_path=path, **extra), unit)
        for key in ('manpower', 'munition', 'fuel'):
            emit('economy_population', 'own_hud', key, stock(aux['resources'][key]), 'display_integer', ['resources', key])
            emit('economy_population', 'own_hud', key + '_income', income(aux['resource_income_rates'][key]),
                 'display_integer', ['resource_income_rates', key], 'per_minute')
        for key in ('used', 'cap'):
            value = aux['resource_population'].get(key)
            if value is not None:
                emit('economy_population', 'own_hud', 'population_' + key, math.trunc(value),
                     'display_integer', ['resource_population', key])
        emit('economy_population', 'own_hud', 'game_seconds', math.floor(aux['game_time']), 'display_integer', ['game_time'])
        status_by_id = {r['id']: (i, r) for i, r in enumerate(native['own_squads'])}
        held_entities = {}
        for i, squad in enumerate(aux['squads']):
            sid = squad['id']; subject = 'squad:' + str(sid); position = squad['position']
            self.scope.require_current('squad', sid)
            emit('world_visibility_events', subject, 'knowledge_scope', 'own_roster_known', 'display_category', ['squads', i, 'id'])
            native_index, status = status_by_id[sid]
            path = ['player_information', 'domains', 'player_view_v23', 'own_squads', native_index]
            held = status.get('in_building') is True or status.get('in_vehicle') is True
            if held:
                from .player_display_v23 import world_entity
                holder = status.get('holder')
                require(isinstance(holder, dict) and world_entity(holder), 'own holder geometry unavailable')
                require((holder.get('kind') == 'building' and status.get('in_building') is True) or
                        (holder.get('kind') == 'vehicle' and status.get('in_vehicle') is True), 'own holder kind mismatch')
                hp = holder.get('position')
                require(isinstance(hp, list) and len(hp) == 2 and all(type(x) in (int, float) and math.isfinite(x) for x in hp), 'own holder position malformed')
                position = [hp[0], None, hp[1]]
                for eid in squad['entity_ids']:
                    held_entities[eid] = (hp, path + ['holder', 'position'])
            emit('unit_members', subject, 'remaining_models', len(squad['entity_ids']), 'display_integer', ['squads', i, 'entity_ids'])
            for j, axis in ((0, 'x'), (2, 'z')):
                position_path = path + ['holder', 'position', j // 2] if held else ['squads', i, 'position', j]
                emit('unit_identity_body', subject, 'position.' + axis, position[j], 'render_geometry', position_path)
            if held:
                emit('unit_identity_body', subject, 'position_knowledge', 'known_own_holder_not_individual_pose', 'display_category', path + ['holder'])
            if type(squad.get('has_destination')) is bool:
                emit('unit_orders', subject, 'has_destination', squad['has_destination'], 'display_category', ['squads', i, 'has_destination'])
            if squad.get('has_destination') is True and isinstance(squad.get('destination'), list):
                destination = squad['destination']
                for j, axis in ((0, 'x'), (len(destination) - 1, 'z')):
                    emit('unit_orders', subject, 'destination.' + axis, destination[j], 'render_geometry', ['squads', i, 'destination', j])
            emit('unit_identity_body', subject, 'blueprint', status['blueprint'], 'display_text', path + ['blueprint'])
            # Existing authenticated own-status semantic route. Raw slot_items
            # are deliberately omitted: this route never proved their UI gate.
            for source, domain, field, precision in (
                ('ui_health_fraction', 'unit_health', 'health_fraction', 'display_fraction'),
                ('veterancy_rank', 'unit_veterancy', 'rank', 'display_integer'),
                ('cover_level', 'unit_status', 'cover_level', 'display_category')):
                if source in status:
                    emit(domain, subject, field, status[source], precision, path + [source])
            for source in ('suppressed', 'pinned', 'retreating', 'reinforcing', 'moving', 'attacking',
                           'under_attack', 'camouflaged', 'upgrading', 'in_building', 'in_vehicle', 'idle'):
                if type(status.get(source)) is bool:
                    emit('unit_status', subject, source, status[source], 'display_category', path + [source])
            if isinstance(status.get('heading'), dict):
                for axis in ('x', 'z'):
                    if axis in status['heading']:
                        emit('unit_identity_body', subject, 'heading.' + axis, status['heading'][axis], 'render_geometry', path + ['heading', axis])
            self._bindings[subject] = dict(subject=subject, kind='squad', runtime_id=sid, known_relation='own',
                position=[position[0], position[2]], blueprint=status['blueprint'],
                position_fact_keys=[['unit_identity_body', subject, 'position.x'], ['unit_identity_body', subject, 'position.z']])
        for i, status in enumerate(native.get('visible_foreign_squads', [])):
            sid = status['id']; subject = 'squad:' + str(sid)
            require(self.scope.require_current('squad', sid) == 'visible_foreign', 'foreign squad not currently visible')
            path = ['player_information', 'domains', 'player_view_v23', 'visible_foreign_squads', i]
            emit('unit_identity_body', subject, 'blueprint', status['blueprint'], 'display_text', path + ['blueprint'])
            emit('world_visibility_events', subject, 'knowledge_scope', 'currently_visible_foreign', 'display_category', path + ['id'])
            if status.get('ui_health_fraction') is not None:
                emit('unit_health', subject, 'health_fraction', status['ui_health_fraction'], 'display_fraction', path + ['ui_health_fraction'])
        for i, point in enumerate(native.get('public_points', [])):
            require(point.get('current_ownership_available') is True and point.get('ownership_visibility') == 'public_multiplayer_territory', 'public point ownership proof')
            subject = point['key']; path = ['player_information', 'domains', 'player_view_v23', 'public_points', i]
            emit('objectives_supply', subject, 'kind', point['kind'], 'display_category', path + ['kind'])
            for j, axis in enumerate(('x', 'z')):
                emit('objectives_supply', subject, 'position.' + axis, point['position'][j], 'render_geometry', path + ['position', j])
            owner = point.get('current_owner_id')
            relation = 'neutral' if owner is None else ('own' if owner == self.observer else 'foreign')
            emit('objectives_supply', subject, 'owner_relation', relation, 'display_category', path + ['current_owner_id'])
            if type(point.get('own_supply_available')) is bool:
                emit('objectives_supply', subject, 'own_supply_available', point['own_supply_available'], 'display_category', path + ['own_supply_available'])
            if point.get('capture_progress_visible') is True:
                emit('objectives_supply', subject, 'capture_progress', point['capture_progress'], 'display_decimal', path + ['capture_progress'])
            self._bindings[subject] = dict(subject=subject, kind='point', runtime_id=point['runtime_entity_id'], known_relation='public_point',
                position=list(point['position']), blueprint=None, position_fact_keys=[['objectives_supply', subject, 'position.x'], ['objectives_supply', subject, 'position.z']])
        vp = domains.get('public_vp', {})
        for i, team in enumerate(vp.get('teams', [])):
            if team.get('available') is True:
                relation = 'own_team' if team['team_id'] == vp.get('own_team_id') else 'opposing_team'
                emit('objectives_supply', 'public_vp:' + relation, 'victory_points', team['tickets'], 'display_integer',
                     ['player_information', 'domains', 'public_vp', 'teams', i, 'tickets'])
        commander = domains.get('own_production', {}).get('commander') or {}
        for field in ('command_points', 'activation_observed', 'guards_unlocked', 'hm120_unlocked', 't34_85_unlocked'):
            if field not in commander:
                continue
            value = math.trunc(commander[field]) if field == 'command_points' else commander[field]
            emit('technology_commander', 'own_commander', field, value,
                 'display_integer' if field == 'command_points' else 'display_category',
                 ['player_information', 'domains', 'own_production', 'commander', field])
        from .player_display_v23 import selectable_entity
        public_objective_ids = {p['runtime_entity_id'] for p in native.get('public_points', [])}
        for i, building in enumerate(native.get('own_buildings', [])):
            if not selectable_entity(building):
                continue
            subject = 'entity:' + str(building['actor_id'])
            path = ['player_information', 'domains', 'player_view_v23', 'own_buildings', i]
            emit('unit_identity_body', subject, 'blueprint', building['blueprint'], 'display_text', path + ['blueprint'])
            if type(building.get('holding_any')) is bool:
                emit('unit_status', subject, 'garrison_nonempty', building['holding_any'], 'display_category', path + ['holding_any'])
            if building.get('queue_size') is not None:
                emit('production_reinforcement', subject, 'queue_size', building['queue_size'], 'display_integer', path + ['queue_size'])
            if building['actor_id'] in public_objective_ids:
                # A generic Entity health accessor also returns zero for a
                # StrategicPoint whose normal healthVisible gate is closed.
                # Public territory identity does not make that payload a bar.
                # A real bound DTO with an open gate, if present, is retained.
                if ('unit_health', subject, 'health_fraction', 'current') not in self._facts:
                    self._insert(dict(domain='unit_health', subject=subject, field='health_fraction',
                        value=None, unit=None, precision='display_fraction', access='normal_selection',
                        knowledge='unknown', observed_at=at, evidence=dict(kind='public_objective_health_gate_v77',
                            callback_sha256=self.scope.evidence_sha256, source_path=path,
                            reason='generic_objective_health_accessor_is_not_a_displayed_health_bar')))
            elif building.get('ui_health_fraction') is not None:
                emit('unit_health', subject, 'health_fraction', building['ui_health_fraction'], 'display_fraction', path + ['ui_health_fraction'])
            for j, item in enumerate(building.get('queue') or []):
                queue_subject = subject + '/queue:' + str(j)
                for source, field, precision in (('blueprint', 'queue_blueprint', 'display_text'),
                                                 ('index', 'queue_index', 'display_integer'),
                                                 ('progress', 'queue_progress', 'display_fraction')):
                    if source in item:
                        emit('production_reinforcement', queue_subject, field, item[source], precision, path + ['queue', j, source])
        if row is not None:
            require(row.get('own_auxiliary') == aux, 'world row and callback differ')
            from .player_display_v23 import world_entity
            for i, entity in enumerate(row.get('entities', [])):
                identity = entity['id']; relation = self.scope.relation('entity', identity)
                if relation == 'unknown' or not world_entity(entity):
                    continue
                subject = 'entity:' + str(identity)
                emit('world_visibility_events', subject, 'knowledge_scope',
                     'own_roster_known' if relation == 'own' else 'currently_visible_foreign',
                     'display_category', ['world_entities', i, 'id'])
                position = [entity['x'], entity['z']]
                for j, axis in enumerate(('x', 'z')):
                    source_path = ['world_entities', i, axis]
                    if identity in held_entities:
                        position, holder_path = held_entities[identity]
                        source_path = holder_path + [j]
                    emit('unit_identity_body', subject, 'position.' + axis, position[j], 'render_geometry', source_path)
                if identity in held_entities:
                    emit('unit_identity_body', subject, 'position_knowledge', 'known_own_holder_not_individual_pose', 'display_category', held_entities[identity][1])
                emit('unit_identity_body', subject, 'blueprint', entity['blueprint'], 'display_text', ['world_entities', i, 'blueprint'])
                if selectable_entity(entity):
                    self._bindings[subject] = dict(subject=subject, kind='entity', runtime_id=identity, known_relation=relation,
                        position=list(position), blueprint=entity['blueprint'], position_fact_keys=[['unit_identity_body', subject, 'position.x'], ['unit_identity_body', subject, 'position.z']])

    def snapshot(self):
        facts = list(clone(self._facts).values())
        coverage = {d: dict(status='incomplete', missing_fields=['complete_accessible_surface_census_pending'], evidence=None)
                    for d in REQUIRED_DOMAINS}
        coverage.update(clone(self._coverage_proofs))
        snapshot = dict(schema=SCHEMA, episode=self.episode, observer=self.observer, facts=facts, coverage=coverage)
        receipt = dict(schema='native_human_fact_receipt_v68', decision_time=self.decision_time,
                       ui_observed_at=self.ui_at, callback_completed_at=self.correlation['after'],
                       clock_units='unix_seconds', native_sequence=self.frame['sequence'], pid=self.frame['pid'],
                       frame_sha256=self.frame_sha256, callback_sha256=self.scope.evidence_sha256,
                       fact_count=len(facts), domain_counts={d: sum(f['domain'] == d for f in facts) for d in REQUIRED_DOMAINS},
                       withheld_fields=clone(self.withheld), unbound_ui=clone(self.unbound_ui),
                       static_mechanics=clone(self._static_receipt), formal_training_allowed=False,
                       command_map=clone(self._command_receipt), menu_bindings=clone(self._menu_bindings),
                       history=clone(self._history_receipt),
                       identity_continuity=clone(self._identity_receipt),
                       map_identity=clone(self._map_identity_receipt),
                       map_units=clone(self._map_unit_receipt),
                       world_units=clone(self._world_unit_receipt),
                       collector=clone(getattr(self, 'collector_receipt', None)),
                       terrain_tokens_must_be_merged=True, source_values_synthesized=0)
        return snapshot, receipt

    def verify_evidence(self, fact, snapshot):
        if snapshot.get('episode') != self.episode or snapshot.get('observer') != self.observer:
            return False
        if 'coverage_domain' in fact:
            domain = fact['coverage_domain']; proof = self._coverage_proofs.get(domain)
            return proof is not None and canonical(fact) == canonical(dict(coverage_domain=domain, **proof))
        key = fact.get('domain'), fact.get('subject'), fact.get('field'), fact.get('knowledge')
        expected = self._facts.get(key)
        if expected is None or canonical(expected) != canonical(fact):
            return False
        if fact['knowledge'] == 'public_static':
            if fact['evidence'].get('kind') == 'authored_public_terrain_v70':
                from .player_terrain_v23 import load, BINDING_SHA, ASSET_SHA
                load()
                return fact['evidence']['binding_sha256'] == BINDING_SHA and fact['evidence']['asset_sha256'] == ASSET_SHA
            return self.static_catalogue is not None and self.static_catalogue.verify_fact(fact)
        return True

    def resolve_evidence(self, candidate, context):
        """Adapter for domains_v66 project_candidates on existing field names."""
        if context.get('episode') != self.episode or context.get('observer') != self.observer:
            return None
        for fact in self._facts.values():
            if all(candidate.get(k) == fact[k] for k in ('domain', 'subject', 'field', 'value')):
                return {k: clone(fact[k]) for k in ('access', 'knowledge', 'observed_at', 'evidence', 'value')}
        return None

    def candidate_bindings(self):
        return list(clone(self._bindings).values())

    def menu_bindings(self):
        return clone(self._menu_bindings)

    def ui_identity_bindings(self):
        """Opaque references for normal UI inspection, never policy features."""
        return clone(self._ui_identity_bindings)

    def terrain_tokens(self):
        """All authored height and region cells; metadata alone is insufficient."""
        from .player_terrain_v23 import load
        identity, encoded = load()
        features = []; blueprints = []; ranges = []; start = 0; receipts = {}
        for name, (data, receipt) in encoded.items():
            require(receipt['dropped_source_samples'] == 0, 'authored terrain was truncated')
            f = data['features']; b = data['blueprints']; features.append(f); blueprints.append(b)
            ranges.append([start, start + len(f)]); start += len(f); receipts[name] = clone(receipt)
        return dict(features=np.concatenate(features), blueprints=np.concatenate(blueprints),
                    object_ranges=np.asarray(ranges, dtype=np.int64)), dict(identity=identity, sources=receipts,
                    token_count=start, dropped_source_samples=0, cache_stage='before_trainable_SE')

    def merge_terrain(self, compiled):
        """Return a new prepared-domain mapping including every terrain token."""
        terrain, receipt = self.terrain_tokens(); result = dict(compiled); old = result['terrain_cover']
        offset = len(old['features'])
        result['terrain_cover'] = dict(features=np.concatenate((old['features'], terrain['features'])),
            blueprints=np.concatenate((old['blueprints'], terrain['blueprints'])),
            object_ranges=np.concatenate((old['object_ranges'], terrain['object_ranges'] + offset)))
        return result, receipt


class NativeFactMemory:
    """Episode-local last observations, without any hidden current lookup.

    Feed sources in decision order before snapshot()/admit(). Previously seen
    enemy facts retain their original time; absence never becomes death.
    """
    def __init__(self, *, episode, observer):
        self.episode = episode; self.observer = observer; self._last_time = -1.
        self._subjects = {}; self._historical_templates = {}; self._last_sequence = 0
        self._source_count = 0; self._source_chain = None; self._closed_from_start = None

    def apply(self, source):
        require(source.episode == self.episode and source.observer == self.observer, 'memory episode/owner mismatch')
        require(source.decision_time >= self._last_time and source.frame['sequence'] > self._last_sequence,
                'memory decision clock/frame regression')
        if self._closed_from_start is None:
            self._closed_from_start = source.frame['sequence'] == 1
        latest_source = dict(native_sequence=source.frame['sequence'], frame_sha256=source.frame_sha256,
                             callback_sha256=source.scope.evidence_sha256, decision_time=source.decision_time)
        self._source_chain = _digest(dict(previous=self._source_chain, source=latest_source)); self._source_count += 1
        self._last_time = source.decision_time
        self._last_sequence = source.frame['sequence']
        current = {}
        for fact in source._facts.values():
            if fact['knowledge'] != 'current':
                continue
            root_subject = fact['subject'].split('/')[0]
            if ':' not in root_subject:
                continue
            kind, identity = root_subject.split(':', 1)
            if kind not in ('entity', 'squad') or not identity.isdigit():
                continue
            if source.scope.relation(kind, int(identity)) == 'visible_foreign':
                current.setdefault(root_subject, []).append(clone(fact))
        for subject, facts in current.items():
            self._subjects[subject] = facts
            self._historical_templates.pop(subject, None)
        count = 0
        for subject, facts in self._subjects.items():
            kind, identity = subject.split(':', 1)
            if source.scope.relation(kind, int(identity)) != 'unknown':
                continue
            templates = self._historical_templates.get(subject)
            if templates is None:
                templates = []
                for prior in facts:
                    historical = clone(prior)
                    historical['knowledge'] = 'last_seen'; historical['access'] = 'last_seen'
                    historical['evidence'] = dict(kind='causal_native_fact_memory_v68',
                        episode=self.episode, observer=self.observer, origin_fact=clone(prior),
                        origin_fact_sha256=_digest(prior))
                    templates.append(historical)
                self._historical_templates[subject] = templates
            for historical in templates:
                source._insert(clone(historical)); count += 1
        receipt = dict(last_seen_facts=count, current_foreign_subjects=len(current),
                       hidden_current_lookups=0, disappearance_means_death=False,
                       observed_sources=self._source_count, closed_from_native_sequence_one=self._closed_from_start)
        if self._closed_from_start and not self._subjects:
            proof = dict(kind='episode_history_empty_v69', episode=self.episode, observer=self.observer,
                         observed_sources=self._source_count, sources_sha256=self._source_chain,
                         first_native_sequence=1, previously_observed_foreign_subjects=0,
                         latest_source=clone(latest_source))
            source._coverage_proofs['history'] = dict(status='verified_empty', missing_fields=[], evidence=proof)
            receipt['empty_proof'] = proof
        source._history_receipt = receipt
        return receipt


class NativeIdentityMemory:
    """Retain proven joins only while a complete UI provider keeps the handle.

    No matching by portrait, HP, unit count, roster order or position. A handle
    that disappears is forgotten, so pointer reuse requires a new proof.
    """
    def __init__(self, *, episode, observer):
        self.episode = episode; self.observer = observer; self._pid = None
        self._sequence = -1; self._active = {}; self._chain_sha = None; self._chain_count = 0

    def bind(self, frame, scope, fresh_bindings, *, frame_context=None):
        require(scope.episode == self.episode and scope.observer == self.observer, 'identity memory episode/owner')
        require(frame.get('tree_complete') is True, 'incomplete tree cannot prove handle continuity')
        require(type(frame.get('sequence')) is int and frame['sequence'] > self._sequence, 'identity memory frame replay')
        require(self._pid is None or frame['pid'] == self._pid, 'identity memory native lifetime changed')
        old_count = len(self._active)
        gap = self._sequence >= 0 and frame['sequence'] != self._sequence + 1
        active = {} if gap else self._active
        chain_sha = None if gap else self._chain_sha
        chain_count = 0 if gap else self._chain_count
        current = {}
        for node in frame['nodes']:
            roster = node.get('ui_roster')
            if not roster:
                continue
            require(roster.get('complete') is True, 'incomplete roster cannot prove handle continuity')
            for provider in roster.get('providers', []):
                if provider.get('route') not in ('unitDataProvider', 'selectionDataProvider'):
                    continue
                for ui_id, item in provider_items(provider).items():
                    if ui_id in current:
                        require(current[ui_id]['constructor'] == item['constructor'], 'UI identity constructor conflict')
                    current[ui_id] = item
        frame_sha = frame_digest(frame, frame_context)
        chain_sha = _digest(dict(previous=chain_sha, source=dict(sequence=frame['sequence'], frame_sha256=frame_sha,
                                callback_sha256=scope.evidence_sha256, ui_identities=sorted(current))))
        chain_count += 1
        new = {}; retained = 0
        for ui_id, item in current.items():
            proof = fresh_bindings.get(ui_id)
            if proof is not None:
                require(proof['basis'] in ('complete_normal_own_roster_singleton', 'stable_native_normal_selection_bracket'), 'fresh identity basis')
                relation = scope.require_current(proof['kind'], proof['runtime_id'])
                require(relation == proof['relation'], 'fresh identity scope mismatch')
                require(ui_constructor_matches_kind(item['constructor'], proof['kind']), 'fresh identity constructor mismatch')
                if proof['basis'] == 'stable_native_normal_selection_bracket':
                    require(proof.get('ui_at') == _at_filetime(frame) and
                            scope.evidence_sha256 in proof.get('callback_sha256', []), 'fresh identity frame/callback mismatch')
                else:
                    require(proof.get('callback_sha256') == scope.evidence_sha256 and
                            proof.get('callback_sequence') == scope.callback_sequence and
                            proof['kind'] == 'squad' and scope.own_squads == frozenset([proof['runtime_id']]),
                            'fresh singleton census mismatch')
                new[ui_id] = clone(proof)
            elif ui_id in active:
                prior = active[ui_id]
                relation = scope.relation(prior['kind'], prior['runtime_id'])
                if relation == 'unknown':
                    continue
                require(ui_constructor_matches_kind(item['constructor'], prior['kind']), 'retained UI identity changed type')
                origin = prior.get('origin_identity_proof', prior)
                new[ui_id] = dict(kind=prior['kind'], runtime_id=prior['runtime_id'], relation=relation,
                    basis='continuous_native_ui_identity_v69', origin_identity_proof=clone(origin),
                    frame_sha256=frame_sha, callback_sha256=scope.evidence_sha256,
                    observed_continuity_frames=chain_count, continuity_sha256=chain_sha)
                retained += 1
        forgotten = old_count if gap else len(set(self._active) - set(new))
        self._active = new; self._sequence = frame['sequence']; self._pid = frame['pid']
        self._chain_sha = chain_sha; self._chain_count = chain_count
        return clone(new), dict(bound_ui_identities=len(new), freshly_proved=len(new) - retained,
            retained_proven_identities=retained, forgotten_identities=forgotten,
            capture_gap_invalidated_old_bindings=gap,
            matching_by_health_count_name_order_or_position=False)
