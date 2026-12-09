"""Identity and temporal access for structured, normally accessible UI facts.

Native handles are join keys only. No matching by health, count, display name,
roster order or nearest position is performed. Foreign current information is
limited to the exact-visible census; leaving sight never implies death.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
import math

from .collection_resources_v84 import validate_binding


def require(value, reason):
    if not value:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf8')


@dataclass(frozen=True)
class WorldScope:
    episode: str
    observer: int
    game_time: float
    callback_sequence: int
    own_squads: frozenset[int]
    own_entities: frozenset[int]
    visible_squads: frozenset[int]
    visible_entities: frozenset[int]
    own_members: dict[int, tuple[int, ...]]
    visible_members: dict[int, tuple[int, ...]]
    evidence_sha256: str

    @classmethod
    def from_row(cls, row, *, episode, observer):
        aux = row.get('own_auxiliary')
        # Reparse retained bytes and compare every decoded field. A producer's
        # "verified" boolean cannot substitute for authenticated callback data.
        validate_binding(aux, observer)
        require(aux['resource_callback_token'] == episode, 'wrong episode token')
        tick, completed = row.get('world_ticks'), row.get('sample_completed_world_ticks')
        require(type(tick) is int and type(completed) is int and 0 <= tick <= completed,
                'invalid observer sample interval')
        own = {r['id']: tuple(r['entity_ids']) for r in aux['squads']}
        foreign = {r['id']: tuple(r['visible_entity_ids']) for r in aux['visible_squads']}
        native = aux['player_information']['domains'].get('player_view_v23', {})
        buildings = set()
        if native:
            require(native.get('schema') == 'native_player_view_v23'
                    and native.get('observer_player_id') == observer
                    and native.get('game_time') == aux['game_time'], 'native owner/callback mismatch')
            buildings = {r['actor_id'] for r in native.get('own_buildings', [])}
            require(all(type(v) is int and v > 0 for v in buildings), 'untyped own building identity')
        return cls(episode, observer, aux['game_time'], aux['resource_callback_sequence'],
                   frozenset(own), frozenset({v for ids in own.values() for v in ids} | buildings),
                   frozenset(foreign), frozenset(aux['visible_entity_ids']), own, foreign,
                   aux['resource_source']['ack_message_sha256'])

    def relation(self, kind, runtime_id):
        require(kind in ('squad', 'entity'), 'unrecognized runtime identity kind')
        require(type(runtime_id) is int and runtime_id > 0, 'runtime ID must be positive int')
        own = self.own_squads if kind == 'squad' else self.own_entities
        visible = self.visible_squads if kind == 'squad' else self.visible_entities
        if runtime_id in own:
            return 'own'
        if runtime_id in visible:
            return 'visible_foreign'
        return 'unknown'

    def require_current(self, kind, runtime_id):
        relation = self.relation(kind, runtime_id)
        require(relation != 'unknown', 'hidden or unregistered current identity')
        return relation

    def remaining_models(self, runtime_id):
        """OWN exact count; enemy visible members are only a lower bound.

        Enemy full squad size must come from that visible squad's normal UI
        DTO/count text. The number of members in LOS is not its squad size.
        """
        if runtime_id in self.own_members:
            return {'value': len(self.own_members[runtime_id]), 'knowledge': 'current',
                    'precision': 'display_integer', 'meaning': 'remaining_models'}
        if runtime_id in self.visible_members:
            return {'value': len(self.visible_members[runtime_id]), 'knowledge': 'current',
                    'precision': 'display_integer', 'meaning': 'exact_visible_models_lower_bound'}
        raise ValueError('hidden or unregistered squad count')


def provider_items(provider):
    """Validate an actual normal-UI provider capture, without certifying values."""
    require(provider.get('complete') is True, 'incomplete UI provider')
    rows = provider.get('items')
    require(isinstance(rows, list) and type(provider.get('length')) is int
            and provider['length'] == len(rows), 'UI provider cardinality mismatch')
    identities = set()
    for index, row in enumerate(rows):
        require(isinstance(row, dict) and row.get('provider_index') == index,
                'provider position mismatch')
        identity = row.get('ui_object_identity_not_policy')
        require(isinstance(identity, str) and identity and identity not in identities,
                'missing or duplicate UI identity')
        require(isinstance(row.get('fields'), dict), 'UI fields missing')
        identities.add(identity)
    return {r['ui_object_identity_not_policy']: r for r in rows}


def ui_constructor_matches_kind(constructor, kind):
    """Exact authored UI class mapping, never a heuristic by body statistics.

    coh2ui.gfx declares StrategicPoint extends Entity (UI_ALL_TRAITS_V68).
    Both are selected by Misc_GetSelectedEntities. SelectableItem alone does
    not establish a native kind, and unknown subclasses remain unproved.
    """
    constructors = {'squad': ('[class Squad]',),
                    'entity': ('[class Entity]', '[class StrategicPoint]')}
    return constructor in constructors.get(kind, ())


def selection_from_row(row, *, episode, observer):
    """Decode normal local selection only after revalidating its retained ACK."""
    scope = WorldScope.from_row(row, episode=episode, observer=observer)
    native = row['own_auxiliary']['player_information']['domains'].get('human_ui_selection_v66')
    require(isinstance(native, dict) and native.get('schema') == 'human_ui_selection_v66',
            'normal selection domain missing')
    require(native.get('available') is True and native.get('complete') is True,
            'normal selection readback unavailable/incomplete')
    require(native.get('observer_player_id') == observer
            and native.get('local_ui_player_id') == observer
            and native.get('game_time') == scope.game_time,
            'selection local UI owner/clock mismatch')
    result = []
    for field, kind in (('selected_squads', 'squad'), ('selected_entities', 'entity')):
        seen = set()
        for row in native[field]:
            identity = row['id']
            require(identity not in seen, 'duplicate selected identity')
            seen.add(identity)
            relation = scope.require_current(kind, identity)
            require(row['relation'] == relation, 'selected relation contradicts exact census')
            result.append({'kind': kind, 'runtime_id': identity, 'relation': relation})
    return scope, result


def bind_selected_ui(provider, *, before, after, ui_at, before_at, after_at):
    """Join one UI selected object to a stable, authenticated SCAR selection.

    before/after are results of selection_from_row. The capture adapter brackets
    the native UI snapshot with those GET_VISIBILITY callbacks, without issuing
    UI selection commands inside the bracket. Times are retained acquisition
    times, not wall times invented from simulation speed. This pure join does
    not by itself certify source timestamps or field accessibility.
    """
    s0, selected0 = before
    s1, selected1 = after
    require(s0.episode == s1.episode and s0.observer == s1.observer,
            'selection bracket crossed episode')
    require(s0.callback_sequence < s1.callback_sequence and s0.game_time <= s1.game_time,
            'selection bracket callback order')
    require(all(type(t) in (int, float) and math.isfinite(t) for t in (before_at, ui_at, after_at))
            and before_at <= ui_at <= after_at and before_at < after_at,
            'UI sample is outside callback bracket')
    require(selected0 == selected1 and len(selected0) == 1,
            'native normal selection is not stable singleton')
    require(provider.get('route') in ('unitDataProvider', 'selectionDataProvider'),
            'wrong normal selection provider')
    rows = provider_items(provider)
    require(all(type(v['fields'].get('inSelection')) is bool for v in rows.values()),
            'UI selection flags missing')
    selected_ui = [(k, v) for k, v in rows.items() if v['fields']['inSelection']]
    require(len(selected_ui) == 1, 'UI normal selection is not singleton')
    key, item = selected_ui[0]
    native = selected0[0]
    require(ui_constructor_matches_kind(item['constructor'], native['kind']), 'UI/native selected type differs')
    s0.require_current(native['kind'], native['runtime_id'])
    s1.require_current(native['kind'], native['runtime_id'])
    return {key: {**native, 'basis': 'stable_native_normal_selection_bracket',
                  'callback_sequences': [s0.callback_sequence, s1.callback_sequence],
                  'callback_sha256': [s0.evidence_sha256, s1.evidence_sha256],
                  'ui_at': ui_at}}


def selection_transition(before, after, *, intended_ui_identity):
    """Confirm ordinary selection via before/after UI readback.

    Dispatch success is deliberately insufficient. The caller supplies two
    complete captures from the same native lifetime and retained input receipt.
    This returns the UI identity only; no world GameID is invented.
    """
    require(before['episode'] == after['episode'] and before['pid'] == after['pid'],
            'selection crossed native lifetime')
    require(before['sequence'] < after['sequence'] and before['at'] < after['at'],
            'selection readback is not causal')
    old = provider_items(before['provider'])
    new = provider_items(after['provider'])
    require(intended_ui_identity in old and intended_ui_identity in new,
            'intended UI identity disappeared')
    require(all(type(row['fields'].get('inSelection')) is bool for row in old.values())
            and all(type(row['fields'].get('inSelection')) is bool for row in new.values()),
            'selection state was not read')
    prior = frozenset(k for k, r in old.items() if r['fields']['inSelection'])
    current = frozenset(k for k, r in new.items() if r['fields']['inSelection'])
    require(current == frozenset([intended_ui_identity]) and current != prior,
            'requested normal selection was not uniquely read back')
    return {'ui_identity': intended_ui_identity, 'world_identity': None,
            'before_sequence': before['sequence'], 'after_sequence': after['sequence'],
            'readback_sha256': hashlib.sha256(canonical([before, after])).hexdigest()}


def bind_singleton_own_roster(scope, provider):
    """Only the mathematical singleton case needs no native ID bridge.

    The caller must supply the complete *normal own* UnitGroup roster (not a
    selected subset, production queue, partial page, or foreign decorator).
    Every other case stays unbound; equal health/count/name proves nothing.
    """
    require(provider.get('route') == 'unitDataProvider', 'not normal own unit roster')
    rows = provider_items(provider)
    if len(rows) != 1 or len(scope.own_squads) != 1:
        return {}
    row = next(iter(rows.values()))
    require(row.get('constructor') == '[class Squad]', 'normal roster item is not squad UI DTO')
    ui_id = next(iter(rows))
    return {ui_id: {'kind': 'squad', 'runtime_id': next(iter(scope.own_squads)),
                   'relation': 'own', 'basis': 'complete_normal_own_roster_singleton',
                   'callback_sequence': scope.callback_sequence,
                   'callback_sha256': scope.evidence_sha256}}


class IdentityLedger:
    """Episode-local aliases and immutable last-observed facts.

    A disappeared UI handle gets a new alias on return to avoid accidental
    pointer reuse; an independently proven world binding may link the aliases.
    """
    def __init__(self, *, episode, observer):
        require(isinstance(episode, str) and episode and type(observer) is int and observer > 0,
                'episode/observer required')
        self.episode, self.observer = episode, observer
        self.sequence, self.game_time = -1, -1.0
        self._next_alias = 0
        self._active_ui = {}
        self._memory = {}

    def update_ui(self, *, sequence, ui_identities):
        require(type(sequence) is int and sequence > self.sequence, 'replayed UI frame')
        require(len(ui_identities) == len(set(ui_identities)), 'duplicate UI identities')
        current = {}
        for identity in ui_identities:
            require(isinstance(identity, str) and identity, 'UI identity missing')
            if identity in self._active_ui:
                current[identity] = self._active_ui[identity]
            else:
                self._next_alias += 1
                current[identity] = f'ui_unit:{self._next_alias}'
        self._active_ui = current
        self.sequence = sequence
        return dict(current)

    def observe_world_fact(self, scope, *, kind, runtime_id, fact):
        require(scope.episode == self.episode and scope.observer == self.observer,
                'cross-episode observer fact')
        require(scope.game_time >= self.game_time, 'world clock regression')
        relation = scope.require_current(kind, runtime_id)
        require(fact['knowledge'] == 'current' and fact['observed_at'] == scope.game_time,
                'fact clock/knowledge differs from current scope')
        require(fact['access'] in ('on_screen', 'normal_selection', 'normal_hover', 'normal_menu'),
                'dynamic current fact requires normal player access')
        # This validates identity/causality only, never grants field access.
        # The input admission layer still independently verifies field evidence.
        key = (kind, runtime_id, fact['domain'], fact['field'])
        self._memory[key] = {'fact': copy.deepcopy(fact), 'relation': relation,
                             'callback_sha256': scope.evidence_sha256}
        self.game_time = scope.game_time

    def last_seen(self, scope):
        require(scope.episode == self.episode and scope.observer == self.observer,
                'cross-episode history')
        require(scope.game_time >= self.game_time, 'history clock regression')
        rows = []
        for (kind, identity, _, _), saved in self._memory.items():
            if saved['relation'] != 'visible_foreign' or scope.relation(kind, identity) != 'unknown':
                continue
            fact = copy.deepcopy(saved['fact'])
            fact['knowledge'], fact['access'] = 'last_seen', 'last_seen'
            # Preserve actual observation time/value. Never read the now-hidden
            # object, update its position, or claim disappearance as a kill.
            rows.append(fact)
        return rows
