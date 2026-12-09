"""Bounded ordinary SCAR selection using the existing authenticated channel.

Dispatch is never proof of selection or menu availability. The caller must
keep the existing selected-ID callback/native-frame/selected-ID bracket.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from .human_native_facts_v68 import selection_from_auxiliary
from .player_display_v23 import SOURCE, SOURCE_SHA, selectable_entity


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normal_selection_scar():
    """Append this result after the existing command bridge/extensions."""
    raw = SOURCE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA, 'static selection permission source changed')
    profiles = json.loads(raw)['profiles']
    # Basename permission is admitted only if every authored variant agrees.
    names = sorted(name for name, rows in profiles.items() if rows and
                   all(row['selectable'] is True and row['world_render'] is True for row in rows))
    table = 'HUMAN_UI_SELECTABLE_ENTITIES_V75={\n' + ''.join(
        '[' + json.dumps(name) + ']=true,\n' for name in names) + '}\n'
    source = Path(__file__).resolve().parents[1] / 'scar/human_ui_select_v75.scar'
    return '-- Static UI permission source SHA256 ' + SOURCE_SHA + '\n' + table + source.read_text(encoding='utf8')


class NormalSelectionApi:
    def __init__(self, channel, observer, *, episode=None):
        require(channel is not None and callable(getattr(channel, 'checked', None)), 'existing checked channel required')
        self.channel = channel
        self.observer = observer
        self.episode = episode or channel.expected_session_token
        self._available = None

    def available(self):
        if self._available is None:
            ack = self.channel.send('UI_SELECTION_CAPABILITY_V75', target_id=self.observer)
            # An absent extension/API alone permits the ordinary OS fallback.
            # Other errors (wrong owner/session) must not be masked as fallback.
            if ack.ok and ack.message == 'ordinary_selection_API_v75_available':
                self._available = True
            elif any(x in ack.message.lower() for x in ('unknown command', 'unsupported command')) or ack.message == 'ordinary_selection_API_unavailable':
                self._available = False
            else:
                raise ValueError('normal selection capability rejected: ' + ack.message)
        return self._available

    def select(self, actor, auxiliary, *, additive=False):
        kind, runtime_id = actor
        require(kind in ('squad', 'entity') and type(runtime_id) is int and runtime_id > 0, 'normal select actor invalid')
        require(not (kind == 'entity' and additive), 'ordinary Entity additive signature is not proved')
        scope, _ = selection_from_auxiliary(auxiliary, episode=self.episode, observer=self.observer)
        require(scope.relation(kind, runtime_id) == 'own', 'ordinary select actor not current own')
        domain = auxiliary['player_information']['domains']['player_view_v23']
        rows = domain.get('own_buildings' if kind == 'entity' else 'own_squads', [])
        field = 'actor_id' if kind == 'entity' else 'id'
        matches = [row for row in rows if row.get(field) == runtime_id]
        require(len(matches) == 1, 'normal select actor lacks exact current own blueprint')
        row = matches[0]
        require(kind != 'entity' or selectable_entity(row), 'normal select entity is not static selectable')
        blueprint = row.get('blueprint')
        require(isinstance(blueprint, str) and blueprint and blueprint != '-', 'normal select blueprint unavailable')
        ack = self.channel.checked('UI_SELECT_' + kind.upper() + '_V75', squad_id=runtime_id,
                                   target_id=self.observer, blueprint=blueprint, queued=bool(additive))
        return dict(kind='normal_scar_selection', actor=[kind, runtime_id], additive=bool(additive),
                    issued_at=time.time(), callback_sequence=ack.sequence, dispatch_message=ack.message,
                    getter='Misc_SelectEntity' if kind == 'entity' else 'Misc_SelectSquad',
                    static_permission_sha256=SOURCE_SHA if kind == 'entity' else None,
                    selection_readback_required=True, simulation_commands_sent=0)

    def clear(self):
        ack = self.channel.checked('UI_CLEAR_SELECTION_V75', target_id=self.observer)
        return dict(kind='normal_scar_clear_selection', issued_at=time.time(), callback_sequence=ack.sequence,
                    getter='Misc_ClearSelection', selection_readback_required=True, simulation_commands_sent=0)
