"""Explicit candidate transform for local human-origin native-AI collection.

This module neither enables AI nor changes any getter, FOW or shared SCAR file.
The default returns the controlled-mode source byte-for-byte. Collection is a
separate wire producer and must be paired with its explicit Python parser.
"""
from __future__ import annotations

import hashlib

MODE = 'human_origin_ai_collection_v84'
PRODUCER = 'human_origin_ai_resource_owner_v84'
SCHEMA = 'human_origin_ai_resource_auxiliary_v84'

COLLECTION_PREFIX = '''-- Explicit local human-origin native-AI collection candidate V84.
-- Boolean AI enabled state is observed, never substituted or toggled here.
local function AiCollectionOwnerV84(player)
    local config = PROMOTER_CAPABILITY_SESSION_CONFIG
    if type(config) ~= 'table' or config.trial_resource_owner_mode ~= 'human_origin_ai_collection_v84' or
       config.read_only_observer ~= false or type(Game_GetLocalPlayer) ~= 'function' then return false end
    local localOK, localPlayer = pcall(Game_GetLocalPlayer)
    if not localOK or localPlayer == nil or player ~= localPlayer then return false end
    local idOK, id = pcall(Player_GetID, player)
    local localIdOK, localId = pcall(Player_GetID, localPlayer)
    local humanOK, human = pcall(Player_IsHuman, player)
    local aiOK, isAI = pcall(AI_IsAIPlayer, player)
    local enabledOK, enabled = pcall(AI_IsEnabled, player)
    local raceOK, race = pcall(Player_GetRaceName, player)
    if not idOK or type(id) ~= 'number' or id <= 0 or id ~= math.floor(id) or
       not localIdOK or id ~= localId or
       not humanOK or human ~= true or not aiOK or isAI ~= false or
       not enabledOK or type(enabled) ~= 'boolean' or
       not raceOK or type(race) ~= 'string' or string.lower(race) ~= 'soviet' then return false end
    if config.trial_model_player_id ~= nil and config.trial_model_player_id ~= id then return false end
    return true
end

'''

# Six role conditions plus the seventh AI-off site: the serialized zero flag.
# Counts are against the exact private combined source, never regex rewriting.
REPLACEMENTS = (
    ('controlled_role_ai_state',
     'not enabledOK or enabled ~= false or not (ai or human) then return nil end',
     'not enabledOK or type(enabled) ~= "boolean" or not AiCollectionOwnerV84(player) or not (ai or human) then return nil end', 1),
    ('observer_aux_ai_state',
     'not aiOK or type(isAI) ~= "boolean" or not enabledOK or aiEnabled ~= false or',
     'not aiOK or type(isAI) ~= "boolean" or not enabledOK or type(aiEnabled) ~= "boolean" or not AiCollectionOwnerV84(observer) or', 1),
    ('four_extended_own_role_guards',
     'AI_IsEnabled(player)~=false', 'not AiCollectionOwnerV84(player)', 4),
    ('observer_aux_actual_enabled_wire',
     '";aux_resource_player_ai_enabled=0;aux_resource_player_is_human=" .. tostring(isHuman and 1 or 0)',
     '";aux_resource_player_ai_enabled=" .. tostring(aiEnabled and 1 or 0) .. ";aux_resource_player_is_human=" .. tostring(isHuman and 1 or 0)', 1),
    ('collection_producer',
     'local PromoterTargets_ResourceVersion = "controlled_soviet_resource_owner_v5"',
     'local PromoterTargets_ResourceVersion = "human_origin_ai_resource_owner_v84"', 1),
    ('config_owner_mode',
     'config.trial_resource_owner_mode ~= "trial_model_controlled"',
     'config.trial_resource_owner_mode ~= "human_origin_ai_collection_v84"', 1),
    ('metrics_config_owner_mode',
     "config.trial_resource_owner_mode~='trial_model_controlled'",
     "config.trial_resource_owner_mode~='human_origin_ai_collection_v84'", 1),
    ('resource_wire_mode',
     '";aux_resource_owner_mode=trial_model_controlled"',
     '";aux_resource_owner_mode=human_origin_ai_collection_v84"', 1),
)


def _sha(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def compose_ai_collection_scar(combined: str, *, collection_only: bool = False):
    """Return (private source text, transformation receipt), without I/O.

    During bootstrap the actual AI getter may be false. A collection consumer
    must require true and a callback strictly after the real enable ACK before
    qualifying samples. This transform never performs that activation itself.
    """
    if not isinstance(combined, str) or type(collection_only) is not bool:
        raise ValueError('source text and explicit boolean collection_only required')
    before = _sha(combined)
    if not collection_only:
        return combined, dict(schema='ai_collection_scar_transform_v84', collection_only=False,
                             source_sha256=before, output_sha256=before, byte_identical=True, changes=[])
    if 'AiCollectionOwnerV84' in combined or MODE in combined or PRODUCER in combined:
        raise ValueError('source already contains a collection transform')
    for name, old, new, count in REPLACEMENTS:
        if combined.count(old) != count:
            raise ValueError(f'{name}: expected {count} exact source matches, found {combined.count(old)}')
    # Whole extended functions distinguish the four otherwise identical guards.
    for marker in ("error('own_metrics_actual_role')", "error('recovery_commander_requires_model_controlled_OWN')",
                   "error('production_foreign_role')", "error('view_role')"):
        if combined.count(marker) != 1:
            raise ValueError('extended role guard identity missing or duplicated: ' + marker)
    result = combined
    changes = []
    for name, old, new, count in REPLACEMENTS:
        result = result.replace(old, new)
        changes.append(dict(name=name, count=count, before_sha256=_sha(old), after_sha256=_sha(new)))
    result = COLLECTION_PREFIX + result
    return result, dict(schema='ai_collection_scar_transform_v84', collection_only=True,
        source_sha256=before, output_sha256=_sha(result), byte_identical=False, changes=changes,
        producer=PRODUCER, owner_mode=MODE, python_auxiliary_schema=SCHEMA,
        role_guards_changed=6, actual_ai_enabled_serialization_changed=1,
        getter_redefinitions=0, ai_enable_calls_added=0, fow_mutations_added=0,
        config_requirements=dict(trial_resource_owner_mode=MODE, read_only_observer=False,
                                 trial_model_player_id='actual_local_human_soviet_owner'),
        bootstrap_actual_ai_disabled_allowed=True,
        qualifying_sample_requires_actual_ai_enabled=True,
        qualifying_callback_must_follow_enable_ack=True,
        native_pilot_proved=False)
