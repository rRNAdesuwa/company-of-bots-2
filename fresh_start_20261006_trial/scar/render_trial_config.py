"""Pure trial configuration transform; old renderer/module globals stay unchanged."""
from __future__ import annotations


def render_trial_session_config_lua(base_lua: str, *, model_player_index=None,
                                  model_player_id=None) -> str:
    if not isinstance(base_lua, str) or not base_lua.startswith("return "):
        raise ValueError("expected retained renderer's return-table Lua")
    for value in (model_player_index, model_player_id):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError("trial model ID/index must be positive integer")
    source = "local config = " + base_lua[len("return "):].strip() + "\n"
    source += 'config.read_only_observer = false\n'
    source += 'config.trial_resource_owner_mode = "trial_model_controlled"\n'
    if model_player_index is not None:
        source += "config.trial_model_player_index = " + str(model_player_index) + "\n"
    if model_player_id is not None:
        source += "config.trial_model_player_id = " + str(model_player_id) + "\n"
    source += "return config\n"
    return source
