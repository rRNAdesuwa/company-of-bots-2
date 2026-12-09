"""Undeployed separately owned diagnostic staging; no launch on import.
Never uses a canonical lane, service collection lock, or global ACK file.
The caller must verify pins, exact native lifetime, roles, token and closure.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import shutil
from pathlib import Path
import sys
from types import FunctionType

CODE = Path(__file__).resolve().parents[1]
DATA = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial')
TOOLCHAIN = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')


def make_backend(identifier, output, *, source_sha256, isolate_desktop=True):
    from .production_diagnostic_isolation_v1 import diagnostic_paths, verify_staged_paths
    import re
    if type(source_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}",source_sha256):
        raise ValueError("diagnostic source manifest SHA required")
    paths = diagnostic_paths(identifier, output)
    sys.path[:0] = [str(TOOLCHAIN / 'src'), str(TOOLCHAIN / 'tools'), str(CODE / 'scar')]
    from collect_spectator_loop import make_adapter
    from spectator_probe import build_request, _render_hosted_match_lua
    from promoter_coh2.battle_runtime import stage_battle_instance, register_battle_build
    from promoter_coh2.native_adapter import PinnedNativeRuntimeAdapter
    from render_trial_config import render_trial_session_config_lua
    instance = paths["instance"]
    restore_files = []
    options = argparse.Namespace(lane=None, batch_root=Path(output),
        battle_root=instance, map='across_the_rhine_2v2',
        tickets=500, speed=16.0, engine_threads=4, full_actions=True, human_vs_ai=True,
        target_observation=True, observer_player_id=None, observer_faction='soviet',
        bootstrap_timeout=180.0, episode_timeout=0.0, isolate_game_desktop=isolate_desktop,
        export_replay=False, private_passive_bridge_selection=None, private_passive_bridge_retired=True)
    staged = make_adapter(options)
    full = TOOLCHAIN / 'game_overlay/CoH2/Data/scar/promoter_full_action_extension.scar'
    combined = (CODE / 'scar/public_vp_probe_v2/promoter_trial_combined.scar').read_text(encoding='utf-8')
    combined += '\n' + full.read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/tech_construction_v4.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/own_battle_metrics_v2.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/production_cost_shape_probe_v1.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/production_cost_shape_callback_candidate_v1.scar').read_text(encoding='utf-8')
    combined += '\nPromoterProduction_InstallCostShapeCallbackCandidate_v1({diagnostic_only=true,source_sha256="' + source_sha256 + '",blueprints={"combat_engineer_squad_mp","conscript_squad_mp","t_34_76_squad_mp"}})\n'
    frozen = Path(output) / 'trial_combined.scar'
    frozen.write_text(combined, encoding='utf-8')
    policy = json.loads((TOOLCHAIN / 'config/local_authorization.json').read_text(encoding='utf-8'))
    manifest = stage_battle_instance(Path(policy['game_executable']).parent, options.battle_root,
                                    frozen, engine_threads=4, human_vs_ai=True)
    register_battle_build(manifest)
    configuration = replace(staged.configuration, session_scar_path=Path(manifest['scar']),
        expected_session_scar_sha256=manifest['scar_sha256'], visibility_probe_enabled=False)
    candidate_receipt = None
    deploy = PinnedNativeRuntimeAdapter._deploy_session_config
    base_renderer = deploy.__globals__['render_session_config_lua']
    def trial_renderer(*args, **kwargs):
        return render_trial_session_config_lua(base_renderer(*args, **kwargs))
    private_deploy = FunctionType(deploy.__code__, dict(deploy.__globals__,
        render_session_config_lua=trial_renderer), deploy.__name__, deploy.__defaults__, deploy.__closure__)
    def controlled_visibility_settings(self, evidence):
        from .predicted_commands_bc_v2 import verify_roles
        if evidence is None:
            raise ValueError('controlled bootstrap has no registered player roster')
        return False, verify_roles(evidence.players)['model_player_id']
    cls = type('FiniteControlledTrialAdapter', (PinnedNativeRuntimeAdapter,),
               {'_deploy_session_config': private_deploy,
                '_visibility_settings': controlled_visibility_settings})
    adapter = cls(configuration)
    separation = verify_staged_paths(paths, configuration)
    request = build_request(options)
    slots = [replace(request.lobby.slots[0], human_control_enabled=True),
             replace(request.lobby.slots[1], difficulty='easy')]
    slots.extend(type(request.lobby.slots[0])(index) for index in range(3,9))
    request = replace(request, lobby=replace(request.lobby, slots=slots),
        runtime=replace(request.runtime, disable_rendering=False, suppress_present=False))
    if request.is_spectator:
        raise ValueError('model request unexpectedly remains passive spectator')
    script = Path(output) / 'promoter_session.lua'
    script.write_text(_render_hosted_match_lua(request), encoding='utf-8')
    return adapter, request, script, {'manifest_path': str(instance / 'manifest.json'),
        'manifest_sha256': hashlib.sha256((instance / 'manifest.json').read_bytes()).hexdigest(),
        'battle_sha256': manifest['battle_sha256'], 'scar_sha256': manifest['scar_sha256'],
        'restore_files': restore_files, 'combined_source_sha256': hashlib.sha256(combined.encode()).hexdigest(),
        'native_network_candidate': candidate_receipt,
        'diagnostic_only': True, 'training_eligible': False, 'source_ready_sha256': source_sha256,
        'isolated_channel_contract': separation, 'blueprints': ['combat_engineer_squad_mp','conscript_squad_mp','t_34_76_squad_mp']}
