"""V23 diagnostic backend. Unique private instance, no production lane writes."""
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
DATA = CODE.parent / 'audit/player_view_20261011/provider_span_runtime_v64'
TOOLCHAIN = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')


def make_backend(lane, output, *, diagnostic_id, isolate_desktop=True, previous_instance=False, network_candidate=None, network_candidate_sha256=None, headless_runtime=False, offscreen_pixels=False):
    import re
    if not re.fullmatch(r"player_view_v23_[0-9a-f]{32}", diagnostic_id) or previous_instance:
        raise ValueError("private V23 diagnostic namespace required; previous instance forbidden")
    if type(lane) is not int or lane not in range(8):
        raise ValueError('lane must be 0..7')
    sys.path[:0] = [str(TOOLCHAIN / 'src'), str(TOOLCHAIN / 'tools'), str(CODE / 'scar')]
    from .private_stage_player_view_v64_storage_checked import make_adapter,stage_battle_instance
    from spectator_probe import build_request, _render_hosted_match_lua
    from promoter_coh2.battle_runtime import register_battle_build
    from promoter_coh2.native_adapter import PinnedNativeRuntimeAdapter
    from render_trial_config import render_trial_session_config_lua
    instance = DATA / 'recovery_v13/diagnostics' / diagnostic_id / 'physical_instance'
    if Path(output).resolve() != instance.parent.resolve():
        raise ValueError('exact private diagnostic output required')
    restore_files = []
    if previous_instance:
        import psutil
        executable = instance / 'engine/Coh2Battle.exe'
        for process in psutil.process_iter(['exe']):
            if process.info['exe'] and Path(process.info['exe']).resolve() == executable.resolve():
                raise RuntimeError('previous physical instance has an active owner')
        backup = Path(output) / 'physical_instance_before'
        backup.mkdir(exist_ok=False)
        for relative in ('manifest.json', 'authorization.json', 'battle_observer.scar', 'engine/Coh2Battle.exe', 'engine/RelicCoH2.module'):
            origin = instance / relative
            target = backup / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, target)
            restore_files.append({'path': str(origin), 'backup': str(target), 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
        (Path(output) / 'PHYSICAL_RESTORE.json').write_text(json.dumps(restore_files, indent=2), encoding='utf-8')
    options = argparse.Namespace(lane=lane, batch_root=Path(output),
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
    combined += '\n' + (CODE / 'scar/recovery_commander_v16.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/production_recovery_v1.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/player_view_v23.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/human_ui_selection_v66.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/human_aux_error_v71.scar').read_text(encoding='utf-8')
    frozen = Path(output) / 'trial_combined.scar'
    frozen.write_text(combined, encoding='utf-8')
    policy = json.loads((TOOLCHAIN / 'config/local_authorization.json').read_text(encoding='utf-8'))
    manifest = stage_battle_instance(Path(policy['game_executable']).parent, options.battle_root,
                                    frozen, engine_threads=4, human_vs_ai=True)
    if offscreen_pixels:
        from .player_graphics_v23 import configure_private_display
        display=configure_private_display(options.battle_root,
            Path.home()/'Documents/My Games/Company of Heroes 2/configuration_system.lua')
        manifest['graphics_profile']=display['profile']
        manifest['player_display_profile']=display
        (options.battle_root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    register_battle_build(manifest)
    configuration = replace(staged.configuration, session_scar_path=Path(manifest['scar']),
        expected_session_scar_sha256=manifest['scar_sha256'], visibility_probe_enabled=False)
    candidate_receipt = None
    if network_candidate is not None:
        import os
        ready = Path(network_candidate).resolve()
        candidate_root = (CODE / 'native_human_input_candidate_v70').resolve()
        if not ready.is_relative_to(candidate_root):
            raise ValueError('native candidate must stay within private trial source')
        raw = ready.read_bytes()
        if hashlib.sha256(raw).hexdigest() != network_candidate_sha256:
            raise ValueError('explicit native candidate READY SHA mismatch')
        candidate = json.loads(raw)
        dll = Path(candidate['hook_dll']).resolve()
        if not dll.is_relative_to(candidate_root) or hashlib.sha256(dll.read_bytes()).hexdigest() != candidate['hook_sha256']:
            raise ValueError('private native candidate DLL differs')
        configuration = replace(configuration, hook_dll=dll, expected_hook_sha256=candidate['hook_sha256'])
        os.environ['COH2_TRIAL_NATIVE_NETWORK'] = '1'
        candidate_receipt = {'ready': str(ready), 'ready_sha256': network_candidate_sha256,
            'hook_dll': str(dll), 'hook_sha256': candidate['hook_sha256'],
            'native_network_requested': True, 'actual_bootstrap_proved': False}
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
    request = build_request(options)
    slots = [replace(request.lobby.slots[0], human_control_enabled=True),
             replace(request.lobby.slots[1], difficulty='easy')]
    slots.extend(type(request.lobby.slots[0])(index) for index in range(3,9))
    request = replace(request, lobby=replace(request.lobby, slots=slots),
        runtime=replace(request.runtime, disable_rendering=False if offscreen_pixels else headless_runtime,
            suppress_present=headless_runtime or offscreen_pixels,capture_frames=False))
    if request.is_spectator:
        raise ValueError('model request unexpectedly remains passive spectator')
    script = Path(output) / 'promoter_session.lua'
    script.write_text(_render_hosted_match_lua(request), encoding='utf-8')
    return adapter, request, script, {'manifest_path': str(instance / 'manifest.json'),
        'manifest_sha256': hashlib.sha256((instance / 'manifest.json').read_bytes()).hexdigest(),
        'battle_sha256': manifest['battle_sha256'], 'scar_sha256': manifest['scar_sha256'],
        'restore_files': restore_files, 'combined_source_sha256': hashlib.sha256(combined.encode()).hexdigest(),
        'player_display_profile':manifest.get('player_display_profile'),
        'native_network_candidate': candidate_receipt}
