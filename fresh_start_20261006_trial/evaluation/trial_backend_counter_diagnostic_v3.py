"""Source-only diagnostic staging and original-HANDLE adapter; no launch on import.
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


def assemble_counter_scar(source_sha256):
    """Read pinned definitions and install cost, queue, counter in that order."""
    import re
    if type(source_sha256) is not str or not re.fullmatch('[0-9a-f]{64}',source_sha256):
        raise ValueError('complete diagnostic source manifest SHA required')
    full = TOOLCHAIN / 'game_overlay/CoH2/Data/scar/promoter_full_action_extension.scar'
    combined = (CODE / 'scar/public_vp_probe_v2/promoter_trial_combined.scar').read_text(encoding='utf-8')
    combined += '\n' + full.read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/tech_construction_v4.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/own_battle_metrics_v2.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/production_cost_shape_probe_v2.scar').read_text(encoding='utf-8')
    combined += '\n' + (CODE / 'scar/production_cost_shape_callback_candidate_v3.scar').read_text(encoding='utf-8')
    combined += '\nPromoterProduction_InstallCostShapeCallbackCandidate_v3({diagnostic_only=true,source_sha256="' + source_sha256 + '",blueprints={"combat_engineer_squad_mp","conscript_squad_mp","t_34_76_squad_mp"}})\n'
    for name in ('production_own_queue_census_v2.scar','production_own_queue_callback_v1.scar',
                 'production_own_resource_counter_shape_v1.scar','production_own_resource_counter_callback_v1.scar'):
        combined += '\n' + (CODE/'scar'/name).read_text(encoding='utf-8')
    combined += '\nPromoterProduction_InstallOwnQueueCallback_v1({diagnostic_only=true,source_sha256="' + source_sha256 + '"})\n'
    combined += '\nPromoterProduction_InstallOwnResourceCounterCallback_v1({diagnostic_only=true,source_sha256="' + source_sha256 + '"})\n'
    return combined


def make_backend(identifier, output, *, source_sha256, admitted_paths, isolate_desktop=True):
    from .production_diagnostic_isolation_v1 import diagnostic_paths, verify_staged_paths
    import re
    if type(source_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}",source_sha256):
        raise ValueError("diagnostic source manifest SHA required")
    from .production_diagnostic_callback_transport_v6 import bound_paths
    paths=bound_paths(admitted_paths)
    if paths['root'].name!=identifier or Path(output).absolute()!=paths['run'] or paths['instance'].exists():
        raise ValueError('new private admitted instance required')
    if set(p.name for p in paths['run'].iterdir())!={'ADMISSION.json'}:
        raise ValueError('staging requires only the original immutable admission')
    sys.path[:0] = [str(TOOLCHAIN / 'src'), str(TOOLCHAIN / 'tools'), str(CODE / 'scar')]
    from collect_spectator_loop import CAPABILITY_MARKER_NAME, PLAYER_BRIDGE_SHA256
    from spectator_probe import build_request, _render_hosted_match_lua
    from promoter_coh2.battle_runtime import stage_battle_instance, register_battle_build
    from promoter_coh2.native_adapter import PinnedNativeRuntimeAdapter, NativeAdapterConfiguration
    from render_trial_config import render_trial_session_config_lua
    instance = paths["instance"]
    restore_files = []
    options = argparse.Namespace(lane=None, batch_root=Path(output),
        battle_root=instance, map='across_the_rhine_2v2',
        tickets=500, speed=16.0, engine_threads=4, full_actions=True, human_vs_ai=True,
        target_observation=True, observer_player_id=None, observer_faction='soviet',
        bootstrap_timeout=180.0, episode_timeout=0.0, isolate_game_desktop=isolate_desktop,
        export_replay=False, private_passive_bridge_selection=None, private_passive_bridge_retired=True)
    combined = assemble_counter_scar(source_sha256)
    frozen = Path(output) / 'trial_combined.scar'
    frozen.write_text(combined, encoding='utf-8')
    policy = json.loads((TOOLCHAIN / 'config/local_authorization.json').read_text(encoding='utf-8'))
    from .production_counter_isolated_runtime_v3 import GAME, require, network_binding, NETWORK_DLL, NETWORK_DLL_SHA
    # The frozen legacy policy retains its historical alias. Authenticate its
    # resolved binding, then stage exactly once from the physical pinned root.
    require(Path(policy['game_executable']).resolve()==GAME/'RelicCoH2.exe' and
            Path(policy['steam_api']).resolve()==GAME/'steam_api64.dll',
            'frozen retail policy is not bound to the exact canonical game')
    manifest = stage_battle_instance(GAME, options.battle_root,
                                    frozen, engine_threads=4, human_vs_ai=True)
    register_battle_build(manifest)
    user=Path(manifest['user_data'])
    configuration = NativeAdapterConfiguration(
        policy_path=Path(manifest['authorization']),
        arguments=('-multiple_instances','-userdir',str(user),'-window','-nomovies','-refresh','60'),
        required_steam_launch_options=('-window','-nomovies'),launch_via_steam=False,
        hook_dll=NETWORK_DLL,
        expected_hook_sha256=NETWORK_DLL_SHA,control_pipe_prefix='COH2AILAB_LOOP_CTL_',
        bootstrap_marker_name=CAPABILITY_MARKER_NAME,session_scar_path=Path(manifest['scar']),
        expected_session_scar_sha256=manifest['scar_sha256'],capability_session_observer=True,
        session_loop=True,hide_game_window=not isolate_desktop,isolate_game_desktop=isolate_desktop,
        visibility_probe_enabled=False,visibility_observer_player_id=None,
        visibility_observer_faction='soviet',bootstrap_timeout=180.,bridge_time_scale=1.,
        user_data_root=user,replay_root=user/'playback',game_module_name='Coh2Battle.exe')
    candidate_receipt = network_binding()
    deploy = PinnedNativeRuntimeAdapter._deploy_session_config
    base_renderer = deploy.__globals__['render_session_config_lua']
    def trial_renderer(*args, **kwargs):
        from .production_counter_readonly_config_v1 import render_counter_readonly_config
        return render_counter_readonly_config(base_renderer(*args, **kwargs),trial_renderer=render_trial_session_config_lua)
    private_deploy = FunctionType(deploy.__code__, dict(deploy.__globals__,
        render_session_config_lua=trial_renderer), deploy.__name__, deploy.__defaults__, deploy.__closure__)
    def controlled_visibility_settings(self, evidence):
        from .production_diagnostic_callback_transport_v6 import normalize_roles
        if evidence is None:
            raise ValueError('controlled bootstrap has no registered player roster')
        normalize_roles(evidence)
        return False,1003
    cls = type('OwnedControlledDiagnosticAdapter', (PinnedNativeRuntimeAdapter,),
               {'_deploy_session_config': private_deploy,
                '_visibility_settings': controlled_visibility_settings})
    adapter = cls(configuration)
    from promoter_coh2 import native_process
    from .production_diagnostic_original_native_handles_v3 import OriginalNativeHandles,clone
    from .production_diagnostic_callback_transport_v6 import isolate_sampler
    import ctypes
    from ctypes import wintypes as W
    import psutil
    executable=Path(json.loads(configuration.policy_path.read_text('utf-8'))['game_executable']).resolve()
    owner=OriginalNativeHandles(executable,adapter._background_arguments())
    private_create=owner.private_launcher(native_process)
    resumed=[False]
    def same_native_pid(pid):
        if owner.pid!=pid:raise ValueError('foreign native PID requested by diagnostic adapter')
    def original_primary_thread(pid):
        same_native_pid(pid);owner.authenticate()
        get_tid=owner.k.GetThreadId;get_tid.argtypes=[W.HANDLE];get_tid.restype=W.DWORD
        tid=int(get_tid(owner.thread))
        if not tid:raise ctypes.WinError(ctypes.get_last_error())
        return tid
    def resume_original(pid):
        same_native_pid(pid);owner.authenticate()
        if resumed[0]:raise ValueError('original primary thread already resumed')
        if owner.k.ResumeThread(owner.thread)!=1:raise ValueError('original primary thread suspend count changed')
        resumed[0]=True
    def terminate_original(pid,*,expected_executable,expected_create_time,timeout=10.):
        same_native_pid(pid)
        if Path(expected_executable).resolve()!=owner.executable or owner.identity is None or abs(expected_create_time-owner.identity['create_time'])>=.001:
            raise ValueError('foreign native birth/executable requested during private closure')
        owner.close(cleanup_seconds=20.)
    def private_registered_launch(self,executable,steam_log,steam_offset,*,desktop_name=None):
        launched=private_create(executable,self._background_arguments(),desktop_name=desktop_name,
            environment={'SteamAppId':str(int(self.configuration.steam_app_id)),
                         'SteamGameId':str(int(self.configuration.steam_app_id)),
                         'COH2_TRIAL_NATIVE_NETWORK':'1'})
        evidence=owner.authenticate();actual=psutil.Process(launched.pid)
        expected_argv=[str(owner.executable),*owner.expected_arguments]
        if actual.cmdline()!=expected_argv or abs(actual.create_time()-evidence['create_time'])>=.001 or Path(actual.exe()).resolve()!=owner.executable:
            raise ValueError('created original native exact argv/birth/path changed')
        return launched
    cls._launch_registered_steam_process=private_registered_launch
    cls.launch=clone(PinnedNativeRuntimeAdapter.launch,
        suspended_primary_thread_id=original_primary_thread,resume_owned_process=resume_original,
        terminate_owned_process=terminate_original)
    cls.shutdown=clone(PinnedNativeRuntimeAdapter.shutdown,terminate_owned_process=terminate_original)
    adapter.diagnostic_original_native_handles=owner
    adapter.diagnostic_original_thread_resumed=resumed
    isolate_sampler(adapter)
    separation = verify_staged_paths(paths, configuration)
    request = build_request(options)
    slots = [replace(request.lobby.slots[0], human_control_enabled=True),
             replace(request.lobby.slots[1], difficulty='easy')]
    slots.extend(type(request.lobby.slots[0])(index) for index in range(3,9))
    request = replace(request, lobby=replace(request.lobby, slots=slots),
        runtime=replace(request.runtime, disable_rendering=True, suppress_present=True))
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
        'requested_headless_runtime': True, 'headless_effect_not_proven_by_request': True,
        'isolated_channel_contract': separation, 'blueprints': ['combat_engineer_squad_mp','conscript_squad_mp','t_34_76_squad_mp']}
